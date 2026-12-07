from collections import Counter
import copy
import gc
import hashlib
import json
import math
import time

import numpy as np
import torch
from torch.nn import functional

from pyramid_v14 import common as shared
from pyramid_v14.models import Predictor, model_for, pyramid


def train_step(model, optimizer, batch, step, rate_override=None, microbatch=8, amp=True):
    model.train()
    rate = shared.rate_for(step) if rate_override is None else rate_override
    for group in optimizer.param_groups:
        group['lr'] = rate
    optimizer.zero_grad(set_to_none=True)
    count = len(batch['labels'])
    losses_out, logits_out = torch.empty(count), torch.empty(count)
    objective = 0.
    for offset in range(0, count, microbatch):
        images = torch.stack(batch['images'][offset:offset + microbatch]).cuda(non_blocking=True)
        labels = batch['labels'][offset:offset + microbatch].cuda(non_blocking=True)
        if hasattr(model, 'context'):
            model.context(batch['image_ids'][offset:offset + microbatch], step)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
            logits = shared.forward(model, images)
            losses = functional.binary_cross_entropy_with_logits(logits.float(), labels, reduction='none')
            loss = losses.sum() / count
        shared.require(bool(torch.isfinite(loss)), 'Nonfinite V14 objective')
        loss.backward()
        objective += float(loss.detach())
        logits_out[offset:offset + microbatch] = logits.detach().float().cpu()
        losses_out[offset:offset + microbatch] = losses.detach().float().cpu()
    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
    optimizer.step()
    return {'objective': objective, 'logits': logits_out, 'individual_BCE': losses_out, 'gradient': float(gradient)}


def train(variant):
    folder = shared.run_path(variant)
    if (folder / 'result.json').exists():
        shared.require(shared.load(folder / 'result.json')['completed'], 'Invalid completed run')
        return
    shared.verify_contract()
    config = shared.configuration(variant)
    if shared.recipe(variant) == 'G1':
        config['predictor_sha256'] = shared.digest(shared.STATE / 'predictor/final.pt')
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    shared.setup()
    model = model_for(variant).cuda()
    initial_hash = shared.bridge.legacy.state_hash(model)
    ema_enabled = 'ema' in shared.weight_kinds()
    ema = copy.deepcopy(model).eval().requires_grad_(False) if ema_enabled else None
    optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=3e-4, weight_decay=1e-4)
    fit = shared.role(shared.fit_role(variant))
    sampling = shared.sampler(fit, variant)
    train_loader = shared.loader(shared.TrainingImages(fit, variant), sampling)
    selected = shared.role(shared.select_role(variant))
    mapping = {row['image_id']: row for row in selected}
    select_loader = shared.loader(shared.EvaluationImages(selected))
    panel = shared.role(shared.panel_role(variant))
    panels = {condition: shared.loader(shared.EvaluationImages(panel, condition)) for condition in shared.CONDITIONS}
    history_path = folder / 'history.json'
    history = shared.load(history_path) if history_path.exists() else []
    start, step = 0, 0
    if (folder / 'last.pt').exists():
        payload = torch.load(folder / 'last.pt', map_location='cpu', weights_only=False)
        if payload['configuration_sha256'] != config_hash:
            transition = shared.load(shared.STATE / 'raw_only_protocol.json')['recovery_transition']
            shared.require(variant == transition['variant'] and payload['configuration_sha256'] == transition['configuration_sha256']
                           and payload['block'] == transition['block'] and payload['global_step'] == transition['global_step']
                           and shared.digest(folder / 'last.pt') == transition['checkpoint_sha256'], 'Unregistered recovery transition')
            shared.event('raw_only_recovery_transition', variant=variant, block=payload['block'], EMA_enabled=False)
        start, step = payload['block'], payload['global_step']
        model.load_state_dict(payload['model'], strict=True)
        if ema_enabled:
            ema.load_state_dict(payload['ema'], strict=True)
        optimizer.load_state_dict(copy.deepcopy(payload['optimizer']))
        train_loader.generator.set_state(payload['loader_rng'])
        shared.bridge.legacy.restore_rng(payload['rng'])
        history = [record for record in history if record['block'] < start] + [payload['record']]
        shared.require(len(history) == start and step == start * 175, 'Recovery counters differ')
        shared.save(history_path, history)
        del payload
        shared.event('recovery_loaded', variant=variant, block=start, global_step=step)
    else:
        expected = shared.load(shared.STATE / 'checks/preflight.json')['initial_hashes'].get(shared.recipe(variant))
        if expected is not None:
            shared.require(initial_hash == expected, 'Formal initial weights differ from preflight')
    shared.freeze(folder / ('config_raw_only.json' if not ema_enabled else 'config.json'), config)
    if not (folder / 'environment.json').exists():
        shared.save(folder / 'environment.json', {'initial_weights_sha256': initial_hash, 'torch': torch.__version__,
                    'GPU': torch.cuda.get_device_name(0), 'training_images': len(fit), 'selection_images': len(selected),
                    'TF32_matmul': torch.backends.cuda.matmul.allow_tf32, 'TF32_cudnn': torch.backends.cudnn.allow_tf32})
    shared.event('training_started', variant=variant, start_block=start, stop_block=40, images=len(fit))
    elapsed = time.monotonic()
    for block_index in range(start, 40):
        block = block_index + 1
        block_started = time.monotonic()
        sampling.epoch = block_index
        objective, correct, seen, gradient_max = 0., 0, 0, 0.
        exposure = []
        torch.cuda.reset_peak_memory_stats()
        for batch_index, batch in enumerate(train_loader):
            result = train_step(model, optimizer, batch, step)
            step += 1
            if ema_enabled:
                shared.old.shared.update_ema(ema, model, step)
            count = len(batch['labels'])
            shared.require(Counter(batch['labels'].tolist()) == {0.: 16, 1.: 16}, 'Class quota differs')
            objective += result['objective'] * count
            correct += int(((result['logits'] >= 0) == (batch['labels'] >= .5)).sum())
            seen += count
            gradient_max = max(gradient_max, result['gradient'])
            for index, identity in enumerate(batch['image_ids']):
                exposure.append({'image_id': identity, 'label': int(batch['labels'][index]), 'global_step': step,
                                 **{name: batch[name][index] for name in ('condition', 'original', 'scale', 'flipped', 'resize_count', 'jpeg_count', 'data_cycle', 'data_position', 'historical_group')}})
            if batch_index % 10 == 0:
                shared.status('training', variant=variant, block=block, global_step=step, batch=batch_index + 1,
                              loss=result['objective'], learning_rate=shared.rate_for(step - 1))
            if block == 1 and batch_index == 0:
                shared.save(folder / 'first_batch.json', {'passed': True, 'objective': result['objective'], 'gradient': result['gradient'],
                            'class_counts': dict(Counter(batch['labels'].tolist())), 'test_images': 0})
                shared.event('first_batch_checked', variant=variant, loss=result['objective'], gradient=result['gradient'])
        shared.require(seen == 5600 and step == block * 175, 'Block exposure count differs')
        shared.table(folder / f'exposure/block{block:03d}.csv', exposure)
        if shared.recipe(variant) == 'H1':
            reference_dir = 'V13_D1_s17' if variant == 'T_H1' else 'V13_R1_s17'
            old_rows = shared.read_rows(shared.ROOT / f'runs/{reference_dir}/exposure/epoch{block:03d}.csv')
            fields = ['image_id', 'label', 'global_step', 'condition', 'original', 'scale', 'flipped', 'data_cycle', 'data_position']
            shared.require([[str(row[name]) for name in fields] for row in exposure] == [[row[name] for name in fields] for row in old_rows],
                           'Actual H1 exposure differs from matched parent')
        training_seconds = time.monotonic() - block_started
        record = {'block': block, 'global_step': step, 'at': shared.timestamp(), 'train_BCE': objective / seen,
                  'train_accuracy': correct / seen, 'learning_rate': shared.rate_for(step - 1), 'gradient_norm_max': gradient_max,
                  'training_seconds': training_seconds, 'peak_cuda_bytes': torch.cuda.max_memory_allocated(), 'weights': {}}
        evaluated_states = [('raw', model)] + ([('ema', ema)] if ema_enabled else [])
        for kind, evaluated in evaluated_states:
            path = folder / f'checkpoints/{kind}/block{block:03d}.pt'
            shared.save_checkpoint(path, {'model': shared.bridge.state_cpu(evaluated), 'block': block, 'kind': kind,
                                         'configuration_sha256': config_hash, 'EMA_active': kind == 'ema' and block > 5})
            shared.status('selection_evaluation', variant=variant, kind=kind, block=block, global_step=step)
            rows = shared.predict(evaluated, select_loader)
            shared.require([row['image_id'] for row in rows] == [row['image_id'] for row in selected], 'Selection identity/order differs')
            shared.table(folder / f'select/{kind}/block{block:03d}.csv', rows)
            shared.table(folder / f'groups/{kind}/block{block:03d}.csv', shared.group_metrics(rows, mapping))
            processed = []
            if block in shared.PANEL_BLOCKS:
                for condition, batches in panels.items():
                    shared.status('processing_evaluation', variant=variant, kind=kind, block=block, condition=condition)
                    processed.extend(shared.predict(evaluated, batches))
                shared.table(folder / f'processing/{kind}/block{block:03d}.csv', processed)
            record['weights'][kind] = {'selection': shared.metrics(rows), 'checkpoint_sha256': shared.digest(path),
                                       'selection_sha256': shared.digest(folder / f'select/{kind}/block{block:03d}.csv'),
                                       'processing': {condition: shared.metrics([row for row in processed if row['condition'] == condition]) for condition in shared.CONDITIONS} if processed else {}}
        record['seconds'] = time.monotonic() - block_started
        record['wall_seconds_this_process'] = time.monotonic() - elapsed
        recovery = {'model': shared.bridge.state_cpu(model),
                    'optimizer': optimizer.state_dict(), 'rng': shared.bridge.legacy.rng_state(),
                    'loader_rng': train_loader.generator.get_state(), 'block': block, 'global_step': step,
                    'configuration_sha256': config_hash, 'record': record}
        if ema_enabled:
            recovery['ema'] = shared.bridge.state_cpu(ema)
        shared.save_checkpoint(folder / 'last.pt', recovery)
        history.append(record)
        shared.save(history_path, history)
        shared.table(folder / 'metrics.csv', [{'block': row['block'], 'global_step': row['global_step'], 'kind': kind,
                                              'train_BCE': row['train_BCE'], 'train_accuracy': row['train_accuracy'],
                                              **row['weights'][kind]['selection']} for row in history for kind in shared.weight_kinds()])
        shared.event('block_complete', variant=variant, block=block, step=step, raw=record['weights']['raw']['selection'],
                     EMA_enabled=ema_enabled, seconds=record['seconds'])
        shared.status('block_complete', variant=variant, block=block, global_step=step)
        if block == 1:
            shared.save(folder / 'first_evaluation.json', {'passed': True, 'selection_images': len(selected),
                        'training_seconds': training_seconds, 'total_seconds': record['seconds'], 'test_images_evaluated': 0,
                        'peak_cuda_bytes': record['peak_cuda_bytes']})
        del recovery
    coverage = Counter()
    for path in sorted((folder / 'exposure').glob('block*.csv')):
        coverage.update(row['image_id'] for row in shared.read_rows(path))
    shared.require(len(coverage) == len(fit) and sum(coverage.values()) == 224000, 'Final coverage differs')
    shared.table(folder / 'actual_coverage.csv', [{'image_id': identity, 'exposures': count} for identity, count in coverage.items()])
    shared.save(folder / 'result.json', {'completed': True, 'variant': variant, 'updates': 7000, 'training_images': len(fit),
                'original_exposures': 224000, 'minimum_exposures': min(coverage.values()), 'maximum_exposures': max(coverage.values()),
                'test_each_block': False, 'at': shared.timestamp()})
    del model, ema, optimizer, train_loader, select_loader, panels
    gc.collect(); torch.cuda.empty_cache()
    shared.event('training_completed', variant=variant, updates=7000)


def train_predictor():
    folder = shared.STATE / 'predictor'
    if (folder / 'final.pt').exists():
        shared.require((folder / 'verification.json').exists(), 'Incomplete predictor output')
        return
    shared.setup()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(141701)
        model = Predictor().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    rows = shared.role('reference400')
    dataset = shared.TrainingImages(rows, 'P1')
    generator = np.random.default_rng(1417)
    history, start = [], 0
    if (folder / 'last.pt').exists():
        saved = torch.load(folder / 'last.pt', map_location='cpu', weights_only=False)
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        shared.bridge.legacy.restore_rng(saved['rng']); generator.bit_generator.state = saved['generator']
        history, start = saved['history'], saved['step']
    for step in range(start, 2000):
        indices = generator.choice(len(rows), 32, replace=False)
        conditions = generator.permutation(['raw'] * 12 + ['JPEG95'] * 4 + ['JPEG75'] * 16)
        batch = []
        for index, condition in zip(indices, conditions):
            image = shared.transform(dataset._image(int(index)), 512, str(condition), bool(generator.random() < .5))
            batch.append(shared.to_tensor(image))
        rate = 1e-6 + .5 * (1e-3 - 1e-6) * (1 + math.cos(math.pi * step / 1999))
        for group in optimizer.param_groups:
            group['lr'] = rate
        optimizer.zero_grad(set_to_none=True)
        objective = 0.
        for offset in range(0, 32, 8):
            images = torch.stack(batch[offset:offset + 8]).cuda()
            detail, coarse = pyramid(images)
            predictions = model(coarse)
            loss = sum(functional.l1_loss(left, right) for left, right in zip(predictions, detail)) / 4
            shared.require(bool(torch.isfinite(loss)), 'Nonfinite predictor loss')
            loss.backward(); objective += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
        optimizer.step()
        if step % 10 == 0:
            shared.status('predictor_training', step=step + 1, total_updates=2000, objective=objective)
        if (step + 1) % 50 == 0:
            history.append({'step': step + 1, 'objective': objective})
            shared.save_checkpoint(folder / 'last.pt', {'model': shared.bridge.state_cpu(model), 'optimizer': optimizer.state_dict(),
                                    'rng': shared.bridge.legacy.rng_state(), 'generator': generator.bit_generator.state,
                                    'step': step + 1, 'history': history})
    shared.save_checkpoint(folder / 'final.pt', {'model': shared.bridge.state_cpu(model), 'steps': 2000})
    shared.table(folder / 'history.csv', history)
    shared.save(folder / 'verification.json', {'passed': True, 'joint_updates': 2000, 'each_predictor_updates': 2000,
                'reference_sha256': shared.digest(shared.STATE / 'roles/reference400.csv'), 'dev_target_test_used_for_training': False,
                'final_sha256': shared.digest(folder / 'final.pt')})
    del model, optimizer
    gc.collect(); torch.cuda.empty_cache()

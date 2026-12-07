from collections import Counter
import copy
import gc
import hashlib
import json
import time

import numpy as np
import torch
from torch.nn import functional

from domain_v15 import common as shared
from domain_v15.models import model_for
from pyramid_v14.models import pyramid


EXPOSURE_FIELDS = ('condition', 'original', 'chain', 'scale', 'kernel', 'subsampling', 'jpeg_count', 'resize_count', 'flipped', 'data_cycle', 'data_position', 'historical_group')


def train_step(model, optimizer, batch, step, smoothing=0., microbatch=8, amp=True, rate_override=None):
    model.train()
    rate = shared.rate_for(step) if rate_override is None else rate_override
    for group in optimizer.param_groups:
        group['lr'] = rate
    optimizer.zero_grad(set_to_none=True)
    count = len(batch['labels'])
    outputs = []
    objective, hard_BCE = 0., 0.
    for offset in range(0, count, microbatch):
        images = torch.stack(batch['images'][offset:offset + microbatch]).cuda(non_blocking=True)
        labels = batch['labels'][offset:offset + microbatch].cuda(non_blocking=True)
        if hasattr(model, 'context'):
            model.context(batch['image_ids'][offset:offset + microbatch], step)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
            logits = shared.forward(model, images).float()
            target = (1 - smoothing) * labels + smoothing / 2
            loss = functional.binary_cross_entropy_with_logits(logits, target, reduction='sum') / count
            hard = functional.binary_cross_entropy_with_logits(logits.detach(), labels, reduction='sum') / count
        shared.require(bool(torch.isfinite(loss)), 'Nonfinite V15 training loss')
        loss.backward()
        objective += float(loss.detach())
        hard_BCE += float(hard)
        outputs.append(logits.detach().cpu())
    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
    optimizer.step()
    return {'objective': objective, 'hard_BCE': hard_BCE, 'logits': torch.cat(outputs), 'gradient': float(gradient)}


def scales_for(variant):
    if shared.recipe(variant) != 'E2':
        return None
    path = shared.run_path(variant) / 'band_scales.json'
    if path.exists():
        saved = shared.load(path)
        shared.require(saved['fit_role'] == shared.fit_role(variant), 'Band scale ownership differs')
        return saved['scales']
    fit = shared.role(shared.fit_role(variant))
    members = []
    for label in ('0', '1'):
        members += sorted([row for row in fit if row['label'] == label],
                          key=lambda row: hashlib.sha256(('V15-band-RMS|' + row['image_id']).encode()).hexdigest())[:128]
    sampling = shared.Sampler(members, variant)
    dataset = shared.TrainingImages(members, variant)
    sums, seen = np.zeros(3), 0
    with torch.inference_mode():
        for batch_index, keys in enumerate(sampling):
            if batch_index == 8:
                break
            items = [dataset[key] for key in keys]
            for offset in range(0, 32, 8):
                images = torch.stack([row['images'] for row in items[offset:offset + 8]]).cuda()
                luminance = (images * images.new_tensor([.299, .587, .114]).view(1, 3, 1, 1)).sum(1, keepdim=True)
                bands, unused = pyramid(luminance.expand(-1, 3, -1, -1))
                sums += np.array([float(value[:, :1].square().double().mean((-3, -2, -1)).sum()) for value in bands[1:]])
                seen += len(images)
            shared.status('band_statistics', variant=variant, images=seen, total=256)
    shared.require(seen == 256, 'Band scale sample count')
    scales = np.sqrt(sums / seen).clip(1e-6).tolist()
    shared.table(shared.run_path(variant) / 'band_statistics_IDs.csv', members)
    shared.save(path, {'scales': scales, 'fit_role': shared.fit_role(variant), 'images': seen,
                'IDs_sha256': shared.digest(shared.run_path(variant) / 'band_statistics_IDs.csv'),
                'processing': shared.processing_recipe(variant), 'precision': 'FP32_front_FP64_accumulation', 'test_dev_target_used': False})
    return scales


def train(variant):
    folder = shared.run_path(variant)
    if (folder / 'result.json').exists():
        shared.require(shared.load(folder / 'result.json')['completed'], 'Invalid completed trajectory')
        return
    shared.verify_stage('training')
    config = shared.configuration(variant)
    shared.setup()
    scales = scales_for(variant)
    if scales:
        config['band_scales_sha256'] = shared.digest(folder / 'band_scales.json')
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    shared.setup()
    model = model_for(variant, scales).cuda()
    initial_hash = shared.base.bridge.legacy.state_hash(model)
    if not variant.startswith('T_') and shared.recipe(variant) != 'E2':
        expected = shared.load(shared.STATE / 'checks/training_preflight.json')['initial_hashes'][shared.recipe(variant)]
        shared.require(initial_hash == expected, 'Formal initialization differs from preflight')
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    fit = shared.role(shared.fit_role(variant))
    sampling = shared.Sampler(fit, variant)
    train_loader = shared.loader(shared.TrainingImages(fit, variant), sampling)
    selected = shared.role('select600')
    select_loader = shared.loader(shared.EvaluationImages(selected, 'A_raw'))
    panels = {condition: shared.loader(shared.EvaluationImages(shared.role('select_panel256'), condition)) for condition in shared.DAILY}
    history_path = folder / 'history.json'
    history = shared.load(history_path) if history_path.exists() else []
    start, step = 0, 0
    if (folder / 'last.pt').exists():
        saved = torch.load(folder / 'last.pt', map_location='cpu', weights_only=False)
        shared.require(saved['configuration_sha256'] == config_hash and 'ema' not in saved, 'Resume configuration changed')
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        shared.base.bridge.legacy.restore_rng(saved['rng'])
        train_loader.generator.set_state(saved['loader_rng'])
        start, step = saved['block'], saved['global_step']
        history = [row for row in history if row['block'] < start] + [saved['record']]
        shared.require(len(history) == start and step == start * 175, 'Recovery progress mismatch')
        shared.save(history_path, history)
        shared.event('recovery_loaded', variant=variant, block=start, global_step=step)
        del saved
    shared.freeze(folder / 'config.json', config)
    if not (folder / 'environment.json').exists():
        shared.save(folder / 'environment.json', {'initial_weights_sha256': initial_hash, 'torch': torch.__version__,
                    'GPU': torch.cuda.get_device_name(0), 'fit_images': len(fit), 'selection_images': 600,
                    'python': __import__('sys').executable, 'EMA': False})
    shared.event('training_started', variant=variant, start_block=start, fit_images=len(fit), updates=7000)
    for block_index in range(start, 40):
        block = block_index + 1
        sampling.epoch = block_index
        started = time.monotonic()
        seen, correct, objective, hard_BCE, maximum_gradient = 0, 0, 0., 0., 0.
        exposures = []
        torch.cuda.reset_peak_memory_stats()
        for batch_index, batch in enumerate(train_loader):
            shared.require(Counter(batch['labels'].tolist()) == {0.: 16, 1.: 16}, 'Batch class quota')
            result = train_step(model, optimizer, batch, step, config['label_smoothing'])
            step += 1
            objective += result['objective'] * 32
            hard_BCE += result['hard_BCE'] * 32
            seen += 32
            correct += int(((result['logits'] >= 0) == (batch['labels'] >= .5)).sum())
            maximum_gradient = max(maximum_gradient, result['gradient'])
            for index, identity in enumerate(batch['image_ids']):
                exposures.append({'image_id': identity, 'label': int(batch['labels'][index]), 'global_step': step,
                                  **{name: batch[name][index] for name in EXPOSURE_FIELDS}})
            if batch_index % 10 == 0:
                shared.status('training', variant=variant, block=block, global_step=step, batch=batch_index + 1,
                              objective=result['objective'], hard_BCE=result['hard_BCE'], learning_rate=shared.rate_for(step - 1))
            if block == 1 and batch_index == 0:
                shared.save(folder / 'first_batch.json', {'passed': True, 'loss': result['objective'], 'gradient': result['gradient'], 'EMA': False})
                shared.event('first_batch_checked', variant=variant, loss=result['objective'], gradient=result['gradient'])
        shared.require(seen == 5600 and step == block * 175, 'Block exposure/updates mismatch')
        source = shared.ROOT / (f'runs/V12_D0_s17/exposure/epoch{block:03d}.csv' if variant.startswith('T_') else f'runs/P68_B0_s17/exposure/epoch{block:03d}.csv')
        expected = shared.read_rows(source)
        observed_exposure = [(row['image_id'], str(row['label'])) for row in exposures]
        shared.require(observed_exposure == [(row['image_id'], row['label']) for row in expected], 'Original ID exposure differs from matched parent')
        if variant.startswith('T_'):
            shared.require([row['global_step'] for row in exposures] == [int(row['global_step']) for row in expected], 'Transfer exposure updates differ')
        shared.table(folder / f'exposure/block{block:03d}.csv', exposures)
        checkpoint = folder / f'checkpoints/raw/block{block:03d}.pt'
        shared.save_checkpoint(checkpoint, {'model': shared.base.bridge.state_cpu(model), 'block': block,
                              'kind': 'raw', 'configuration_sha256': config_hash, 'config': config})
        rows = shared.predict(model, select_loader, {'variant': variant, 'block': block, 'condition': 'A_raw'})
        shared.table(folder / f'select/raw/block{block:03d}.csv', rows)
        shared.table(folder / f'groups/raw/block{block:03d}.csv', shared.group_metrics(rows))
        processed, conditions = [], {}
        if block in shared.PANEL_BLOCKS:
            for condition, batches in panels.items():
                shared.status('processing_evaluation', variant=variant, block=block, condition=condition, global_step=step)
                values = shared.predict(model, batches)
                processed.extend(values)
                conditions[condition] = shared.metrics(values)
            shared.table(folder / f'processing/raw/block{block:03d}.csv', processed)
        record = {'block': block, 'global_step': step, 'at': shared.timestamp(), 'train_objective': objective / seen,
                  'train_BCE': hard_BCE / seen, 'train_accuracy': correct / seen, 'gradient_norm_max': maximum_gradient,
                  'learning_rate': shared.rate_for(step - 1), 'selection': shared.metrics(rows), 'processing': conditions,
                  'checkpoint_sha256': shared.digest(checkpoint), 'selection_sha256': shared.digest(folder / f'select/raw/block{block:03d}.csv'),
                  'peak_cuda_bytes': torch.cuda.max_memory_allocated(), 'seconds': time.monotonic() - started}
        recovery = {'model': shared.base.bridge.state_cpu(model), 'optimizer': optimizer.state_dict(),
                    'rng': shared.base.bridge.legacy.rng_state(), 'loader_rng': train_loader.generator.get_state(),
                    'block': block, 'global_step': step, 'configuration_sha256': config_hash, 'record': record}
        shared.save_checkpoint(folder / 'last.pt', recovery)
        history.append(record)
        shared.save(history_path, history)
        shared.table(folder / 'metrics.csv', [{'block': row['block'], 'global_step': row['global_step'],
                                              'train_BCE': row['train_BCE'], 'train_accuracy': row['train_accuracy'],
                                              **row['selection']} for row in history])
        shared.event('block_complete', variant=variant, block=block, global_step=step, selection=record['selection'], seconds=record['seconds'])
        if block == 1:
            shared.save(folder / 'first_evaluation.json', {'passed': True, 'images': len(rows), 'seconds': record['seconds'],
                        'peak_cuda_bytes': record['peak_cuda_bytes'], 'test_images': 0})
        del recovery
    coverage = Counter()
    for path in sorted((folder / 'exposure').glob('block*.csv')):
        coverage.update(row['image_id'] for row in shared.read_rows(path))
    shared.require(len(coverage) == len(fit) and sum(coverage.values()) == 224000, 'Final original coverage mismatch')
    shared.table(folder / 'actual_coverage.csv', [{'image_id': identity, 'exposures': count} for identity, count in coverage.items()])
    shared.save(folder / 'result.json', {'completed': True, 'variant': variant, 'updates': 7000, 'fit_images': len(fit),
                'original_exposures': 224000, 'minimum_exposures': min(coverage.values()), 'maximum_exposures': max(coverage.values()),
                'EMA': False, 'test_each_block': False, 'at': shared.timestamp()})
    shared.event('training_complete', variant=variant, updates=7000)
    del model, optimizer, train_loader, select_loader, panels
    gc.collect(); torch.cuda.empty_cache()

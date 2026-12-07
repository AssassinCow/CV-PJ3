from collections import Counter
import gc
import hashlib
import json
import time

import torch
from torch.nn import functional

from representation_v18 import common as shared


def train_step(model, optimizer, batch, step, config, amp=True):
    model.train()
    for group in optimizer.param_groups:
        group['lr'] = shared.rate(step, config)
    optimizer.zero_grad(set_to_none=True)
    real = torch.nonzero(batch['labels'] == 0).flatten().tolist()
    generated = torch.nonzero(batch['labels'] == 1).flatten().tolist()
    order = [index for pair in zip(real, generated) for index in pair]
    count, objective = len(order), 0.
    shared.require(count == 32 and len(real) == len(generated) == 16, 'Global class quota differs')
    outputs = torch.empty(count)
    microbatch = config['microbatch']
    backward_calls = 0
    for offset in range(0, count, microbatch):
        indices = order[offset:offset + microbatch]
        images = torch.stack([batch['images'][index] for index in indices]).cuda(non_blocking=True)
        labels = batch['labels'][indices].cuda(non_blocking=True)
        shared.require(int(labels.sum()) * 2 == len(indices), 'Unbalanced BN batch')
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
            logits = shared.forward(model, images).float()
            loss = functional.binary_cross_entropy_with_logits(logits, labels, reduction='sum') / count
        shared.require(bool(torch.isfinite(loss)), 'Nonfinite training loss')
        loss.backward()
        backward_calls += 1
        objective += float(loss.detach())
        outputs[indices] = logits.detach().cpu()
    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
    optimizer.step()
    return {'loss': objective, 'logits': outputs, 'gradient': float(gradient), 'backward_calls': backward_calls}


def reserve(name, config):
    path = shared.STATE / 'budget.json'
    ledger = shared.load(path) if path.exists() else {'maximum_updates': 98000, 'maximum_runs': 14, 'attempts': []}
    if not any(row['name'] == name for row in ledger['attempts']):
        shared.require(len(ledger['attempts']) < 14 and sum(row['reserved_updates'] for row in ledger['attempts']) + 7000 <= 98000, 'V18 budget exceeded')
        ledger['attempts'].append({'name': name, 'reserved_updates': 7000, 'at': shared.timestamp(), 'config': config})
        shared.save(path, ledger)


def train(name):
    folder = shared.run_path(name)
    if (folder / 'result.json').exists():
        shared.require(shared.load(folder / 'result.json')['completed'], 'Incomplete result marker')
        return
    shared.verify()
    config = shared.configuration(name)
    reserve(name, config)
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    shared.freeze(folder / 'config.json', config)
    shared.setup(config['seed'])
    model = shared.model_for(config).cuda()
    initial_hash = shared.previous.old.base.bridge.legacy.state_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    members = shared.role(config['fit_role'])
    sampling = shared.Sampler(members, config['recipe'], config['seed'])
    train_loader = shared.loader(shared.TrainingImages(members, config['recipe'], config['seed']), sampling)
    train_loader.generator.manual_seed(10000 + config['seed'])
    select_loader = shared.loader(shared.EvaluationImages(shared.role('select600')))
    history, start, step = [], 0, 0
    if (folder / 'last.pt').exists():
        saved = torch.load(folder / 'last.pt', map_location='cpu', weights_only=False)
        shared.require(saved['configuration_sha256'] == config_hash, 'Resume config differs')
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        shared.previous.old.base.bridge.legacy.restore_rng(saved['rng'])
        train_loader.generator.set_state(saved['loader_rng'])
        start, step = saved['block'], saved['global_step']
        history = [row for row in shared.load(folder / 'history.json') if row['block'] <= start]
        del saved
    shared.freeze(folder / 'environment.json', {'initial_weights_sha256': initial_hash, 'GPU': torch.cuda.get_device_name(0),
                  'torch': torch.__version__, 'python': __import__('sys').executable, 'EMA': False})
    shared.event('training_started', name=name, start_block=start)
    for block_index in range(start, 40):
        block, started = block_index + 1, time.perf_counter()
        sampling.epoch = block_index
        objective, correct, seen, maximum_gradient, data_wait = 0., 0, 0, 0., 0.
        exposures = []
        torch.cuda.reset_peak_memory_stats()
        previous_time = time.perf_counter()
        for batch_index, batch in enumerate(train_loader):
            data_wait += time.perf_counter() - previous_time
            result = train_step(model, optimizer, batch, step, config)
            step += 1
            seen += 32
            objective += result['loss'] * 32
            correct += int(((result['logits'] >= 0) == (batch['labels'] >= .5)).sum())
            maximum_gradient = max(maximum_gradient, result['gradient'])
            exposures.extend({'image_id': identity, 'label': int(batch['labels'][index]), 'global_step': step,
                              **{field: batch[field][index] for field in ('condition', 'chain', 'scale', 'kernel', 'flipped', 'historical_group', 'geometry_json')}}
                             for index, identity in enumerate(batch['image_ids']))
            if batch_index % 10 == 0:
                shared.status('training', name=name, block=block, global_step=step, loss=result['loss'], gradient=result['gradient'])
            if batch_index == 0 and block == 1:
                shared.save(folder / 'first_batch.json', {'loss': result['loss'], 'gradient': result['gradient'], 'backward_calls': result['backward_calls'], 'global_loss_denominator': 32})
            previous_time = time.perf_counter()
        shared.require(seen == 5600 and step == block * 175, 'Update/exposure count mismatch')
        if config['seed'] == 17:
            source = shared.ROOT / (f'runs/V12_D0_s17/exposure/epoch{block:03d}.csv' if config['transfer'] else f'runs/P68_B0_s17/exposure/epoch{block:03d}.csv')
            expected = shared.read_rows(source)
            shared.require([(row['image_id'], str(row['label'])) for row in exposures] == [(row['image_id'], row['label']) for row in expected], 'Original stream differs')
        shared.table(folder / f'exposure/block{block:03d}.csv', exposures)
        checkpoint = folder / f'checkpoints/raw/block{block:03d}.pt'
        shared.save_checkpoint(checkpoint, {'model': shared.previous.old.base.bridge.state_cpu(model), 'kind': 'raw', 'block': block, 'config': config, 'configuration_sha256': config_hash})
        native = shared.predict(model, select_loader, {'name': name, 'block': block, 'role': 'select600'})
        shared.table(folder / f'select/raw/block{block:03d}.csv', native)
        shared.table(folder / f'groups/raw/block{block:03d}.csv', shared.groups(native))
        processing, extended = {}, {}
        if block % 5 == 0:
            values = shared.panel_predict(model, shared.role('select_panel256'), shared.DAILY, {'name': name, 'block': block})
            shared.table(folder / f'processing/raw/block{block:03d}.csv', values)
            processing = shared.condition_metrics(values)
        if block in (20, 30, 35, 40):
            values = shared.panel_predict(model, shared.role('select600'), shared.NEW, {'name': name, 'block': block})
            shared.table(folder / f'history_panel/raw/block{block:03d}.csv', values)
            extended = shared.condition_metrics(values)
        target = {}
        if config['transfer'] and block in (20, 30, 35, 40):
            values = shared.panel_predict(model, shared.role('target627'), ('A_raw',) + shared.PRESSURE, {'name': name, 'block': block, 'role': 'target627'})
            shared.table(folder / f'target/raw/block{block:03d}.csv', values)
            target = shared.condition_metrics(values)
        bn = [{'module': key, 'mean': float(module.running_mean.mean()), 'var': float(module.running_var.mean()), 'batches': int(module.num_batches_tracked)}
              for key, module in model.named_modules() if isinstance(module, torch.nn.BatchNorm2d)]
        record = {'block': block, 'global_step': step, 'at': shared.timestamp(), 'train_BCE': objective / seen, 'train_accuracy': correct / seen,
                  'selection': shared.metrics(native), 'processing': processing, 'history_panel': extended, 'target': target,
                  'maximum_gradient': maximum_gradient, 'learning_rate': optimizer.param_groups[0]['lr'], 'seconds': time.perf_counter() - started,
                  'data_wait_seconds': data_wait, 'peak_cuda_bytes': torch.cuda.max_memory_allocated(), 'BN': bn, 'checkpoint_sha256': shared.digest(checkpoint)}
        history.append(record)
        shared.save(folder / 'history.json', history)
        shared.save_checkpoint(folder / 'last.pt', {'model': shared.previous.old.base.bridge.state_cpu(model), 'optimizer': optimizer.state_dict(),
                              'rng': shared.previous.old.base.bridge.legacy.rng_state(), 'loader_rng': train_loader.generator.get_state(),
                              'block': block, 'global_step': step, 'configuration_sha256': config_hash, 'record': record})
        shared.table(folder / 'metrics.csv', [{'block': row['block'], 'global_step': row['global_step'], 'train_BCE': row['train_BCE'], 'train_accuracy': row['train_accuracy'], **row['selection']} for row in history])
        shared.event('block_complete', name=name, block=block, selection=record['selection'], seconds=record['seconds'])
    coverage = Counter()
    for path in (folder / 'exposure').glob('block*.csv'):
        coverage.update(row['image_id'] for row in shared.read_rows(path))
    shared.require(len(coverage) == len(members) and sum(coverage.values()) == 224000, 'Training coverage mismatch')
    shared.table(folder / 'coverage.csv', [{'image_id': identity, 'exposures': count} for identity, count in coverage.items()])
    shared.save(folder / 'result.json', {'completed': True, 'updates': 7000, 'fit_images': len(members), 'exposures': 224000, 'at': shared.timestamp(), 'EMA': False})
    shared.event('training_complete', name=name)
    shared.clear()
    del model, optimizer, train_loader, select_loader
    gc.collect()
    torch.cuda.empty_cache()

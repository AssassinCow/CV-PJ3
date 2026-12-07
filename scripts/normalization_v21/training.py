from collections import Counter
import gc
import hashlib
import json
import time

import torch
from torch.nn import functional

from normalization_v21 import common as shared
from normalization_v21.data import Sampler, TrainingImages, clear, collate, loader, normalized, panel
from normalization_v21.models import model_for


def train_step(model, optimizer, batch, step, config):
    model.train()
    for group in optimizer.param_groups:
        group['lr'] = shared.rate(step, config)
    optimizer.zero_grad(set_to_none=True)
    real = torch.nonzero(batch['labels'] == 0).flatten().tolist()
    generated = torch.nonzero(batch['labels'] == 1).flatten().tolist()
    order = [index for pair in zip(real, generated) for index in pair]
    shared.require(len(order) == 32 and len(real) == len(generated) == 16, 'Original batch quota')
    paired = config['views'] != 'single'
    weight = shared.consistency_weight(step, config) if config['consistency'] != 'none' else 0.
    outputs = torch.empty(32)
    totals = {'loss': 0., 'classification': 0., 'consistency': 0., 'native_bce': 0., 'encoded_bce': 0.}
    for micro_index, offset in enumerate(range(0, 32, 8)):
        indices = order[offset:offset + 8]
        labels = batch['labels'][indices].cuda(non_blocking=True)
        encoded = torch.stack([batch['images'][index] for index in indices]).cuda(non_blocking=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            if not paired:
                encoded_result = model.describe(normalized(encoded))
                encoded_bce = functional.binary_cross_entropy_with_logits(encoded_result['logits'].float(), labels, reduction='sum') / 32
                native_bce = encoded_bce * 0
                consistency = encoded_bce * 0
                classification = encoded_bce
            else:
                native = torch.stack([batch['native'][index] for index in indices]).cuda(non_blocking=True)
                if (step + micro_index) % 2 == 0:
                    native_result = model.describe(normalized(native), 'native')
                    encoded_result = model.describe(normalized(encoded), 'encoded')
                else:
                    encoded_result = model.describe(normalized(encoded), 'encoded')
                    native_result = model.describe(normalized(native), 'native')
                native_bce = functional.binary_cross_entropy_with_logits(native_result['logits'].float(), labels, reduction='sum') / 32
                encoded_bce = functional.binary_cross_entropy_with_logits(encoded_result['logits'].float(), labels, reduction='sum') / 32
                classification = .375 * native_bce + .625 * encoded_bce
                consistency = alignment_loss(native_result, encoded_result, config['consistency'], config['alignment']).sum() / 32
            loss = classification + weight * consistency
        shared.require(bool(torch.isfinite(loss)), 'Nonfinite V21 objective')
        loss.backward()
        outputs[indices] = encoded_result['logits'].detach().float().cpu()
        for key, value in (('loss', loss), ('classification', classification), ('consistency', consistency),
                           ('native_bce', native_bce), ('encoded_bce', encoded_bce)):
            totals[key] += float(value.detach())
    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
    optimizer.step()
    return {**totals, 'logits': outputs, 'gradient': float(gradient), 'weight': weight,
            'backward_calls': 4, 'view_forwards': 8 if paired else 4}


def reserve(name, config):
    path = shared.STATE / 'budget.json'
    ledger = shared.load(path) if path.exists() else {'maximum_full_runs': 10, 'maximum_tail_runs': 3, 'maximum_updates': 72625, 'attempts': []}
    if not any(item['name'] == name for item in ledger['attempts']):
        updates = 875 if config['tail'] else 7000
        category = 'tail' if config['tail'] else 'full'
        shared.require(sum(item['reserved_updates'] for item in ledger['attempts']) + updates <= 72625, 'V21 update budget exhausted')
        shared.require(sum(item['category'] == category for item in ledger['attempts']) < (3 if config['tail'] else 10), 'V21 run budget exhausted')
        ledger['attempts'].append({'name': name, 'category': category, 'reserved_updates': updates, 'at': shared.timestamp(), 'config': config})
        shared.save(path, ledger)


def train(name):
    shared.check_pause()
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
    model = model_for(config).cuda()
    initial_hash = shared.state_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    members = shared.role(config['fit_role'])
    sampling = Sampler(members, config)
    train_loader = loader(TrainingImages(members, config), sampling)
    train_loader.generator.manual_seed(10000 + config['seed'])
    history, start, step = [], 0, 0
    if (folder / 'last.pt').exists():
        saved = torch.load(folder / 'last.pt', map_location='cpu', weights_only=False)
        shared.require(saved['configuration_sha256'] == config_hash, 'Resume configuration changed')
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        shared.restore_rng(saved['rng'])
        train_loader.generator.set_state(saved['loader_rng'])
        start, step = saved['block'], saved['global_step']
        history = [item for item in shared.load(folder / 'history.json') if item['block'] <= start]
        prime_restored_loader(train_loader, sampling, start)
        shared.restore_rng(saved['rng'])
        train_loader.generator.set_state(saved['loader_rng'])
        del saved
    elif config['tail']:
        origin = shared.run_path(config['parent']) / 'checkpoints/resume/block035.pt'
        saved = torch.load(origin, map_location='cpu', weights_only=False)
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        start, step = saved['block'], saved['global_step']
        shared.require(start == 35 and step == 6125, 'Tail branch is not exact block35')
        prime_restored_loader(train_loader, sampling, start)
        shared.restore_rng(saved['rng'])
        train_loader.generator.set_state(saved['loader_rng'])
        shared.freeze(folder / 'branch_origin.json', {'source': str(origin), 'sha256': shared.digest(origin), 'same_model_optimizer_rng': True})
        del saved
    shared.freeze(folder / 'environment.json', {'initial_weights_sha256': initial_hash,
                  'GPU': torch.cuda.get_device_name(0), 'torch': torch.__version__,
                  'python': __import__('sys').executable, 'ordinary_only': True})
    shared.event('training_started', name=name, start_block=start, fit_images=len(members))
    for block_index in range(start, 40):
        block = block_index + 1
        sampling.epoch = block_index
        started = time.perf_counter()
        previous_state = shared.state_cpu(model) if block >= 36 else None
        sums = Counter()
        exposures = []
        previous_time = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        for batch_index, batch in enumerate(train_loader):
            shared.check_pause()
            sums['data_wait_seconds'] += time.perf_counter() - previous_time
            result = train_step(model, optimizer, batch, step, config)
            step += 1
            if not config['tail'] and block == 36 and batch_index < 2:
                shared.save_checkpoint(folder / ('checks/replay_step%05d.pt' % step), {'model': shared.state_cpu(model), 'optimizer': optimizer.state_dict(), 'rng': shared.snapshot_rng(), 'batch_digest': batch_digest(batch), 'step': step})
            sums['originals'] += 32
            sums['correct'] += int(((result['logits'] >= 0) == (batch['labels'] >= .5)).sum())
            for key in ('loss', 'classification', 'consistency', 'native_bce', 'encoded_bce'):
                sums[key] += result[key] * 32
            sums['maximum_gradient'] = max(sums['maximum_gradient'], result['gradient'])
            exposures.extend({'image_id': identity, 'label': int(batch['labels'][index]), 'global_step': step,
                              **{field: batch[field][index] for field in ('condition', 'chain', 'scale', 'kernel', 'flipped', 'geometry_json')}}
                             for index, identity in enumerate(batch['image_ids']))
            if batch_index % 10 == 0:
                shared.status('training', name=name, block=block, global_step=step, loss=result['loss'],
                              gradient=result['gradient'], fit_images=len(members), consistency_weight=result['weight'])
            previous_time = time.perf_counter()
        shared.require(sums['originals'] == 5600 and step == block * 175, 'Update count mismatch')
        shared.table(folder / f'exposure/block{block:03d}.csv', exposures)
        checkpoint = folder / f'checkpoints/raw/block{block:03d}.pt'
        shared.save_checkpoint(checkpoint, {'model': shared.state_cpu(model), 'kind': 'raw', 'block': block,
                              'global_step': step, 'config': config, 'configuration_sha256': config_hash})
        branches = ('native', 'encoded') if model.auxiliary else ('native',)
        native_metrics = {}
        for branch in branches:
            rows = panel(model, shared.role('select600'), branch=branch,
                         context={'name': name, 'block': block, 'role': 'select600'})
            shared.table(folder / f'select/{branch}/block{block:03d}.csv', rows)
            native_metrics[branch] = shared.metrics(rows)
        processing = {}
        if block in (15, 20, 30, 35, 40):
            for branch in branches:
                rows = panel(model, shared.role('select600'), shared.PRESSURE + shared.UNSEEN, branch,
                             {'name': name, 'block': block, 'role': 'select600_processing'})
                shared.table(folder / f'processing/{branch}/block{block:03d}.csv', rows)
                processing[branch] = shared.condition_metrics(rows)
        historical_128 = {}
        if block in (15, 35, 40):
            lookup = {row['image_id']: row for row in shared.role('select600')}
            for branch in branches:
                values = shared.numeric(shared.read_rows(folder / f'select/{branch}/block{block:03d}.csv'))
                selected = [row for row in values if lookup[row['image_id']]['historical_size'] == '128x128' and row['label'] == 1]
                historical_128[branch] = {'AI_images': len(selected), 'AI_recall': sum(row['prediction'] == 1 for row in selected) / len(selected) if selected else None}
        record = {'block': block, 'global_step': step, 'at': shared.timestamp(),
                  'train_BCE': sums['classification'] / 5600, 'train_loss': sums['loss'] / 5600,
                  'train_consistency': sums['consistency'] / 5600, 'train_accuracy': sums['correct'] / 5600,
                  'selection': native_metrics['native'], 'branches': native_metrics,
                  'processing': processing, 'maximum_gradient': sums['maximum_gradient'],
                  'historical_128_diagnostic': historical_128,
                  'learning_rate': optimizer.param_groups[0]['lr'], 'lambda': result['weight'],
                  'data_wait_seconds': sums['data_wait_seconds'], 'seconds': time.perf_counter() - started,
                  'peak_cuda_bytes': torch.cuda.max_memory_allocated(), 'checkpoint_sha256': shared.digest(checkpoint),
                  'parameter_updates': parameter_changes(previous_state, model) if previous_state is not None else {},
                  'BN': [{'module': key, 'mean': float(module.running_mean.mean()), 'var': float(module.running_var.mean()),
                          'batches': int(module.num_batches_tracked), 'momentum': module.momentum}
                         for key, module in model.named_modules() if isinstance(module, torch.nn.BatchNorm2d)]}
        history.append(record)
        shared.save(folder / 'history.json', history)
        complete_state = {'model': shared.state_cpu(model), 'optimizer': optimizer.state_dict(),
                          'rng': shared.snapshot_rng(), 'loader_rng': train_loader.generator.get_state(),
                          'block': block, 'global_step': step, 'configuration_sha256': config_hash,
                          'sampler': {'epoch': block - 1, 'next_block_index': block, 'deterministic_keys': True}}
        shared.save_checkpoint(folder / 'last.pt', complete_state)
        if block in (35, 39, 40):
            shared.save_checkpoint(folder / ('checkpoints/resume/block%03d.pt' % block), complete_state)
        del complete_state
        shared.table(folder / 'metrics.csv', [{'block': item['block'], 'global_step': item['global_step'],
                      'train_BCE': item['train_BCE'], 'train_loss': item['train_loss'],
                      'train_consistency': item['train_consistency'], 'train_accuracy': item['train_accuracy'], **item['selection']} for item in history])
        shared.event('block_complete', name=name, block=block, global_step=step,
                     selection=record['selection'], seconds=record['seconds'])
    coverage = Counter()
    for path in (folder / 'exposure').glob('block*.csv'):
        coverage.update(row['image_id'] for row in shared.read_rows(path))
    expected_exposures = (5 if config['tail'] else 40) * 5600
    shared.require(sum(coverage.values()) == expected_exposures and set(coverage) <= {row['image_id'] for row in members}, 'Exposure accounting mismatch')
    if not config['tail']:
        shared.require(set(coverage) == {row['image_id'] for row in members}, 'Full training coverage mismatch')
    shared.table(folder / 'coverage.csv', [{'image_id': identity, 'exposures': count} for identity, count in coverage.items()])
    shared.save(folder / 'result.json', {'completed': True, 'updates': 875 if config['tail'] else 7000, 'fit_images': len(members),
                'original_exposures': expected_exposures, 'view_exposures': expected_exposures,
                'ordinary_checkpoints': 5 if config['tail'] else 40, 'at': shared.timestamp(), 'EMA': False})
    shared.event('training_complete', name=name)
    clear()
    del model, optimizer, train_loader
    gc.collect()
    torch.cuda.empty_cache()

def prime_restored_loader(batches, sampler, next_block):
    sampler.epoch = next_block
    iter(batches)


def batch_digest(batch):
    value = hashlib.sha256(json.dumps({'IDs': batch['image_ids'], 'labels': batch['labels'].tolist(),
                           'conditions': batch['condition'], 'geometry': batch['geometry_json']}, sort_keys=True).encode())
    for image in batch['images']:
        value.update(image.contiguous().numpy().tobytes())
    return value.hexdigest()


def parameter_changes(previous, model):
    totals = {}
    for name, parameter in model.named_parameters():
        group = 'energy' if name.startswith('energy_head') else 'classifier' if name.startswith('logit') else 'backbone'
        values = totals.setdefault(group, [0., 0.])
        before = previous[name].double()
        values[0] += float((parameter.detach().cpu().double() - before).square().sum())
        values[1] += float(before.square().sum())
    return {name: {'delta_L2': values[0] ** .5, 'relative_L2': (values[0] / max(values[1], 1e-24)) ** .5} for name, values in totals.items()}


def tail_replay_check(name):
    destination = shared.STATE / 'checks' / (name + '_paired_resume.json')
    if destination.exists():
        shared.require(shared.load(destination)['passed'], 'Prior tail replay failure')
        return
    config = shared.configuration(name)
    parent = config['parent']
    folder = shared.run_path(parent)
    saved = torch.load(folder / 'checkpoints/resume/block035.pt', map_location='cpu', weights_only=False)
    shared.setup(config['seed'])
    model = model_for(config).cuda()
    model.load_state_dict(saved['model'], strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    optimizer.load_state_dict(saved['optimizer'])
    members = shared.role(config['fit_role'])
    sampler = Sampler(members, config)
    batches = loader(TrainingImages(members, config), sampler)
    prime_restored_loader(batches, sampler, 35)
    shared.restore_rng(saved['rng'])
    batches.generator.set_state(saved['loader_rng'])
    parent_config = shared.configuration(parent)
    replayed = []
    for offset, batch in enumerate(batches):
        if offset >= 2:
            break
        train_step(model, optimizer, batch, 6125 + offset, parent_config)
        expected = torch.load(folder / ('checks/replay_step%05d.pt' % (6126 + offset)), map_location='cpu', weights_only=False)
        shared.require(batch_digest(batch) == expected['batch_digest'], 'Paired tail batch pixels differ')
        shared.require(all(torch.equal(value.cpu(), expected['model'][key]) for key, value in model.state_dict().items()), 'Original-LR tail model replay differs')
        actual_optimizer = optimizer.state_dict()
        for identity, state in expected['optimizer']['state'].items():
            for key, value in state.items():
                other = actual_optimizer['state'][identity][key]
                shared.require(torch.equal(value.cpu(), other.cpu()) if isinstance(value, torch.Tensor) else value == other, 'Tail optimizer replay differs')
        replayed.append(6126 + offset)
    shared.save(destination, {'passed': True, 'parent': parent, 'exact_steps': replayed, 'discarded_probe_updates': 2, 'test_used': False})
    shared.event('paired_resume_passed', name=name, parent=parent, steps=replayed)
    del model, optimizer, batches
    gc.collect()
    torch.cuda.empty_cache()


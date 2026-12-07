from collections import Counter
import gc
import hashlib
import json
import math
import time

import torch

from hypotheses_v16 import runner as previous
from history_v17 import common as shared


train_step = shared.v16.bind(previous.train_step, {**previous.__dict__, 'shared': shared})
EXPOSURE = ('original', 'condition', 'chain', 'scale', 'kernel', 'jpeg_count', 'subsampling', 'resize_count',
            'flipped', 'data_cycle', 'data_position', 'historical_group', 'geometry_json')


def claim(name, config):
    path = shared.STATE / 'budget.json'
    budget = shared.load(path) if path.exists() else {'attempts': [], 'maximum_updates': 70000}
    known = [row for row in budget['attempts'] if row['name'] == name]
    if not known:
        proposed = sum(row['reserved_updates'] for row in budget['attempts']) + config['updates']
        shared.require(proposed <= 70000, 'V17 update budget exhausted')
        shared.require(sum(not row['tail'] for row in budget['attempts']) + int(not config['tail']) <= 9, 'Full trajectory slots exhausted')
        shared.require(sum(row['tail'] for row in budget['attempts']) + int(config['tail']) <= 4, 'Tail slots exhausted')
        budget['attempts'].append({'name': name, 'tail': config['tail'], 'reserved_updates': config['updates'], 'at': shared.timestamp()})
        shared.save(path, budget)


def train(name):
    folder = shared.run_path(name)
    if (folder / 'result.json').exists():
        shared.require(shared.load(folder / 'result.json')['completed'], 'Incomplete saved run')
        return
    shared.verify()
    config = shared.configuration(name)
    claim(name, config)
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    shared.freeze(folder / 'config.json', config)
    shared.setup(config['seed'])
    model = shared.model_for(config['recipe']).cuda()
    initial_hash = shared.old.base.bridge.legacy.state_hash(model)
    if config['seed'] == 17 and not config['tail']:
        expected = shared.load(shared.v16.STATE / 'checks/training_preflight.json')['initial_hashes']['F_S']
        shared.require(initial_hash == expected, 'Shared Ferret initialization differs')
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    members = shared.role(config['fit_role'])
    sampling = shared.Sampler(members, config['recipe'], config['seed'])
    train_loader = shared.loader(shared.TrainingImages(members, config['recipe'], config['seed']), sampling)
    train_loader.generator.manual_seed(10000 + config['seed'])
    select_loader = shared.loader(shared.EvaluationImages(shared.role('select600'), 'A_raw'))
    start, step = (40, 7000) if config['tail'] else (0, 0)
    final = 50 if config['tail'] else 40
    history = []
    source_path = folder / 'last.pt'
    if config['tail'] and not source_path.exists():
        source_path = shared.ROOT / config['source_checkpoint']
        shared.require(shared.digest(source_path) == config['source_sha256'], 'Tail source changed')
    if source_path.exists():
        saved = torch.load(source_path, map_location='cpu', weights_only=False)
        shared.require('ema' not in saved and 'optimizer' in saved, 'Full ordinary restore required')
        if source_path == folder / 'last.pt':
            shared.require(saved['configuration_sha256'] == config_hash, 'Restore configuration changed')
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        shared.old.base.bridge.legacy.restore_rng(saved['rng'])
        train_loader.generator.set_state(saved['loader_rng'])
        start, step = saved['block'], saved['global_step']
        if (folder / 'history.json').exists():
            history = [row for row in shared.load(folder / 'history.json') if row['block'] <= start]
        if source_path != folder / 'last.pt':
            shared.save_checkpoint(folder / 'fork_full.pt', saved)
        del saved
    shared.freeze(folder / 'environment.json', {'initial_weights_sha256': initial_hash, 'GPU': torch.cuda.get_device_name(0),
                  'torch': torch.__version__, 'python': __import__('sys').executable, 'EMA': False})
    shared.event('training_started', name=name, start=start, final=final)
    for block_index in range(start, final):
        block, started = block_index + 1, time.monotonic()
        sampling.epoch = block_index
        objective, correct, seen, maximum_gradient = 0., 0, 0, 0.
        exposures = []
        torch.cuda.reset_peak_memory_stats()
        for batch_index, batch in enumerate(train_loader):
            shared.require(Counter(batch['labels'].tolist()) == {0.: 16, 1.: 16}, 'Original class quota')
            override = None
            if config['tail'] and config['schedule'] == 'low':
                progress = step - 7000
                override = 1e-6 + .5 * (shared.rate_for(7000) - 1e-6) * (1 + math.cos(math.pi * progress / 1749))
            result = train_step(model, optimizer, batch, step, microbatch=8, rate_override=override)
            step += 1
            seen += 32
            objective += result['hard_BCE'] * 32
            correct += int(((result['logits'] >= 0) == (batch['labels'] >= .5)).sum())
            maximum_gradient = max(maximum_gradient, result['gradient'])
            exposures.extend({'image_id': identity, 'label': int(batch['labels'][index]), 'global_step': step,
                              **{field: batch[field][index] for field in EXPOSURE}} for index, identity in enumerate(batch['image_ids']))
            if batch_index % 10 == 0:
                shared.status('training', name=name, block=block, global_step=step, loss=result['hard_BCE'], gradient=result['gradient'])
            if batch_index == 0 and block == (41 if config['tail'] else 1):
                shared.save(folder / 'first_batch.json', {'passed': True, 'loss': result['hard_BCE'], 'gradient': result['gradient']})
                shared.event('first_batch_checked', name=name, block=block, loss=result['hard_BCE'])
        shared.require(seen == 5600 and step == block * 175, 'Block update/exposure mismatch')
        if config['seed'] == 17 and not config['tail']:
            reference = shared.ROOT / (f'runs/V12_D0_s17/exposure/epoch{block:03d}.csv' if config['transfer'] else f'runs/P68_B0_s17/exposure/epoch{block:03d}.csv')
            expected = shared.read_rows(reference)
            shared.require([(row['image_id'], str(row['label'])) for row in exposures] == [(row['image_id'], row['label']) for row in expected], 'Original order differs from matched parent')
        shared.table(folder / f'exposure/block{block:03d}.csv', exposures)
        checkpoint = folder / f'checkpoints/raw/block{block:03d}.pt'
        shared.save_checkpoint(checkpoint, {'model': shared.old.base.bridge.state_cpu(model), 'kind': 'raw', 'block': block,
                              'config': config, 'configuration_sha256': config_hash})
        native = shared.predict(model, select_loader, {'name': name, 'block': block})
        shared.table(folder / f'select/raw/block{block:03d}.csv', native)
        shared.table(folder / f'groups/raw/block{block:03d}.csv', shared.groups(native))
        processing, extended = {}, {}
        if block in shared.PANEL_BLOCKS or config['tail']:
            conditions = shared.TAIL_PANEL if config['tail'] else shared.DAILY
            collected = shared.panel_predict(model, shared.role('select_panel256'), conditions, {'name': name, 'block': block})
            for condition in conditions:
                values = [row for row in collected if row['condition'] == condition]
                processing[condition] = shared.metrics(values)
            shared.table(folder / f'processing/raw/block{block:03d}.csv', collected)
        if block in shared.NEW_BLOCKS:
            collected = shared.panel_predict(model, shared.role('select600'), shared.NEW, {'name': name, 'block': block})
            for condition in shared.NEW:
                values = [row for row in collected if row['condition'] == condition]
                extended[condition] = shared.metrics(values)
            shared.table(folder / f'history_panel/raw/block{block:03d}.csv', collected)
        record = {'block': block, 'global_step': step, 'at': shared.timestamp(), 'train_BCE': objective / seen,
                  'train_accuracy': correct / seen, 'selection': shared.metrics(native), 'processing': processing,
                  'history_panel': extended, 'maximum_gradient': maximum_gradient,
                  'learning_rate': optimizer.param_groups[0]['lr'], 'seconds': time.monotonic() - started,
                  'peak_cuda_bytes': torch.cuda.max_memory_allocated(), 'checkpoint_sha256': shared.digest(checkpoint)}
        shared.save_checkpoint(folder / 'last.pt', {'model': shared.old.base.bridge.state_cpu(model), 'optimizer': optimizer.state_dict(),
                              'rng': shared.old.base.bridge.legacy.rng_state(), 'loader_rng': train_loader.generator.get_state(),
                              'block': block, 'global_step': step, 'configuration_sha256': config_hash, 'record': record})
        history.append(record)
        shared.save(folder / 'history.json', history)
        shared.table(folder / 'metrics.csv', [{'block': row['block'], 'global_step': row['global_step'], 'train_BCE': row['train_BCE'],
                                              'train_accuracy': row['train_accuracy'], **row['selection']} for row in history])
        shared.event('block_complete', name=name, block=block, selection=record['selection'], seconds=record['seconds'])
    coverage = Counter()
    for path in sorted((folder / 'exposure').glob('block*.csv')):
        coverage.update(row['image_id'] for row in shared.read_rows(path))
    shared.require(len(coverage) == len(members), 'Some training originals unexposed')
    shared.require(sum(coverage.values()) == config['updates'] * 32, 'Total exposure differs')
    shared.table(folder / 'coverage.csv', [{'image_id': identity, 'exposures': count} for identity, count in coverage.items()])
    shared.save(folder / 'result.json', {'completed': True, 'updates': config['updates'], 'fit_images': len(members),
                'exposures': sum(coverage.values()), 'at': shared.timestamp(), 'EMA': False})
    shared.event('training_complete', name=name, updates=config['updates'])
    del model, optimizer, train_loader, select_loader
    gc.collect()
    torch.cuda.empty_cache()

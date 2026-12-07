from collections import Counter
import copy
import gc
import hashlib
import json
import time

import numpy as np
import torch

from hypotheses_v16.runner import train_step as archived_train_step
from history_control_v22 import common as shared
from history_control_v22.data import Sampler, TrainingImages, collate, loader
from history_control_v22.evaluation import evaluate_saved
from history_control_v22.models import model_for


FIELDS = ('condition', 'original', 'chain', 'scale', 'kernel', 'subsampling', 'jpeg_count', 'resize_count',
          'flipped', 'data_cycle', 'data_position', 'historical_group', 'geometry_json', 'pixel_sha256')


def train_step(model, optimizer, batch, step, schedule='OLD'):
    return archived_train_step(model, optimizer, batch, step, microbatch=8, rate_override=shared.rate(step, schedule))


def batch_digest(batch):
    value = hashlib.sha256(json.dumps({'ids': batch['image_ids'], 'labels': batch['labels'].tolist(),
                                     'geometry': batch['geometry_json']}, sort_keys=True).encode())
    for image in batch['images']:
        value.update(image.contiguous().numpy().tobytes())
    return value.hexdigest()


def equal_tree(first, second):
    if isinstance(first, torch.Tensor):
        return isinstance(second, torch.Tensor) and torch.equal(first.cpu(), second.cpu())
    if isinstance(first, dict):
        return first.keys() == second.keys() and all(equal_tree(value, second[key]) for key, value in first.items())
    if isinstance(first, (list, tuple)):
        return len(first) == len(second) and all(equal_tree(left, right) for left, right in zip(first, second))
    if isinstance(first, np.ndarray):
        return np.array_equal(first, second)
    return first == second


def reserve(name, config):
    path = shared.STATE / 'budget.json'
    ledger = shared.load(path) if path.exists() else {'maximum_updates': 43750, 'engineering_updates': 0, 'attempts': []}
    if not any(row['name'] == name for row in ledger['attempts']):
        updates = 875 if config['tail'] else 7000
        shared.require(sum(row['reserved_updates'] for row in ledger['attempts']) + updates <= 43750, 'Formal budget exceeded')
        ledger['attempts'].append({'name': name, 'reserved_updates': updates, 'completed_updates': 0, 'status': 'running'})
        shared.save(path, ledger)


def account(name, updates, complete=False):
    path = shared.STATE / 'budget.json'
    ledger = shared.load(path)
    for row in ledger['attempts']:
        if row['name'] == name:
            row.update(completed_updates=updates, status='completed' if complete else 'running')
    shared.save(path, ledger)
    shared.table(shared.STATE / 'attempt_ledger.csv', ledger['attempts'])


def restore_loader(batches, sampler, saved, next_block):
    sampler.epoch = next_block
    iter(batches)
    shared.restore_rng(saved['rng'])
    batches.generator.set_state(saved['loader_rng'])


def early_replay(folder, record, model, exposures):
    old_folder = shared.ROOT / 'runs/V16_F_S_s17'
    old = torch.load(old_folder / 'checkpoints/raw/block001.pt', map_location='cpu', weights_only=False)
    tensor_differences = {key: float((value.detach().cpu().double() - old['model'][key].double()).abs().max())
                          for key, value in model.state_dict().items()}
    expected = shared.load(old_folder / 'history.json')[0]
    fields = ('train_objective', 'train_BCE', 'train_accuracy', 'gradient_norm_max', 'learning_rate')
    scalar_differences = {field: abs(record[field] - expected[field]) for field in fields}
    first = shared.load(folder / 'first_batch.json')
    old_first = shared.load(old_folder / 'first_batch.json')
    old_exposures = shared.read_rows(old_folder / 'exposure/block001.csv')
    common_fields = [field for field in old_exposures[0] if field not in ('global_step',)]
    def canonical(value):
        return '' if value is None else str(value)
    mismatches = sum(any(canonical(actual[field]) != canonical(reference[field]) for field in common_fields)
                     for actual, reference in zip(exposures, old_exposures))
    passed = (max(tensor_differences.values()) == 0 and max(scalar_differences.values()) <= 1e-12
              and first['loss'] == old_first['loss'] and first['gradient'] == old_first['gradient']
              and len(exposures) == len(old_exposures) and mismatches == 0)
    result = {'passed': passed, 'model_max_abs_difference': max(tensor_differences.values()),
              'scalar_differences': scalar_differences, 'exposure_mismatches': mismatches,
              'first_batch_exact': first['loss'] == old_first['loss'] and first['gradient'] == old_first['gradient'],
              'missing_historical_fields': ['pixel_sha256', 'geometry_json'],
              'pixel_identity_checked_against_legacy_entry_in_preflight': True,
              'historical_optimizer_at_b1_missing': True}
    shared.save(shared.STATE / 'checks/seed17_block001_replay.json', result)
    shared.require(passed, 'Seed17 first-block replay failed; dependent training stopped')


def verify_exposure(config, block, exposures):
    if config['recipe'] == 'M':
        return
    source = shared.ROOT / f"runs/V22_M_OLD_s{config['seed']}/exposure/block{block:03d}.csv"
    expected = shared.read_rows(source)
    shared.require(len(expected) == len(exposures), 'Matched parent exposure count differs')
    for actual, reference in zip(exposures, expected):
        shared.require(actual['image_id'] == reference['image_id'] and str(actual['label']) == reference['label'],
                       'Original image stream differs')
        unchanged = ((config['recipe'] == 'NR' and reference['condition'] != 'raw')
                     or (config['recipe'] == 'GE' and reference['chain'] not in ('pre', 'mid'))
                     or (config['recipe'] == 'NR_GE' and reference['chain'] == 'direct'))
        if unchanged:
            shared.require(actual['pixel_sha256'] == reference['pixel_sha256'], 'Untouched slot pixel mismatch')


def train(config):
    name = config['name']
    folder = shared.run_path(name)
    if (folder / 'result.json').exists():
        shared.require(shared.load(folder / 'result.json')['completed'], 'Invalid run completion')
        return
    shared.check_pause()
    shared.verify_contract()
    reserve(name, config)
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    shared.freeze(folder / 'config.json', config)
    shared.setup(config['seed'])
    model = model_for().cuda()
    initial_hash = shared.state_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4, betas=(.9, .999))
    members = shared.role('fit6800')
    sampler = Sampler(members, config['recipe'], config['seed'])
    batches = loader(TrainingImages(members, config['recipe'], config['seed']), sampler)
    start, step, history = 0, 0, []
    restore_path = folder / 'last.pt'
    if restore_path.exists():
        saved = torch.load(restore_path, map_location='cpu', weights_only=False)
        shared.require(saved['configuration_sha256'] == config_hash, 'Resume configuration changed')
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        start, step = saved['block'], saved['global_step']
        history = saved['history']
        restore_loader(batches, sampler, saved, start)
        del saved
        if name == 'V22_M_OLD_s17' and start >= 1:
            receipt = shared.STATE / 'checks/seed17_block001_replay.json'
            shared.require(receipt.exists() and shared.load(receipt)['passed'],
                           'Cannot bypass a failed or missing first-block replay on resume')
    elif config['tail']:
        origin = shared.run_path(config['parent']) / 'checkpoints/resume/block035.pt'
        saved = torch.load(origin, map_location='cpu', weights_only=False)
        shared.require(saved['block'] == 35 and saved['global_step'] == 6125, 'Not an exact b35 tail source')
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        start, step = 35, 6125
        history = copy.deepcopy(saved['history'])
        restore_loader(batches, sampler, saved, start)
        shared.freeze(folder / 'branch_origin.json', {'checkpoint': str(origin.relative_to(shared.ROOT)),
                      'sha256': shared.digest(origin), 'model_optimizer_rng_loader_same': True})
        del saved
    shared.freeze(folder / 'environment.json', {'initial_weights_sha256': initial_hash,
                  'python': __import__('sys').executable, 'torch': torch.__version__,
                  'GPU': torch.cuda.get_device_name(0), 'workers': 4, 'prefetch_factor': 2,
                  'microbatch': 8, 'gradient_accumulations': 4, 'ordinary_only': True})
    shared.event('training_started', name=name, recipe=config['recipe'], schedule=config['schedule'], start_block=start)
    first_step = 6125 if config['tail'] else 0
    for block_index in range(start, 40):
        shared.check_pause()
        sampler.epoch = block_index
        block = block_index + 1
        started = time.perf_counter()
        previous = started
        sums = Counter()
        exposures = []
        torch.cuda.reset_peak_memory_stats()
        for batch_index, batch in enumerate(batches):
            sums['data_wait_seconds'] += time.perf_counter() - previous
            result = train_step(model, optimizer, batch, step, config['schedule'])
            step += 1
            sums['seen'] += 32
            sums['correct'] += int(((result['logits'] >= 0) == (batch['labels'] >= .5)).sum())
            sums['objective'] += result['objective'] * 32
            sums['hard_BCE'] += result['hard_BCE'] * 32
            sums['gradient_max'] = max(sums['gradient_max'], result['gradient'])
            exposures.extend({'image_id': identity, 'label': int(batch['labels'][index]), 'global_step': step,
                              **{field: batch[field][index] for field in FIELDS}}
                             for index, identity in enumerate(batch['image_ids']))
            if block == 1 and batch_index == 0:
                shared.save(folder / 'first_batch.json', {'loss': result['objective'], 'gradient': result['gradient'], 'EMA': False})
            if not config['tail'] and block == 36 and batch_index < 2:
                shared.checkpoint(folder / f'checks/replay_step{step:05d}.pt',
                                  {'model': shared.state_cpu(model), 'optimizer': optimizer.state_dict(),
                                   'rng': shared.snapshot_rng(), 'batch_digest': batch_digest(batch),
                                   'logits': result['logits'], 'global_step': step,
                                   'loader_rng': batches.generator.get_state()})
            if batch_index % 10 == 0:
                shared.status('training', name=name, block=block, global_step=step, loss=result['objective'],
                              gradient=result['gradient'], learning_rate=shared.rate(step - 1, config['schedule']),
                              data_wait_seconds=sums['data_wait_seconds'], pause_pending=(shared.STATE / 'pause.request').exists())
            previous = time.perf_counter()
        shared.require(sums['seen'] == 5600 and step == block * 175, 'Update/exposure mismatch')
        verify_exposure(config, block, exposures)
        shared.table(folder / f'exposure/block{block:03d}.csv', exposures)
        checkpoint = folder / f'checkpoints/raw/block{block:03d}.pt'
        shared.checkpoint(checkpoint, {'model': shared.state_cpu(model), 'block': block, 'global_step': step,
                          'kind': 'raw', 'config': config, 'configuration_sha256': config_hash})
        conditions = ('P0_RAW',)
        if block in (20, 30):
            conditions += shared.CORE
        if block in (35, 40):
            conditions = shared.ALL
        values = evaluate_saved(model, folder, block, conditions=conditions)
        shared.save(folder / f'summaries/block{block:03d}.json', values)
        record = {'block': block, 'global_step': step, 'at': shared.timestamp(),
                  'train_objective': sums['objective'] / 5600, 'train_BCE': sums['hard_BCE'] / 5600,
                  'train_accuracy': sums['correct'] / 5600, 'gradient_norm_max': sums['gradient_max'],
                  'learning_rate': shared.rate(step - 1, config['schedule']), 'selection': values['P0_RAW'],
                  'processing': {key: value for key, value in values.items() if key != 'P0_RAW'},
                  'data_wait_seconds': sums['data_wait_seconds'], 'seconds': time.perf_counter() - started,
                  'peak_cuda_bytes': torch.cuda.max_memory_allocated(),
                  'checkpoint_sha256': shared.digest(checkpoint)}
        history.append(record)
        complete = {'model': shared.state_cpu(model), 'optimizer': optimizer.state_dict(), 'rng': shared.snapshot_rng(),
                    'loader_rng': batches.generator.get_state(), 'block': block, 'global_step': step,
                    'history': history, 'configuration_sha256': config_hash,
                    'sampler': {'epoch': block_index, 'next_epoch': block, 'keys_deterministic': True,
                                'next_cycle_and_position': list(divmod(step, sampler.cycle_steps))}}
        shared.checkpoint(folder / 'last.pt', complete)
        if block in (1, 20, 30, 35, 40):
            shared.checkpoint(folder / f'checkpoints/resume/block{block:03d}.pt', complete)
        del complete
        shared.save(folder / 'history.json', history)
        shared.table(folder / 'metrics.csv', [{'block': item['block'], 'global_step': item['global_step'],
                      'train_BCE': item['train_BCE'], 'train_accuracy': item['train_accuracy'],
                      'learning_rate': item['learning_rate'], **item['selection']} for item in history])
        account(name, step - first_step)
        shared.event('block_complete', name=name, block=block, global_step=step, seconds=record['seconds'],
                     selection=record['selection'], data_wait_seconds=record['data_wait_seconds'])
        if name == 'V22_M_OLD_s17' and block == 1:
            early_replay(folder, record, model, exposures)
        if name == 'V22_M_OLD_s17' and block > 1:
            old_path = shared.ROOT / f'runs/V16_F_S_s17/checkpoints/raw/block{block:03d}.pt'
            if old_path.exists():
                old = torch.load(old_path, map_location='cpu', weights_only=False)
                shared.require(equal_tree(shared.state_cpu(model), old['model']), 'Seed17 old model replay differs at block ' + str(block))
                del old
    coverage = Counter()
    for path in (folder / 'exposure').glob('block*.csv'):
        coverage.update(row['image_id'] for row in shared.read_rows(path))
    expected = 28000 if config['tail'] else 224000
    shared.require(sum(coverage.values()) == expected, 'Exposure accounting mismatch')
    if not config['tail']:
        shared.require(set(coverage) == {row['image_id'] for row in members}, 'Incomplete training image coverage')
    shared.table(folder / 'coverage.csv', [{'image_id': key, 'exposures': value} for key, value in coverage.items()])
    shared.save(folder / 'result.json', {'completed': True, 'formal_updates': 875 if config['tail'] else 7000,
                'path_updates': 7000, 'original_exposures': expected, 'covered_originals': len(coverage),
                'EMA': False, 'at': shared.timestamp()})
    account(name, 875 if config['tail'] else 7000, complete=True)
    del model, optimizer, batches
    gc.collect()
    torch.cuda.empty_cache()
    shared.event('training_complete', name=name)


def tail_replay(parent_name):
    destination = shared.STATE / 'checks' / (parent_name + '_tail_resume.json')
    if destination.exists():
        shared.require(shared.load(destination)['passed'], 'Existing tail replay failed')
        return
    folder = shared.run_path(parent_name)
    config = shared.load(folder / 'config.json')
    saved = torch.load(folder / 'checkpoints/resume/block035.pt', map_location='cpu', weights_only=False)
    shared.setup(config['seed'])
    model = model_for().cuda()
    model.load_state_dict(saved['model'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    optimizer.load_state_dict(saved['optimizer'])
    members = shared.role('fit6800')
    sampler = Sampler(members, 'M', config['seed'])
    batches = loader(TrainingImages(members, 'M', config['seed']), sampler)
    restore_loader(batches, sampler, saved, 35)
    ledger_path = shared.STATE / 'budget.json'
    ledger = shared.load(ledger_path)
    ledger['engineering_updates'] += 2
    shared.require(ledger['engineering_updates'] <= 32, 'Engineering update budget exceeded')
    shared.save(ledger_path, ledger)
    checks = []
    for offset, batch in enumerate(batches):
        if offset >= 2:
            break
        result = train_step(model, optimizer, batch, 6125 + offset, 'OLD')
        expected = torch.load(folder / f'checks/replay_step{6126 + offset:05d}.pt', map_location='cpu', weights_only=False)
        passed = (batch_digest(batch) == expected['batch_digest']
                  and equal_tree(shared.state_cpu(model), expected['model'])
                  and equal_tree(optimizer.state_dict(), expected['optimizer'])
                  and equal_tree(shared.snapshot_rng(), expected['rng'])
                  and torch.equal(batches.generator.get_state(), expected['loader_rng'])
                  and torch.equal(result['logits'], expected['logits']))
        checks.append({'step': 6126 + offset, 'passed': passed})
        shared.require(passed, 'Original-LR full-state tail replay failed')
    shared.freeze(destination, {'passed': True, 'checks': checks, 'discarded_engineering_updates': 2})
    del model, optimizer, batches
    gc.collect()
    torch.cuda.empty_cache()

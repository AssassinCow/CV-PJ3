from collections import Counter
import gc
import hashlib
import json
import time

import numpy as np
import torch
from torch.nn import functional

from hypotheses_v16.runner import microbatch_order
from history_control_v22.training import equal_tree
from complementary_residual_v23 import common as shared
from complementary_residual_v23.data import Sampler, TrainingImages, collate, loader
from complementary_residual_v23.evaluation import evaluate_saved
from complementary_residual_v23.models import forward, model_for


FIELDS = ('condition', 'original', 'chain', 'scale', 'kernel', 'subsampling', 'jpeg_count', 'resize_count',
          'flipped', 'data_cycle', 'data_position', 'historical_group', 'geometry_json', 'pixel_sha256')


def train_step(model, optimizer, batch, step, profile=False):
    model.train()
    rate = shared.previous.legacy.rate_for(step)
    for group in optimizer.param_groups:
        group['lr'] = rate
    optimizer.zero_grad(set_to_none=True)
    count = len(batch['labels'])
    shared.require(count == 32, 'V23 batch must have32 originals')
    outputs = torch.empty(count)
    order = microbatch_order(batch['labels'])
    objective, hard_bce = 0., 0.
    timings = []
    for offset in range(0, count, 8):
        indices = order[offset:offset + 8]
        if profile:
            begin = torch.cuda.Event(enable_timing=True)
            copied = torch.cuda.Event(enable_timing=True)
            computed = torch.cuda.Event(enable_timing=True)
            begin.record()
        images = torch.stack([batch['images'][index] for index in indices]).cuda(non_blocking=True)
        labels = batch['labels'][indices].cuda(non_blocking=True)
        shared.require(int(labels.sum()) == 4, 'V23 BN microbatch must contain4+4')
        if profile:
            copied.record()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = forward(model, images).float()
            loss = functional.binary_cross_entropy_with_logits(logits, labels, reduction='sum') / count
            hard = functional.binary_cross_entropy_with_logits(logits.detach(), labels, reduction='sum') / count
        shared.require(bool(torch.isfinite(loss)), 'Nonfinite V23 objective')
        loss.backward()
        if profile:
            computed.record()
            timings.append((begin, copied, computed))
        objective += float(loss.detach())
        hard_bce += float(hard)
        outputs[indices] = logits.detach().cpu()
    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
    optimizer.step()
    result = {'objective': objective, 'hard_BCE': hard_bce, 'logits': outputs, 'gradient': float(gradient)}
    if profile:
        torch.cuda.synchronize()
        result['H2D_milliseconds'] = sum(begin.elapsed_time(copied) for begin, copied, computed in timings)
        result['forward_backward_milliseconds'] = sum(copied.elapsed_time(computed) for begin, copied, computed in timings)
    return result


def restore_loader(batches, sampler, saved, next_block):
    sampler.epoch = next_block
    iter(batches)
    shared.restore_rng(saved['rng'])
    batches.generator.set_state(saved['loader_rng'])


def verify_exposure(config, block, exposures):
    if config['role'] != 'fit6800':
        return
    path = shared.run_path(f"V22_M_OLD_s{config['seed']}") / f'exposure/block{block:03d}.csv'
    expected = shared.read_rows(path)
    shared.require(len(expected) == len(exposures), 'Parent exposure count differs')
    for actual, reference in zip(exposures, expected):
        shared.require(actual['image_id'] == reference['image_id'] and str(actual['label']) == reference['label'],
                       'V23 original stream changed')
        for field in FIELDS:
            actual_value = '' if actual[field] is None else str(actual[field])
            shared.require(actual_value == reference[field], 'V23 parent pixel/metadata mismatch: ' + field)


def train(run):
    name = run['id']
    folder = shared.run_path(name)
    if (folder / 'result.json').exists():
        shared.require(shared.load(folder / 'result.json')['completed'], 'Incomplete cached result')
        return
    shared.check_pause()
    shared.verify_contract()
    shared.reserve(name)
    config = shared.configuration(run)
    shared.freeze(folder / 'config.json', config)
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    shared.setup(config['seed'])
    model = model_for(config['model']).cuda()
    initial_hash = shared.state_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4, betas=(.9, .999))
    members = shared.role(config['role'])
    sampler = Sampler(members, 'M', config['seed'])
    batches = loader(TrainingImages(members, 'M', config['seed']), sampler, workers=config['workers'])
    start, step, history = 0, 0, []
    if (folder / 'last.pt').exists():
        saved = torch.load(folder / 'last.pt', map_location='cpu', weights_only=False)
        shared.require(saved['configuration_sha256'] == config_hash, 'V23 resume configuration changed')
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        start, step, history = saved['block'], saved['global_step'], saved['history']
        restore_loader(batches, sampler, saved, start)
        del saved
    shared.freeze(folder / 'environment.json', {'initial_weights_sha256': initial_hash, 'python': __import__('sys').executable,
                  'torch': torch.__version__, 'GPU': torch.cuda.get_device_name(0), 'workers': config['workers'],
                  'microbatch': 8, 'gradient_accumulations': 4, 'ordinary_only': True,
                  'EMA': False, 'parameters': sum(parameter.numel() for parameter in model.parameters())})
    shared.event('training_started', name=name, role=config['role'], start_block=start)
    for block_index in range(start, 40):
        shared.check_pause()
        shared.verify_contract()
        sampler.epoch = block_index
        block = block_index + 1
        started = time.perf_counter()
        previous = started
        sums = Counter()
        exposures = []
        torch.cuda.reset_peak_memory_stats()
        for batch_index, batch in enumerate(batches):
            sums['data_wait_seconds'] += time.perf_counter() - previous
            update_started = time.perf_counter()
            result = train_step(model, optimizer, batch, step, profile=batch_index < 2)
            sums['step_seconds'] += time.perf_counter() - update_started
            sums['H2D_milliseconds'] += result.get('H2D_milliseconds', 0.)
            sums['forward_backward_milliseconds'] += result.get('forward_backward_milliseconds', 0.)
            step += 1
            sums['correct'] += int(((result['logits'] >= 0) == (batch['labels'] >= .5)).sum())
            sums['objective'] += result['objective'] * 32
            sums['hard_BCE'] += result['hard_BCE'] * 32
            sums['gradient_max'] = max(sums['gradient_max'], result['gradient'])
            exposures.extend({'image_id': identity, 'label': int(batch['labels'][index]), 'global_step': step,
                              **{field: batch[field][index] for field in FIELDS}}
                             for index, identity in enumerate(batch['image_ids']))
            if block == 1 and batch_index == 0:
                shared.save(folder / 'first_batch.json', {'loss': result['objective'], 'gradient': result['gradient'], 'EMA': False})
            if batch_index % 10 == 0:
                shared.status('training', name=name, role=config['role'], block=block, global_step=step,
                              loss=result['objective'], gradient=result['gradient'],
                              learning_rate=shared.previous.legacy.rate_for(step - 1),
                              data_wait_seconds=sums['data_wait_seconds'], train_step_seconds=sums['step_seconds'])
            previous = time.perf_counter()
        shared.require(step == block * 175 and len(exposures) == 5600, 'V23 update accounting mismatch')
        training_seconds = time.perf_counter() - started
        verify_exposure(config, block, exposures)
        shared.table(folder / f'exposure/block{block:03d}.csv', exposures)
        save_started = time.perf_counter()
        checkpoint = folder / f'checkpoints/raw/block{block:03d}.pt'
        shared.checkpoint(checkpoint, {'model': shared.state_cpu(model), 'block': block, 'global_step': step,
                                     'kind': 'raw', 'config': config, 'configuration_sha256': config_hash})
        checkpoint_seconds = time.perf_counter() - save_started
        values = {}
        if config['select_role'] is not None:
            conditions = shared.ALL if block in (35, 40) else ('P0_RAW',)
            values = evaluate_saved(model, folder, block, conditions=conditions)
            shared.save(folder / f'summaries/block{block:03d}.json', values)
        record = {'block': block, 'global_step': step, 'at': shared.timestamp(),
                  'train_objective': sums['objective'] / 5600, 'train_BCE': sums['hard_BCE'] / 5600,
                  'train_accuracy': sums['correct'] / 5600, 'gradient_norm_max': sums['gradient_max'],
                  'learning_rate': shared.previous.legacy.rate_for(step - 1), 'selection': values.get('P0_RAW'),
                  'processing': {key: value for key, value in values.items() if key != 'P0_RAW'},
                  'data_wait_seconds': sums['data_wait_seconds'], 'train_step_seconds': sums['step_seconds'],
                  'training_seconds': training_seconds, 'checkpoint_seconds': checkpoint_seconds,
                  'H2D_milliseconds_first_two_steps': sums['H2D_milliseconds'],
                  'forward_backward_milliseconds_first_two_steps': sums['forward_backward_milliseconds'],
                  'images_per_second_training': 5600 / training_seconds,
                  'data_wait_fraction': sums['data_wait_seconds'] / training_seconds,
                  'seconds': time.perf_counter() - started, 'peak_cuda_bytes': torch.cuda.max_memory_allocated(),
                  'checkpoint_sha256': shared.digest(checkpoint)}
        history.append(record)
        complete = {'model': shared.state_cpu(model), 'optimizer': optimizer.state_dict(), 'rng': shared.snapshot_rng(),
                    'loader_rng': batches.generator.get_state(), 'block': block, 'global_step': step, 'history': history,
                    'configuration_sha256': config_hash, 'sampler': {'next_epoch': block,
                    'next_cycle_and_position': list(divmod(step, sampler.cycle_steps)), 'keys_deterministic': True}}
        shared.checkpoint(folder / 'last.pt', complete)
        if block in (1, 20, 30, 35, 40):
            shared.checkpoint(folder / f'checkpoints/resume/block{block:03d}.pt', complete)
        del complete
        shared.save(folder / 'history.json', history)
        shared.table(folder / 'metrics.csv', [{'block': item['block'], 'train_BCE': item['train_BCE'],
                      'train_accuracy': item['train_accuracy'], 'learning_rate': item['learning_rate'],
                      **(item['selection'] or {})} for item in history])
        shared.account(name, step)
        shared.event('block_complete', name=name, **record)
    coverage = Counter()
    for path in (folder / 'exposure').glob('block*.csv'):
        coverage.update(row['image_id'] for row in shared.read_rows(path))
    shared.require(sum(coverage.values()) == 224000 and set(coverage) == {row['image_id'] for row in members},
                   'V23 original coverage incomplete')
    shared.table(folder / 'coverage.csv', [{'image_id': identity, 'exposures': count} for identity, count in sorted(coverage.items())])
    shared.save(folder / 'result.json', {'completed': True, 'formal_updates': 7000, 'original_exposures': 224000,
                'covered_originals': len(coverage), 'EMA': False, 'at': shared.timestamp()})
    shared.account(name, 7000, complete=True)
    del model, optimizer, batches
    gc.collect()
    torch.cuda.empty_cache()
    shared.event('training_complete', name=name)

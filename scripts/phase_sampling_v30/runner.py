"""Gated paired training and development-only checkpoint review."""
import argparse
from collections import Counter
import gc
import hashlib
import os
from pathlib import Path
import time

import numpy as np
import psutil
import torch
from torch import nn
from scipy.special import expit

from scripts.phase_sampling_v30 import common as c
from scripts.phase_sampling_v30.data import Development, TrainingImages, Tickets, loader, role, training_loader
from scripts.phase_sampling_v30.models import build_model, selectors
from scripts.cross_scale_v28.runner import metrics
from scripts.cross_scale_v28.selection import bn_choice
from scripts.content_condition_v29.selection import select


def evaluate(model, name, tag, config, conditions=None, phase_panel=False):
    old, _, _, io = c.legacy()
    rng = io.rng_state()
    model.eval()
    records, summaries = [], {}
    try:
        with torch.inference_mode():
            for condition in conditions or config['conditions']:
                grouped = {str(tuple(phase)): [] for phase in config['phases']} if phase_panel else {'(0, 0)': []}
                for batch in loader(Development(name, condition), workers=0):
                    images = old.base.normalized(torch.stack(batch['images']).cuda(non_blocking=True))
                    for key in grouped:
                        dy, dx = map(int, key.strip('()').split(','))
                        logits = model(torch.roll(images, (dy, dx), (-2, -1))).flatten().float().cpu().tolist()
                        grouped[key].extend({'image_id': identity, 'label': int(label), 'condition': condition,
                            'phase': key, 'logit': logit, 'probability': float(expit(logit)), 'prediction': int(logit >= 0)}
                            for identity, label, logit in zip(batch['image_ids'], batch['labels'], logits))
                for key, current in grouped.items():
                    c.require([row['image_id'] for row in current] == [row['image_id'] for row in role(name)], 'Eval ID mismatch')
                    summaries[condition+'|'+key if phase_panel else condition] = metrics(current)
                    records.extend(current)
    finally:
        io.restore_rng(rng)
    summary = {'conditions': summaries}
    if phase_panel:
        summary['worst_BA'] = min(row['BA'] for row in summaries.values())
        summary['mean_AUC'] = float(np.mean([row['AUC'] for row in summaries.values()]))
        reference = np.array([row['logit'] for row in records if row['phase'] == '(0, 0)'])
        summary['mean_abs_logit_drift'] = float(np.mean([
            np.abs(np.array([row['logit'] for row in records if row['phase'] == str(tuple(phase))])-reference).mean()
            for phase in config['phases'][1:]]))
    elif 'P0_RAW' in summaries:
        summary['raw'] = summaries['P0_RAW']
        summary['G'] = {key: float(np.mean([summaries[condition][key] for condition in config['conditions'][1:]]))
                        for key in ('BA', 'BCE', 'AUC', 'Real_recall', 'AI_recall')}
    c.table(c.RUN/f'predictions/{name}/{tag}.csv', records)
    c.save(c.RUN/f'predictions/{name}/{tag}.json', summary)
    return summary


def cache_paths(config):
    from scripts.cross_scale_v28 import data as original
    paths = {name+'|'+condition: str(original.panel_path(name, condition))
             for name in ('select600', 'cal600') for condition in config['conditions']}
    paths.update({'scale128|'+condition: str(original.panel_path('scale128', condition))
                  for condition in ['P0_RAW']+config['W_conditions']})
    c.save(c.STATE/'panels.json', paths)
    return paths


def preflight(config):
    from scripts.architecture_methods_models_v1 import Ferret
    c.require(c.load(c.STATE/'checks/CPU.json')['passed'], 'CPU checks missing')
    old, train_step, _, io = c.legacy()
    old.setup()
    sampler, batches = training_loader({**config, 'workers': 0}, 'APS')
    sampler.epoch = 0
    batch = next(iter(batches))
    model = build_model('APS').cuda().eval()
    baseline = Ferret().cuda().eval()
    checkpoint = c.ROOT/'runs/V16_F_S_s17/checkpoints/raw/block040.pt'
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)['model']
    model.load_state_dict(state, strict=True)
    baseline.load_state_dict(state, strict=True)
    for _, selector in selectors(model):
        selector.forced_phase = 0
    images = old.base.normalized(torch.stack(batch['images'][:8]).cuda())
    with torch.inference_mode():
        assert torch.equal(model(images), baseline(images))
    replay = []
    with torch.inference_mode():
        for evaluation_batch in loader(Development('select600', 'P0_RAW')):
            normalized = old.base.normalized(torch.stack(evaluation_batch['images']).cuda())
            replay.extend(model(normalized).flatten().cpu().tolist())
    previous = [row for row in c.rows(c.ROOT/'runs/V28_TAIL_FS_s17/predictions/select600/raw_block040.csv')
                if row['condition'] == 'P0_RAW']
    replay_error = float(np.max(np.abs(np.array(replay)-np.array([float(row['logit']) for row in previous]))))
    c.require(replay_error == 0, 'Original b40 replay failed')
    del model, baseline
    torch.cuda.empty_cache()
    old.setup()
    model = build_model('APS').cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    records = []
    torch.cuda.reset_peak_memory_stats()
    for step in range(2):
        saved = {'model': io.cpu_state(model), 'optimizer': optimizer.state_dict(), 'rng': io.rng_state()}
        if step == 1:
            io.checkpoint(c.STATE/'checks/recovery.pt', saved)
        began = time.perf_counter()
        result = train_step(model, optimizer, batch, step, microbatch=8)
        records.append({'update': step+1, 'BCE': result['hard_BCE'], 'seconds': time.perf_counter()-began,
                        'gradient': result['gradient']})
        if step == 1:
            expected = io.cpu_state(model)
            saved = torch.load(c.STATE/'checks/recovery.pt', map_location='cpu', weights_only=False)
            model.load_state_dict(saved['model'], strict=True)
            optimizer.load_state_dict(saved['optimizer'])
            io.restore_rng(saved['rng'])
            repeated = train_step(model, optimizer, batch, step, microbatch=8)
            c.require(repeated['hard_BCE'] == result['hard_BCE'], 'Recovery BCE differs')
            c.require(all(torch.equal(value, model.state_dict()[key].detach().cpu()) for key, value in expected.items()),
                      'Recovery state differs')
    peak = torch.cuda.max_memory_allocated()
    c.require(peak < 10.5*1024**3, 'GPU memory exceeded budget')
    old_dataset = old.TrainingImages(role('fit6800'), 'F_S')
    shift_tickets = next(iter(Tickets('SHIFT')))
    shifted_dataset = TrainingImages()
    for key in shift_tickets:
        expected_pixels = torch.roll(old_dataset[key[:8]]['images'], key[-2:], (-2, -1))
        c.require(torch.equal(expected_pixels, shifted_dataset[key]['images']), 'Shift changed more than integer phase')
    c.save(c.STATE/'checks/GPU.json', {'passed': True, 'records': records, 'peak_cuda_bytes': peak,
        'original_b40_replay_max_abs_error': replay_error, 'recovery_replay_exact': True,
        'paired_shift_pixels_exact': True, 'discarded_optimizer_executions': 3,
        'formal_training_reinitializes': True})
    del model, optimizer, batches, images
    gc.collect()
    torch.cuda.empty_cache()
    c.event('preflight_passed', discarded_optimizer_executions=3, peak_cuda_bytes=peak, records=records)


def prepare(config):
    c.STATE.mkdir(parents=True, exist_ok=True)
    if (c.STATE/'contract.json').exists():
        c.verify()
        return
    old, _, _, _ = c.legacy()
    groups = {name: {row['image_id'] for row in role(name)} for name in ('fit6800', 'select600', 'cal600')}
    c.require([len(groups[name]) for name in groups] == [6800, 600, 600], 'Role counts differ')
    c.require(not groups['fit6800'] & (groups['select600'] | groups['cal600'])
              and not groups['select600'] & groups['cal600'], 'Role leakage')
    c.require([row['image_id'] for row in old.role('fit6800')] == [row['image_id'] for row in role('fit6800')], 'Fit order differs')
    cache_paths(config)
    preflight(config)
    c.save(c.STATE/'contract.json', {'config': config, 'sources': c.sources(),
        'GPU_preflight_sha256': c.sha(c.STATE/'checks/GPU.json'), 'training_authorized': True,
        'formal_optimizer_budget': 17500, 'test_images_used': False})


def train_one(variant, config):
    c.activate(variant)
    old, train_step, _, io = c.legacy()
    old.setup()
    model = build_model(variant).cuda()
    c.require(sum(parameter.numel() for parameter in model.parameters()) == 126289, 'Parameter count changed')
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sampler, batches = training_loader(config, variant)
    start, history = 0, []
    if (c.RUN/'last.pt').exists():
        saved = torch.load(c.RUN/'last.pt', map_location='cpu', weights_only=False)
        c.require(saved['contract_sha256'] == c.sha(c.STATE/'contract.json'), 'Recovery contract differs')
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        io.restore_rng(saved['rng'])
        batches.generator.set_state(saved['loader_rng'])
        start, history = saved['block'], saved['history']
        c.require(start*175 == saved['global_step'] and len(history) == start, 'Recovery progress differs')
        del saved
    for block_index in range(start, config['blocks']):
        c.verify()
        c.require(not (c.STATE/'PAUSE').exists(), 'Pause requested at block boundary')
        sampler.epoch = block_index
        began = time.perf_counter()
        loss_sum, correct, gradient_max = 0., 0, 0.
        exposures, diagnostics = [], []
        torch.cuda.reset_peak_memory_stats()
        for batch_index, batch in enumerate(batches):
            c.require(Counter(batch['labels'].tolist()) == {0.: 16, 1.: 16}, 'Class imbalance')
            step = block_index*175+batch_index
            capture = step+1 in (1, 2, 50) or batch_index == 174
            for _, selector in selectors(model):
                selector.capture = capture
            result = train_step(model, optimizer, batch, step, microbatch=8)
            if capture:
                for name, selector in selectors(model):
                    diagnostics.append({'update': step+1, 'module': name, 'scope': 'last_microbatch_8',
                                        **selector.last_diagnostics})
            for _, selector in selectors(model):
                selector.capture = False
            loss_sum += result['hard_BCE']
            correct += int(((result['logits'] >= 0) == (batch['labels'] >= .5)).sum())
            gradient_max = max(gradient_max, result['gradient'])
            exposures.extend({'image_id': identity, 'label': int(batch['labels'][index]), 'global_step': step+1,
                'condition': batch['condition'][index], 'chain': batch['chain'][index],
                'scale': batch['scale'][index], 'kernel': batch['kernel'][index]}
                for index, identity in enumerate(batch['image_ids']))
            if batch_index % 25 == 0:
                c.event('training', block=block_index+1, update=step+1, BCE=result['hard_BCE'], lr=old.rate_for(step))
        block = block_index+1
        c.require(batch_index == 174 and len(exposures) == 5600, 'Block budget mismatch')
        reference = c.ROOT/(f'runs/V28_A4_CSR_s17/exposure/block{block:03d}.csv' if block <= 40
                            else f'runs/V28_TAIL_FS_s17/exposure/block{block:03d}.csv')
        c.require([{key: str(value) for key, value in row.items()} for row in exposures] == c.rows(reference),
                  'Underlying M stream changed')
        training_seconds = time.perf_counter()-began
        checkpoint = c.RUN/f'checkpoints/raw/block{block:03d}.pt'
        io.checkpoint(checkpoint, {'model': io.cpu_state(model), 'block': block, 'global_step': block*175,
                                 'variant': variant, 'contract_sha256': c.sha(c.STATE/'contract.json')})
        c.table(c.RUN/f'exposure/block{block:03d}.csv', exposures)
        c.save(c.RUN/f'diagnostics/selectors_block{block:03d}.json', diagnostics)
        c.event('evaluating', block=block, update=block*175)
        summary = evaluate(model, 'select600', f'raw_block{block:03d}', config)
        phase, w_summary = None, None
        if block in config['diagnostic_blocks']:
            phase = evaluate(model, 'scale128', f'phase_raw_block{block:03d}', config, ['P0_RAW'], True)
            w_summary = evaluate(model, 'scale128', f'W_raw_block{block:03d}', config, config['W_conditions'])
        history.append({'block': block, 'global_step': block*175, 'train_BCE': loss_sum/175,
            'train_accuracy': correct/5600, 'max_gradient': gradient_max, 'summary': summary,
            'phase': phase, 'W': w_summary, 'training_seconds': training_seconds,
            'total_seconds': time.perf_counter()-began, 'peak_cuda_bytes': torch.cuda.max_memory_allocated(),
            'checkpoint_sha256': c.sha(checkpoint)})
        io.checkpoint(c.RUN/'last.pt', {'model': io.cpu_state(model), 'optimizer': optimizer.state_dict(),
            'block': block, 'global_step': block*175, 'history': history, 'rng': io.rng_state(),
            'loader_rng': batches.generator.get_state(), 'contract_sha256': c.sha(c.STATE/'contract.json')})
        c.save(c.RUN/'history.json', history)
        c.event('block_complete', block=block, update=block*175, raw=summary['raw'], G=summary['G'],
                phase=phase, training_seconds=training_seconds, total_seconds=history[-1]['total_seconds'])
    c.save(c.RUN/'result.json', {'completed': True, 'updates': 8750, 'variant': variant, 'test_exported': False})
    del optimizer, model, batches
    gc.collect()
    torch.cuda.empty_cache()


def restored(block, state='raw'):
    path = c.RUN/f'checkpoints/{state}/block{block:03d}.pt'
    saved = torch.load(path, map_location='cpu', weights_only=False)
    c.require(saved['contract_sha256'] == c.sha(c.STATE/'contract.json'), 'Checkpoint identity differs')
    model = build_model(c.VARIANT).cuda().eval()
    model.load_state_dict(saved['model'], strict=True)
    return model, path


def calibrate(model, config):
    old, _, _, io = c.legacy()
    before = {name: parameter.detach().cpu().clone() for name, parameter in model.named_parameters()}
    rng = io.rng_state()
    try:
        model.eval()
        for layer in model.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.reset_running_stats()
                layer.momentum = None
                layer.train()
        sampler, batches = training_loader(config, c.VARIANT)
        sampler.epoch = 0
        updates = 0
        with torch.no_grad():
            for batch in batches:
                real = torch.nonzero(batch['labels'] == 0).flatten().tolist()
                ai = torch.nonzero(batch['labels'] == 1).flatten().tolist()
                order = [index for pair in zip(real, ai) for index in pair]
                for offset in range(0, 32, 8):
                    images = torch.stack([batch['images'][index] for index in order[offset:offset+8]]).cuda()
                    model(old.base.normalized(images))
                    updates += 1
                if updates == config['CMA_microbatches']:
                    break
        c.require(updates == 320, 'CMA count differs')
        c.require(all(torch.equal(before[name], parameter.detach().cpu()) for name, parameter in model.named_parameters()),
                  'CMA changed learned weights')
        c.require({int(layer.num_batches_tracked) for layer in model.modules() if isinstance(layer, nn.BatchNorm2d)} == {320},
                  'CMA BN microbatch accounting differs')
    finally:
        for layer in model.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.momentum = .1
        model.eval()
        io.restore_rng(rng)


def finalize(config):
    _, _, _, io = c.legacy()
    history = c.load(c.RUN/'history.json')
    selection = select(history)
    selection['roles']['EARLY'] = {'block': min(history[9:30], key=lambda row: row['summary']['raw']['BCE'])['block']}
    pool = sorted(set(selection['pool_blocks']) | {selection['roles']['EARLY']['block']})
    frozen = {**selection, 'pool_blocks': pool,
              'raw_sha256': {str(block): c.sha(c.RUN/f'checkpoints/raw/block{block:03d}.pt') for block in pool}}
    c.save(c.RUN/'decisions/finalists.json', frozen)
    reviews = []
    for block in pool:
        raw_summary = history[block-1]['summary']
        model, path = restored(block)
        raw_phase = evaluate(model, 'select600', f'phase_raw_block{block:03d}', config, ['P0_RAW'], True)
        calibrate(model, config)
        target = c.RUN/f'checkpoints/CMA/block{block:03d}.pt'
        io.checkpoint(target, {'model': io.cpu_state(model), 'block': block, 'global_step': block*175,
            'variant': c.VARIANT, 'contract_sha256': c.sha(c.STATE/'contract.json'), 'raw_sha256': c.sha(path)})
        calibrated = evaluate(model, 'select600', f'CMA_block{block:03d}', config)
        cma_phase = evaluate(model, 'select600', f'phase_CMA_block{block:03d}', config, ['P0_RAW'], True)
        choice = bn_choice(raw_summary, calibrated)
        if choice['state'] == 'CMA' and cma_phase['worst_BA'] < raw_phase['worst_BA']-.005-1e-12:
            choice = {'state': 'raw', 'reason': 'phase_risk_tradeoff_preserve_both'}
        reviews.append({'block': block, 'BN_choice': choice, 'raw': raw_summary, 'CMA': calibrated,
                        'raw_phase': raw_phase, 'CMA_phase': cma_phase})
        c.event('candidate_reviewed', block=block, choice=choice)
        del model
    decision = {'selection': frozen, 'reviews': reviews, 'primary_block': selection['primary_block'],
                'threshold': .5, 'test_statistics_used': False, 'cal_can_reorder': False}
    c.save(c.RUN/'decisions/final_before_cal.json', decision)
    for record in reviews:
        block, state = record['block'], record['BN_choice']['state']
        model, _ = restored(block, state)
        evaluate(model, 'cal600', f'{state}_block{block:03d}', config)
        if block in (selection['primary_block'], 40, 50):
            evaluate(model, 'cal600', f'phase_{state}_block{block:03d}', config, ['P0_RAW'], True)
        del model
    c.event('variant_complete', formal_updates=8750, primary_block=selection['primary_block'], test_exported=False)


def report(config):
    records = []
    for variant in config['variants']:
        c.activate(variant)
        history = c.load(c.RUN/'history.json')
        for name, start, end in (('b31_40', 30, 40), ('b41_50', 40, 50)):
            window = history[start:end]
            row = {'variant': variant, 'window': name}
            row.update({group+'_'+key: float(np.mean([item['summary'][group][key] for item in window]))
                        for group in ('raw', 'G') for key in ('BA', 'AUC', 'BCE', 'Real_recall', 'AI_recall')})
            phase = [item['phase'] for item in window if item['phase']]
            row.update(phase_worst_BA_mean=float(np.mean([item['worst_BA'] for item in phase])),
                       phase_mean_AUC=float(np.mean([item['mean_AUC'] for item in phase])))
            records.append(row)
    c.table(c.STATE/'comparison.csv', records)
    c.save(c.STATE/'completion.json', {'completed': True, 'formal_updates': 17500,
        'discarded_preflight_optimizer_executions': 3, 'test_images_used': False, 'test_exported': False,
        'variants': config['variants'], 'windows': records})
    c.event('queue_complete', formal_updates=17500, test_exported=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('preflight', 'train'))
    parser.add_argument('--allow-training', action='store_true')
    args = parser.parse_args()
    config = c.configuration()
    c.require(torch.cuda.is_available(), 'CUDA required')
    c.STATE.mkdir(parents=True, exist_ok=True)
    lock = c.STATE/'queue.lock'
    if lock.exists():
        c.require(not psutil.pid_exists(c.load(lock)['pid']), 'Queue already running')
        lock.unlink()
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(descriptor, 'w', encoding='utf8') as stream:
        import json
        json.dump({'pid': os.getpid()}, stream)
    try:
        prepare(config)
        if args.action == 'train':
            c.require(args.allow_training and config['training_enabled'], 'Explicit training gate missing')
            for variant in config['variants']:
                train_one(variant, config)
                finalize(config)
            report(config)
    except BaseException as error:
        c.event('failed_or_paused', error=repr(error))
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()

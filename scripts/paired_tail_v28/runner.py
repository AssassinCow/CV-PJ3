"""Continue both frozen b40 states to b50; never edit the original studies."""
import argparse
from collections import Counter
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
import time

import numpy as np
import psutil
import torch

from scripts.cross_scale_v28 import common as c
from scripts.cross_scale_v28 import data, runner as shared
from scripts.cross_scale_v28.models import build_model, CSRConv
from scripts.cross_scale_v28.selection import bn_choice
from scripts.architecture_methods_models_v1 import Ferret

ROOT = c.ROOT
BASE_STATE = c.STATE
STATE = ROOT/'research/paired_tail_v28_20261210'
SPECS = {
    'FS': {'source': 'runs/V16_F_S_s17/last.pt', 'parameters': 126289,
           'source_raw': 'runs/V16_F_S_s17/checkpoints/raw/block040.pt', 'workers': 1},
    'A4': {'source': 'runs/V28_A4_CSR_s17/last.pt', 'parameters': 141649,
           'source_raw': 'runs/V28_A4_CSR_s17/checkpoints/raw/block040.pt', 'workers': 4},
}
CONDITIONS = ['P0_RAW', 'P1_J75', 'P2_PRE384', 'P3_MID384', 'U4', 'U6']
W = ['Dscale_255_mid', 'Dscale_256_mid', 'Dscale_257_mid']
CONFIG = {'version': 'V28_paired_tail_20261210', 'start_block': 40, 'end_block': 50,
          'start_update': 7000, 'end_update': 8750, 'updates_per_block': 175,
          'runs': ['FS', 'A4'], 'total_additional_updates': 3500,
          'effective_batch': 32, 'microbatch': 8, 'seed': 17, 'fit': 'fit6800',
          'conditions': CONDITIONS, 'W_conditions': W, 'CMA_microbatches': 320,
          'W_blocks': [40, 42, 44, 45, 46, 48, 50], 'CMA_blocks': [40, 45, 50],
          'primary_block': 50, 'diagnostic_block': 45, 'threshold': .5,
          'raw_panel_blocks': [40, 45, 50],
          'inference': 'single_full512', 'optimizer_reset': False,
          'LR': 'unchanged original rate_for(global_step), no new warmup',
          'BN_selection': 'original V28 bn_choice on select600 at fixed b50 only',
          'cal600_role': 'reused historical confirmation, not untouched external validation',
          'test_selection': False, 'EMA': False, 'SWA': False, 'D4': False,
          'automatic_upload': False, 'automatic_test_export': False}


def activate(name):
    c.STATE = STATE/name
    c.RUN = ROOT/f'runs/V28_TAIL_{name}_s17'
    c.STATE.mkdir(parents=True, exist_ok=True)
    c.RUN.mkdir(parents=True, exist_ok=True)


def verify():
    contract = c.load(STATE/'contract.json')
    for path, digest in contract['sources'].items():
        c.require(c.sha(ROOT/path) == digest, 'Continuation dependency changed: '+path)


def bind_caches():
    # Resolve existing caches under the original ownership before redirecting IO.
    c.STATE, c.RUN = BASE_STATE, ROOT/'runs/V28_A4_CSR_s17'
    paths = {(name, condition): data.panel_path(name, condition)
             for name in ('select600', 'cal600') for condition in CONDITIONS}
    paths.update({('scale128', condition): data.panel_path('scale128', condition) for condition in W})
    data.panel_path = lambda name, condition: paths[(name, condition)]
    return paths


def make_model(name):
    return (Ferret(dim=32) if name == 'FS' else build_model()).cuda()


def snapshot_check(name):
    saved = torch.load(ROOT/SPECS[name]['source'], map_location='cpu', weights_only=False)
    c.require(saved['block'] == 40 and saved['global_step'] == 7000, 'Not a b40 recovery')
    c.require(all(k in saved for k in ('model', 'optimizer', 'rng', 'loader_rng')), 'Incomplete recovery')
    raw = torch.load(ROOT/SPECS[name]['source_raw'], map_location='cpu', weights_only=False)['model']
    c.require(set(raw) == set(saved['model']) and
              all(torch.equal(raw[k], saved['model'][k]) for k in raw), 'Recovery/raw state differs')
    state = saved['optimizer']
    c.require(len(state['param_groups']) == 1 and state['param_groups'][0]['weight_decay'] == 1e-4,
              'Optimizer contract differs')
    steps = sorted({int(v['step']) for v in state['state'].values()})
    c.require(steps == [7000], 'Optimizer step is not 7000')
    model = make_model(name)
    model.load_state_dict(saved['model'], strict=True)
    c.require(sum(p.numel() for p in model.parameters()) == SPECS[name]['parameters'], 'Parameter mismatch')
    c.require(all(m.momentum == .1 for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)), 'BN changed')
    count = sum(isinstance(m, CSRConv) for m in model.modules())
    c.require(count == (4 if name == 'A4' else 0), 'Wrong architecture')
    del model, raw
    torch.cuda.empty_cache()
    return {'source_sha256': c.sha(ROOT/SPECS[name]['source']),
            'raw_checkpoint_sha256': c.sha(ROOT/SPECS[name]['source_raw']),
            'parameters': SPECS[name]['parameters'], 'optimizer_steps': steps,
            'full_recovery_verified': True}


def prepare():
    c.STATE, c.RUN = BASE_STATE, ROOT/'runs/V28_A4_CSR_s17'
    c.verify_sources()
    old, _, _, _ = c.legacy()
    old.setup()
    checks = {name: snapshot_check(name) for name in SPECS}
    paths = set(ROOT/p for p in c.load(BASE_STATE/'contract.json')['sources'])
    paths.add(BASE_STATE/'contract.json')
    paths.update(Path(__file__).parent.glob('*.py'))
    paths.update(ROOT/s[k] for s in SPECS.values() for k in ('source', 'source_raw'))
    payload = {'configuration': CONFIG, 'preflight': checks,
               'sources': {p.relative_to(ROOT).as_posix(): c.sha(p) for p in sorted(paths)},
               'known_scores_before_continuation': {'FS_b40': .773, 'A4_b40': .775},
               'user_authorized': True, 'no_discarded_optimizer_probe_updates': True}
    STATE.mkdir(parents=True, exist_ok=True)
    if (STATE/'contract.json').exists():
        c.require(c.load(STATE/'contract.json') == payload, 'Frozen continuation contract differs')
    else:
        c.save(STATE/'contract.json', payload)
    bind_caches()
    return checks


def config_for(name):
    return {**CONFIG, 'workers': SPECS[name]['workers']}


def tensor_digest(tensor):
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


def cma_evaluation(name, block, model, config):
    _, _, _, io = c.legacy()
    original = io.cpu_state(model)
    saved_rng = io.rng_state()
    try:
        shared.calibrate(model, config)
        path = c.RUN/f'checkpoints/CMA/block{block:03d}.pt'
        io.checkpoint(path, {'model': io.cpu_state(model), 'block': block, 'global_step': block*175,
                            'paired_contract_sha256': c.sha(STATE/'contract.json')})
        summary = shared.evaluate(model, 'select600', f'CMA_block{block:03d}', config)
        shared.evaluate(model, 'scale128', f'CMA_block{block:03d}', config, W)
    finally:
        model.load_state_dict(original, strict=True)
        io.restore_rng(saved_rng)
    c.require(all(torch.equal(original[k], v.detach().cpu()) for k, v in model.state_dict().items()),
              'CMA was not fully restored')
    return summary


def continue_one(name):
    activate(name)
    config = config_for(name)
    old, train_step, _, io = c.legacy()
    old.setup()
    model = make_model(name)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sampler, batches = data.training_loader(config)
    continuation = c.RUN/'last.pt'
    origin = continuation if continuation.exists() else ROOT/SPECS[name]['source']
    saved = torch.load(origin, map_location='cpu', weights_only=False)
    if continuation.exists():
        c.require(saved['paired_contract_sha256'] == c.sha(STATE/'contract.json'), 'Resume contract changed')
    model.load_state_dict(saved['model'], strict=True)
    optimizer.load_state_dict(saved['optimizer'])
    io.restore_rng(saved['rng'])
    batches.generator.set_state(saved['loader_rng'])
    start = saved['block']
    history = saved.get('tail_history', [])
    c.require(saved['global_step'] == start*175 and 40 <= start <= 50, 'Resume update mismatch')
    c.require(len(history) == start-40, 'Incomplete tail recovery history')
    c.event('full_recovery_loaded', variant=name, block=start, update=start*175,
            source=str(origin.relative_to(ROOT)), optimizer_reset=False)
    del saved
    if start == 40:
        raw_path = c.RUN/'checkpoints/raw/block040.pt'
        io.checkpoint(raw_path, {'model': io.cpu_state(model), 'block': 40, 'global_step': 7000,
                                'source_sha256': c.sha(ROOT/SPECS[name]['source'])})
        baseline = shared.evaluate(model, 'select600', 'raw_block040', config)
        shared.evaluate(model, 'scale128', 'raw_block040', config, W)
        cma = cma_evaluation(name, 40, model, config)
        c.save(c.RUN/'baseline.json', {'raw': baseline, 'CMA': cma})
    for bi in range(start, 50):
        verify()
        c.require(not (STATE/'PAUSE').exists(), 'Pause requested at a complete block boundary')
        sampler.epoch = bi
        began = time.perf_counter()
        loss, correct, maximum = 0., 0, 0.
        exposure, branches = [], []
        torch.cuda.reset_peak_memory_stats()
        training_start = time.perf_counter()
        for j, batch in enumerate(batches):
            c.require(Counter(batch['labels'].tolist()) == {0.: 16, 1.: 16}, 'Batch imbalance')
            step = bi*175+j
            capture = j == 174
            modules = [(k, m) for k, m in model.named_modules() if isinstance(m, CSRConv)]
            for _, m in modules:
                m.capture_diagnostics = capture
            result = train_step(model, optimizer, batch, step, microbatch=8)
            if j == 0:
                sample = {'block': bi+1, 'update': step+1,
                          'pixel_sha256': tensor_digest(torch.stack(batch['images'])),
                          'labels': batch['labels'].tolist(), 'IDs': batch['image_ids'],
                          'loss': result['hard_BCE'], 'lr': old.rate_for(step)}
                other = ROOT/f"runs/V28_TAIL_{'FS' if name == 'A4' else 'A4'}_s17/first_batches/block{bi+1:03d}.json"
                if other.exists():
                    prior = c.load(other)
                    c.require(all(prior[k] == sample[k] for k in ('pixel_sha256', 'labels', 'IDs', 'lr')),
                              'Paired first-batch pixels/IDs/LR differ')
                c.save(c.RUN/f'first_batches/block{bi+1:03d}.json', sample)
            if capture:
                for key, m in modules:
                    row = {'block': bi+1, 'update': step+1, 'module': key, **m.last_diagnostics}
                    for part in ('relation_q', 'relation_in', 'relation_mid', 'relation_out'):
                        grad = getattr(m, part).weight.grad
                        row[part+'_grad_norm'] = float(grad.norm()) if grad is not None else None
                    branches.append(row)
            for _, m in modules:
                m.capture_diagnostics = False
            loss += result['hard_BCE']
            correct += int(((result['logits'] >= 0) == (batch['labels'] >= .5)).sum())
            maximum = max(maximum, result['gradient'])
            exposure.extend({'image_id': identity, 'label': int(batch['labels'][i]), 'global_step': step+1,
                             'condition': batch['condition'][i], 'chain': batch['chain'][i],
                             'scale': batch['scale'][i], 'kernel': batch['kernel'][i]}
                            for i, identity in enumerate(batch['image_ids']))
            if j % 25 == 0:
                c.event('training', variant=name, block=bi+1, update=step+1,
                        loss=result['hard_BCE'], lr=old.rate_for(step))
        c.require(j+1 == 175 and len(exposure) == 5600, 'Update quota mismatch')
        train_seconds = time.perf_counter()-training_start
        block = bi+1
        path = c.RUN/f'checkpoints/raw/block{block:03d}.pt'
        io.checkpoint(path, {'model': io.cpu_state(model), 'block': block, 'global_step': block*175,
                            'paired_contract_sha256': c.sha(STATE/'contract.json')})
        c.table(c.RUN/f'exposure/block{block:03d}.csv', exposure)
        if branches:
            c.table(c.RUN/f'diagnostics/branches_block{block:03d}.csv', branches)
        raw = (shared.evaluate(model, 'select600', f'raw_block{block:03d}', config)
               if block in config['raw_panel_blocks'] else None)
        if block in config['W_blocks']:
            shared.evaluate(model, 'scale128', f'raw_block{block:03d}', config, W)
        cma = cma_evaluation(name, block, model, config) if block in config['CMA_blocks'] else None
        record = {'block': block, 'global_step': block*175, 'train_BCE': loss/175,
                  'train_accuracy': correct/5600, 'max_gradient': maximum, 'summary': raw,
                  'CMA': cma, 'training_seconds': train_seconds,
                  'seconds': time.perf_counter()-began, 'checkpoint_sha256': c.sha(path),
                  'peak_cuda_bytes': torch.cuda.max_memory_allocated()}
        history.append(record)
        io.checkpoint(c.RUN/'last.pt', {'model': io.cpu_state(model), 'optimizer': optimizer.state_dict(),
                      'rng': io.rng_state(), 'loader_rng': batches.generator.get_state(),
                      'block': block, 'global_step': block*175, 'tail_history': history,
                      'paired_contract_sha256': c.sha(STATE/'contract.json')})
        c.save(c.RUN/'history.json', history)
        c.event('block_complete', variant=name, block=block, update=block*175, summary=raw,
                seconds=record['seconds'])
    c.require([h['block'] for h in history] == list(range(41, 51)), 'Missing tail blocks')
    raw = history[-1]['summary']
    cma = history[-1]['CMA']
    choice = bn_choice(raw, cma)
    decision = {'block': 50, **choice, 'raw_summary': raw, 'CMA_summary': cma,
                'threshold': .5, 'inference': 'single_full512',
                'checkpoint_sha256': c.sha(c.RUN/f"checkpoints/{choice['state']}/block050.pt"),
                'test_statistics_used': False, 'cal600_used_for_selection': False}
    c.save(c.RUN/'decisions/final_before_test.json', decision)
    for state in ('raw', 'CMA'):
        saved = torch.load(c.RUN/f'checkpoints/{state}/block050.pt', map_location='cpu', weights_only=False)
        model.load_state_dict(saved['model'], strict=True)
        shared.evaluate(model, 'cal600', f'{state}_block050', config)
    c.save(c.RUN/'result.json', {'completed': True, 'variant': name, 'start_update': 7000,
                                'end_update': 8750, 'additional_updates': 1750,
                                'ordinary_only': True, 'test_exported': False, 'decision': decision})
    c.event('trajectory_complete_no_test', variant=name, update=8750, decision=decision)
    del model, optimizer, batches
    gc.collect()
    torch.cuda.empty_cache()


def comparison():
    verify()
    records = []
    for name in SPECS:
        activate(name)
        c.require(c.load(c.RUN/'result.json')['completed'], 'Trajectory incomplete')
        baseline = c.load(c.RUN/'baseline.json')
        history = c.load(c.RUN/'history.json')
        points = {40: baseline, **{h['block']: {'raw': h['summary'], 'CMA': h['CMA']} for h in history}}
        for block, point in points.items():
            for state in ('raw', 'CMA'):
                if point[state] is None:
                    continue
                summary = point[state]
                records.append({'variant': name, 'block': block, 'BN': state,
                                **{f'{group}_{metric}': summary[group][metric]
                                   for group in ('raw', 'G') for metric in ('BA', 'BCE', 'AUC', 'Real_recall', 'AI_recall')}})
    for block in range(41, 51):
        a = ROOT/f'runs/V28_TAIL_FS_s17/exposure/block{block:03d}.csv'
        b = ROOT/f'runs/V28_TAIL_A4_s17/exposure/block{block:03d}.csv'
        c.require(c.rows(a) == c.rows(b), 'Paired exposure mismatch')
        c.require(len(c.rows(a)) == 5600, 'Incomplete actual exposure block')
    for name in SPECS:
        payload = torch.load(ROOT/f'runs/V28_TAIL_{name}_s17/last.pt', map_location='cpu', weights_only=False)
        c.require(payload['global_step'] == 8750 and payload['block'] == 50, 'Tail not complete')
        c.require({int(value['step']) for value in payload['optimizer']['state'].values()} == {8750},
                  'Optimizer did not continue to update8750')
    c.table(STATE/'comparison.csv', records)
    c.save(STATE/'completion.json', {'completed': True, 'runs': 2, 'additional_updates': 3500,
                                    'paired_exposure_records': 56000, 'mismatches': 0,
                                    'sources_preserved': True, 'test_exported': False,
                                    'primary_block': 50, 'selection_frozen': True})
    differences = []
    for block in (40, 45, 50):
        for state in ('raw', 'CMA'):
            pair = {row['variant']: row for row in records if row['block'] == block and row['BN'] == state}
            differences.append({'block': block, 'BN': state,
                **{key: pair['A4'][key]-pair['FS'][key]
                   for key in ('raw_BA', 'raw_BCE', 'raw_AUC', 'G_BA', 'G_BCE', 'G_AUC')}})
    c.table(STATE/'A4_minus_FS.csv', differences)
    lines = ['# V28配对短续训完成', '', '原F_S与A4各从完整b40恢复至b50，各1750更新，总3500更新。',
             'b50为预先固定主要比较点；b45仅诊断；原BN与CMA分开报告。', '',
             '| block | BN | A4−FS 原图BA | A4−FS G_BA | A4−FS G_AUC |',
             '|---|---|---:|---:|---:|']
    for row in differences:
        lines.append(f'|{row["block"]}|{row["BN"]}|{100*row["raw_BA"]:+.3f}pp|'
                     f'{100*row["G_BA"]:+.3f}pp|{100*row["G_AUC"]:+.3f}pp|')
    lines += ['', '原实验与恢复点哈希已复核不变，两模型新增56000条曝光元数据完全相同。',
              '未推理测试集、自动上传或修改PPT；本地指标不等于比赛成绩，且仅seed17。', '']
    (STATE/'完成报告.md').write_text('\n'.join(lines), encoding='utf8')


def monitor_resources(stopped):
    while not stopped.is_set():
        sample = {'time': time.time(), 'pid': os.getpid(), 'RAM_available': psutil.virtual_memory().available}
        try:
            result = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,power.draw',
                                     '--format=csv,noheader,nounits'], capture_output=True, text=True,
                                    timeout=10, creationflags=subprocess.CREATE_NO_WINDOW)
            sample['GPU'] = result.stdout.strip()
        except Exception as error:
            sample['error'] = str(error)
        with (STATE/'resources.jsonl').open('a', encoding='utf8') as stream:
            stream.write(json.dumps(sample)+'\n')
        stopped.wait(30)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'train', 'compare'])
    parser.add_argument('--allow-training', action='store_true')
    args = parser.parse_args()
    c.require(args.action != 'train' or args.allow_training, 'Explicit training gate required')
    checks = prepare()
    print(json.dumps({'preflight_passed': True, 'checks': checks}, ensure_ascii=False), flush=True)
    if args.action == 'train':
        lock = STATE/'queue.lock'
        if lock.exists():
            c.require(not psutil.pid_exists(c.load(lock)['pid']), 'Paired tail process already running')
            lock.unlink()
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(descriptor, 'w', encoding='utf8') as stream:
            json.dump({'pid': os.getpid()}, stream)
        stopped = threading.Event()
        monitor = threading.Thread(target=monitor_resources, args=(stopped,), daemon=True)
        monitor.start()
        try:
            for name in SPECS:
                result_path = ROOT/f'runs/V28_TAIL_{name}_s17/result.json'
                if not result_path.exists() or not c.load(result_path).get('completed'):
                    continue_one(name)
            comparison()
        finally:
            stopped.set()
            monitor.join(timeout=12)
            lock.unlink(missing_ok=True)
    elif args.action == 'compare':
        comparison()


if __name__ == '__main__':
    main()

"""COND-only training, candidate review and one explicitly gated test export."""
from collections import Counter
import gc
import hashlib
import json
import os
import subprocess
import threading
import time
import types

import numpy as np
import psutil
from scipy.special import expit
import torch

from scripts.cross_scale_v28 import runner as historical
from scripts.content_condition_v29 import common as c
from scripts.content_condition_v29.data import Development, TestImages, loader, role, training_loader
from scripts.content_condition_v29.models import build_model, parameter_report
from scripts.content_condition_v29.selection import select, bn_choice

_evaluate = types.FunctionType(historical.evaluate.__code__, {**historical.__dict__, 'c': c},
                               historical.evaluate.__name__, historical.evaluate.__defaults__)


def evaluate(model, name, tag, config, conditions=None):
    if name == 'cal600':
        c.require((c.RUN/'decisions/final_before_test.json').exists(), 'V29 cal before decision freeze')
    return _evaluate(model, name, tag, config, conditions)


def prepare(config):
    c.require(torch.cuda.is_available(), 'CUDA is required')
    c.previous.verify_sources()
    if (c.STATE/'runtime_contract.json').exists():
        c.verify_sources()
        return
    c.require(c.load(c.STATE/'checks/CPU_self_check.json')['model_source_sha256']
              == c.sha(c.ROOT/'scripts/content_condition_v29/models.py'), 'CPU check is stale')
    old, unused_step, unused_process, unused_io = c.legacy()
    c.require([row['image_id'] for row in old.role('fit6800')]
              == [row['image_id'] for row in role('fit6800')], 'Historical fit order differs')
    pools = {name: {row['image_id'] for row in role(name)} for name in ('fit6800', 'select600', 'cal600')}
    c.require([len(pools[name]) for name in pools] == [6800, 600, 600], 'Role counts invalid')
    c.require(not pools['fit6800'] & (pools['select600'] | pools['cal600'])
              and not pools['select600'] & pools['cal600'], 'Role leakage')
    for name in ('select600', 'cal600'):
        for condition in config['conditions']:
            Development(name, condition)
    for condition in config['W_conditions']:
        Development('scale128', condition)
    from scripts.content_condition_v29.preflight import checks
    checks(config)
    c.save(c.STATE/'runtime_contract.json', {'config': config, 'sources': c.sources(),
        'GPU_check_sha256': c.sha(c.STATE/'checks/GPU_preflight.json'),
        'scope': 'COND_only_8750_updates_and_one_explicit_CSV_export',
        'controls_trained': False, 'training_authorized': True})
    c.event('runtime_contract_frozen', formal_budget=8750, controls=False)


def resources(stopped):
    while not stopped.is_set():
        sample = {'time': time.time(), 'pid': os.getpid(), 'RAM_available': psutil.virtual_memory().available,
                  'CPU_percent': psutil.cpu_percent()}
        try:
            result = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,power.draw',
                                     '--format=csv,noheader,nounits'], capture_output=True, text=True,
                                    timeout=10, creationflags=subprocess.CREATE_NO_WINDOW)
            sample['GPU'] = result.stdout.strip()
        except Exception as error:
            sample['sampling_error'] = str(error)
        with (c.STATE/'resource_samples.jsonl').open('a', encoding='utf8') as stream:
            stream.write(json.dumps(sample)+'\n')
        stopped.wait(30)


def train(allow_training=False):
    config = c.configuration()
    c.require(allow_training and config['training_enabled'], 'Explicit training gate required')
    prepare(config)
    lock = c.STATE/'queue.lock'
    if lock.exists():
        c.require(not psutil.pid_exists(c.load(lock)['pid']), 'V29 process is already running')
        lock.unlink()
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(descriptor, 'w', encoding='utf8') as stream:
        json.dump({'pid': os.getpid()}, stream)
    stopped = threading.Event()
    monitor = threading.Thread(target=resources, args=(stopped,), daemon=True)
    monitor.start()
    try:
        train_body(config)
        finalize()
    except BaseException as error:
        c.event('failed_or_paused', error=repr(error))
        raise
    finally:
        stopped.set()
        monitor.join(timeout=12)
        lock.unlink(missing_ok=True)


def train_body(config):
    old, train_step, unused_process, io = c.legacy()
    old.setup()
    model = build_model().cuda()
    c.require(parameter_report(model)['parameters'] == config['parameters'], 'Parameter count differs')
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sampler, batches = training_loader(config)
    history, start = [], 0
    if (c.RUN/'last.pt').exists():
        saved = torch.load(c.RUN/'last.pt', map_location='cpu', weights_only=False)
        c.require(saved['runtime_contract_sha256'] == c.sha(c.STATE/'runtime_contract.json'), 'Resume contract changed')
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        io.restore_rng(saved['rng'])
        batches.generator.set_state(saved['loader_rng'])
        history, start = saved['history'], saved['block']
        c.require(len(history) == start and saved['global_step'] == start*175, 'Recovery progress differs')
        del saved
    for block_index in range(start, 50):
        c.verify_sources()
        c.require(not (c.STATE/'PAUSE').exists(), 'Pause requested at complete block boundary')
        sampler.epoch = block_index
        loss_sum, correct, gradient_max = 0., 0, 0.
        exposures, branch_records = [], []
        began = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        for batch_index, batch in enumerate(batches):
            c.require(Counter(batch['labels'].tolist()) == {0.: 16, 1.: 16}, 'Batch imbalance')
            step = block_index*175+batch_index
            capture = step+1 in config['branch_diagnostic_updates'] or batch_index == 174
            for module in model.conditioners:
                module.capture_diagnostics = capture
            result = train_step(model, optimizer, batch, step, microbatch=8)
            if capture:
                for index, module in enumerate(model.conditioners):
                    row = {'update': step+1, 'block': block_index+1, 'module': f'conditioners.{index}',
                           'gradient_stage': 'after_clip', 'forward_microbatch': 'last_of_four',
                           **module.last_diagnostics}
                    for part in ('mean_projection', 'scale_projection', 'hidden_projection', 'output_projection'):
                        gradient = getattr(module, part).weight.grad
                        row[part+'_grad_norm'] = float(gradient.norm()) if gradient is not None else None
                    branch_records.append(row)
                c.save(c.RUN/'diagnostics/latest_branches.json', {'update': step+1, 'records': branch_records[-4:]})
            for module in model.conditioners:
                module.capture_diagnostics = False
            loss_sum += result['hard_BCE']
            correct += int(((result['logits'] >= 0) == (batch['labels'] >= .5)).sum())
            gradient_max = max(gradient_max, result['gradient'])
            exposures.extend({'image_id': identity, 'label': int(batch['labels'][index]), 'global_step': step+1,
                              'condition': batch['condition'][index], 'chain': batch['chain'][index],
                              'scale': batch['scale'][index], 'kernel': batch['kernel'][index]}
                             for index, identity in enumerate(batch['image_ids']))
            if batch_index % 25 == 0:
                c.event('training', block=block_index+1, update=step+1,
                        loss=result['hard_BCE'], lr=old.rate_for(step))
        block = block_index+1
        c.require(batch_index == 174 and len(exposures) == 5600, 'Block quota mismatch')
        reference = (c.ROOT/f'runs/V28_A4_CSR_s17/exposure/block{block:03d}.csv' if block <= 40
                     else c.ROOT/f'runs/V28_TAIL_FS_s17/exposure/block{block:03d}.csv')
        converted = [{key: str(value) for key, value in row.items()} for row in exposures]
        c.require(converted == c.rows(reference), 'Original M exposure stream changed')
        training_seconds = time.perf_counter()-began
        checkpoint = c.RUN/f'checkpoints/raw/block{block:03d}.pt'
        io.checkpoint(checkpoint, {'model': io.cpu_state(model), 'block': block, 'global_step': block*175,
                      'runtime_contract_sha256': c.sha(c.STATE/'runtime_contract.json')})
        c.table(c.RUN/f'exposure/block{block:03d}.csv', exposures)
        c.table(c.RUN/f'diagnostics/branches_block{block:03d}.csv', branch_records)
        evaluation_started = time.perf_counter()
        summary = evaluate(model, 'select600', f'raw_block{block:03d}', config)
        w_summary = (evaluate(model, 'scale128', f'raw_block{block:03d}', config, config['W_conditions'])
                     if block in config['W_blocks'] else None)
        history.append({'block': block, 'global_step': block*175, 'train_BCE': loss_sum/175,
                        'train_accuracy': correct/5600, 'max_gradient': gradient_max, 'summary': summary,
                        'W_summary': w_summary, 'checkpoint_sha256': c.sha(checkpoint),
                        'training_seconds': training_seconds,
                        'evaluation_seconds': time.perf_counter()-evaluation_started,
                        'peak_cuda_bytes': torch.cuda.max_memory_allocated()})
        io.checkpoint(c.RUN/'last.pt', {'model': io.cpu_state(model), 'optimizer': optimizer.state_dict(),
            'block': block, 'global_step': block*175, 'history': history,
            'rng': io.rng_state(), 'loader_rng': batches.generator.get_state(),
            'runtime_contract_sha256': c.sha(c.STATE/'runtime_contract.json')})
        c.save(c.RUN/'history.json', history)
        c.event('block_complete', block=block, update=block*175, summary=summary,
                training_seconds=training_seconds, evaluation_seconds=history[-1]['evaluation_seconds'])
    c.save(c.RUN/'result.json', {'completed': True, 'updates': 8750, 'blocks': 50,
                               'controls_trained': False, 'test_exported': False})
    del optimizer, model, batches
    gc.collect()
    torch.cuda.empty_cache()


def restored(block, state='raw'):
    path = c.RUN/f'checkpoints/{state}/block{block:03d}.pt'
    saved = torch.load(path, map_location='cpu', weights_only=False)
    c.require(saved['runtime_contract_sha256'] == c.sha(c.STATE/'runtime_contract.json'), 'Checkpoint contract differs')
    model = build_model().cuda().eval()
    model.load_state_dict(saved['model'], strict=True)
    return model, path


def finalize():
    config = c.configuration()
    c.verify_sources()
    c.require(c.load(c.RUN/'result.json')['completed'], 'Training incomplete')
    history = c.load(c.RUN/'history.json')
    selection = select(history)
    pool = sorted(set(selection['pool_blocks']) | set(config['CMA_common_blocks']))
    freeze = {**selection, 'CMA_pool': pool,
              'raw_sha256': {str(block): c.sha(c.RUN/f'checkpoints/raw/block{block:03d}.pt') for block in pool}}
    path = c.RUN/'decisions/finalists_before_cal.json'
    if path.exists():
        c.require(c.load(path) == freeze, 'Candidate pool changed')
    else:
        c.save(path, freeze)
    unused_old, unused_step, unused_process, io = c.legacy()
    cma = {}
    for block in pool:
        summary_path = c.RUN/f'predictions/select600/CMA_block{block:03d}.json'
        checkpoint_path = c.RUN/f'checkpoints/CMA/block{block:03d}.pt'
        if summary_path.exists() and checkpoint_path.exists():
            cma[block] = c.load(summary_path)
            continue
        model, source = restored(block)
        historical.calibrate(model, config)
        tracked = [int(module.num_batches_tracked) for module in model.modules() if isinstance(module, torch.nn.BatchNorm2d)]
        c.require(len(tracked) == 18 and set(tracked) == {320}, 'CMA BN stream differs')
        io.checkpoint(checkpoint_path, {'model': io.cpu_state(model), 'block': block, 'global_step': block*175,
                      'raw_checkpoint_sha256': c.sha(source),
                      'runtime_contract_sha256': c.sha(c.STATE/'runtime_contract.json')})
        cma[block] = evaluate(model, 'select600', f'CMA_block{block:03d}', config)
        evaluate(model, 'scale128', f'CMA_block{block:03d}', config, config['W_conditions'])
        del model
    selected = selection['primary_block']
    decision = {'primary_block': selected, 'candidates': [], 'threshold': .5, 'inference': 'single_full512',
                'control_status': 'FUSE_SHIFT_seed29_deferred', 'cal_can_reorder': False,
                'test_statistics_used': False}
    if selected is not None:
        choice = bn_choice(history[selected-1]['summary'], cma[selected])
        decision['BN_choice'] = choice
        decision['candidates'].append({'block': selected, 'state': choice['state'], 'role': 'primary'})
        alternative = 'CMA' if choice['state'] == 'raw' else 'raw'
        decision['candidates'].append({'block': selected, 'state': alternative, 'role': 'BN_tradeoff'})
    role_order = ('G_AUC', 'RAW_BCE', 'G_BA', 'REFERENCE7000', 'END')
    for role_name in role_order:
        block = selection['roles'][role_name]['block']
        state = bn_choice(history[block-1]['summary'], cma[block])['state']
        candidate = {'block': block, 'state': state, 'role': role_name}
        if not any(row['block'] == block and row['state'] == state for row in decision['candidates']):
            decision['candidates'].append(candidate)
        if len(decision['candidates']) >= 4:
            break
    for candidate in decision['candidates']:
        candidate['checkpoint_sha256'] = c.sha(c.RUN/f"checkpoints/{candidate['state']}/block{candidate['block']:03d}.pt")
    final_path = c.RUN/'decisions/final_before_test.json'
    if final_path.exists():
        c.require(c.load(final_path) == decision, 'BN decision freeze changed')
    else:
        c.save(final_path, decision)
    for candidate in decision['candidates']:
        output = c.RUN/f"predictions/cal600/{candidate['state']}_block{candidate['block']:03d}.json"
        if not output.exists():
            model, unused_path = restored(candidate['block'], candidate['state'])
            evaluate(model, 'cal600', f"{candidate['state']}_block{candidate['block']:03d}", config)
            del model
    c.save(c.RUN/'CMA_summary.json', {str(key): value for key, value in cma.items()})
    report(history, decision)
    c.event('finalized_pending_one_export_review', decision=decision)


def report(history, decision):
    records = [{'block': row['block'], 'update': row['global_step'], 'train_BCE': row['train_BCE'],
                **{group+'_'+metric: row['summary'][group][metric]
                   for group in ('raw', 'G') for metric in ('BA', 'BCE', 'AUC', 'Real_recall', 'AI_recall')},
                'training_seconds': row['training_seconds'], 'evaluation_seconds': row['evaluation_seconds'],
                'peak_cuda_bytes': row['peak_cuda_bytes']} for row in history]
    c.table(c.STATE/'results/block_metrics.csv', records)
    windows = {label: {key: float(np.mean([row[key] for row in records[start:end]]))
                for key in ('raw_BA', 'raw_BCE', 'raw_AUC', 'G_BA', 'G_BCE', 'G_AUC')}
               for label, start, end in (('b31_40', 30, 40), ('b41_50', 40, 50))}
    c.save(c.STATE/'completion.json', {'completed': True, 'variant': 'COND', 'formal_updates': 8750,
           'runs_trained': 1, 'controls_trained': False, 'windows': windows,
           'decision': decision, 'test_exported': False})
    lines = ['# V29 COND主力先行完成', '', '只训练COND seed17，8750更新；FUSE/SHIFT/seed29均未训练。',
             '208745参数，原F_S/M协议，普通权重；候选和BN决策先于cal600冻结。', '',
             '|窗口|原图BA|G_BA|G_AUC|', '|---|---:|---:|---:|']
    for label, values in windows.items():
        lines.append(f'|{label}|{values["raw_BA"]:.3%}|{values["G_BA"]:.3%}|{values["G_AUC"]:.3%}|')
    lines += ['', '当前为pilot结果，不能据此声称条件机制相对同参数FUSE有效。',
              '尚无本模型比赛反馈；没有自动生成或上传测试提交，需先完成唯一候选复核。', '']
    (c.STATE/'完成报告.md').write_text('\n'.join(lines), encoding='utf8')


def freeze_one(review_path):
    c.verify_sources()
    review = c.load(review_path)
    c.require(c.load(c.STATE/'completion.json')['completed'], 'Pilot incomplete')
    block, state = int(review['block']), review['state']
    c.require(state in ('raw', 'CMA') and isinstance(review.get('reason'), str) and review['reason'], 'Review missing')
    path = c.RUN/f'checkpoints/{state}/block{block:03d}.pt'
    c.require(path.exists(), 'Selected state not available')
    decision = {'block': block, 'state': state, 'checkpoint_sha256': c.sha(path), 'threshold': .5,
                'inference': 'single_full512', 'review_sha256': c.sha(review_path), 'reason': review['reason'],
                'test_statistics_used': False, 'maximum_official_CSVs': 1,
                'time': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    destination = c.RUN/'decisions/one_submission_before_test.json'
    if destination.exists():
        previous = c.load(destination)
        c.require(all(previous[key] == decision[key] for key in ('block', 'state', 'checkpoint_sha256', 'review_sha256')),
                  'One-submission freeze cannot be changed')
    else:
        c.save(destination, decision)
    c.event('one_candidate_frozen_before_test', block=block, state=state)


def export_one(allow_test=False):
    config = c.configuration()
    c.require(allow_test and config['one_test_export_authorized'], 'Explicit single export gate required')
    c.verify_sources()
    freeze = c.load(c.RUN/'decisions/one_submission_before_test.json')
    folder = c.STATE/'delivery'
    destination = folder/f"submission_V29_COND_s17_b{freeze['block']:02d}_{freeze['state']}_single_selected.csv"
    receipt = folder/'audit_receipt.json'
    if receipt.exists():
        c.require(destination.exists() and c.load(receipt)['submission_sha256'] == c.sha(destination),
                  'Existing single export changed')
        print(str(destination), flush=True)
        return
    c.require(not list(folder.glob('*.csv')), 'A submission CSV already exists')
    model, path = restored(freeze['block'], freeze['state'])
    c.require(c.sha(path) == freeze['checkpoint_sha256'], 'Frozen weights changed')
    old, unused_step, unused_process, io = c.legacy()
    before = io.cpu_state(model)
    predictions, first_repeat_difference = [], None
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader(TestImages())):
            images = old.base.normalized(torch.stack(batch['images']).cuda(non_blocking=True))
            values = model(images).flatten().float()
            if batch_index == 0:
                first_repeat_difference = float((values-model(images).flatten().float()).abs().max())
                c.require(first_repeat_difference == 0, 'FP32 repeated inference differs')
            logits = values.cpu().tolist()
            c.require(np.isfinite(logits).all(), 'Nonfinite test output')
            predictions.extend({'image_id': identity, 'logit': value, 'probability': float(expit(value)),
                                'prediction': int(value >= 0)} for identity, value in zip(batch['image_ids'], logits))
    c.require(all(torch.equal(value, model.state_dict()[key].detach().cpu()) for key, value in before.items()),
              'Test inference changed parameters or BN')
    sample = c.rows(c.ROOT/'data/versions/ai_detection_20261125/sample_submission.csv')
    c.require(list(sample[0]) == ['image_id', 'label'] and len(predictions) == len(sample) == 1000,
              'Official format/count mismatch')
    c.require([row['image_id'] for row in predictions] == [row['image_id'] for row in sample]
              and len({row['image_id'] for row in predictions}) == 1000, 'Official ID order mismatch')
    output = [{'image_id': row['image_id'], 'label': row['prediction']} for row in predictions]
    c.table(c.RUN/'predictions/test1000/one_selected.csv', predictions)
    c.table(destination, output)
    c.require(c.rows(destination) == [{key: str(value) for key, value in row.items()} for row in output],
              'CSV roundtrip differs')
    c.save(receipt, {**freeze, 'submission_path': destination.relative_to(c.ROOT).as_posix(),
        'submission_sha256': c.sha(destination), 'predictions_sha256': c.sha(c.RUN/'predictions/test1000/one_selected.csv'),
        'rows': 1000, 'official_ID_order_exact': True, 'binary_labels': True, 'model_and_BN_unchanged': True,
        'first_batch_repeat_max_abs_difference': first_repeat_difference, 'test_AI_count_after_freeze': sum(row['label'] for row in output),
        'ordinary_weights_only': True, 'uploaded': False, 'official_CSV_files': 1})
    c.event('one_official_CSV_exported_not_uploaded', path=str(destination), sha256=c.sha(destination))
    print(str(destination), flush=True)

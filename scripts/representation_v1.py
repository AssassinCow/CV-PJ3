import argparse
from collections import Counter
import copy
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time
import traceback

os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import numpy as np
from PIL import Image, __version__ as pillow_version
import psutil
from scipy.special import expit
import torch
from torch.utils.data import DataLoader
import torchvision
import timm

import representation_v1_core as core


ROOT, STATE = core.ROOT, core.STATE
STATUS = STATE / 'status.json'


def status(phase, **values):
    value = {'at': core.now(), 'pid': os.getpid(), 'phase': phase, **values}
    core.save_json(STATUS, value)
    return value


def event(name, **values):
    value = {'at': core.now(), 'event': name, **values}
    core.append_json(STATE / 'events.jsonl', value)
    print(json.dumps(value, ensure_ascii=True, allow_nan=False), flush=True)


def monitor(stop):
    while not stop.wait(1200):
        try:
            current = core.load_json(STATUS)
            output = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader'], capture_output=True, text=True, timeout=10)
            record = {'at': core.now(), 'process_alive': psutil.pid_exists(current['pid']), 'status': current,
                      'gpu': output.stdout.strip(), 'rss_bytes': psutil.Process().memory_info().rss}
            path = STATE / 'monitor.jsonl'
            previous = getattr(monitor, 'previous', None)
            record['unchanged_progress_warning'] = previous is not None and previous == (current.get('experiment'), current.get('phase'), current.get('step'))
            monitor.previous = (current.get('experiment'), current.get('phase'), current.get('step'))
            core.append_json(path, record)
            event('monitor_20_minutes', **record)
        except Exception as error:
            core.append_json(STATE / 'monitor.jsonl', {'at': core.now(), 'monitor_error': str(error)})


def prepare():
    STATE.mkdir(parents=True, exist_ok=True)
    expected = core.protocol()
    for name, value in (('protocol.json', expected), ('dependencies.json', core.source_hashes())):
        path = STATE / name
        if path.exists():
            previous = core.load_json(path)
            if previous != value:
                passed = (STATE / 'preflight.json').exists() and core.load_json(STATE / 'preflight.json').get('passed')
                formal = any((run_directory(experiment) / 'config.json').exists() for experiment in core.ORDER)
                core.require(not formal, f'Existing frozen record differs after formal start: {name}')
                core.save_json(STATE / 'preflight_attempts' / core.digest(previous) / name, previous)
                if passed:
                    destination = STATE / 'preflight_attempts' / core.digest(previous) / 'preflight.json'
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(STATE / 'preflight.json', destination)
                core.append_json(STATE / 'attempts.jsonl', {'at': core.now(), 'phase': 'preflight_source_repair', 'record': name,
                                                         'previous_hash': core.digest(previous), 'new_hash': core.digest(value)})
                core.save_json(path, value)
        else:
            core.save_json(path, value)
    fitting, development = core.split_rows('train'), core.split_rows('dev')
    core.require(len(fitting) == 5600 and len(development) == 1200, 'Original split sizes changed')
    core.require(Counter(row['label'] for row in fitting) == {'0': 2800, '1': 2800}, 'Fit label mismatch')
    core.require(Counter(row['label'] for row in development) == {'0': 600, '1': 600}, 'Dev label mismatch')
    for key in ('image_id', 'group_id'):
        core.require(not ({row[key] for row in fitting} & {row[key] for row in development}), f'Train/dev overlap in {key}')
    core.require(len({row['image_id'] for row in fitting + development}) == 6800, 'Duplicate image IDs')
    environment = {'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(),
                   'torch': torch.__version__, 'torchvision': torchvision.__version__, 'timm': timm.__version__,
                   'numpy': np.__version__, 'pillow': pillow_version, 'cuda': torch.version.cuda,
                   'numpy_mkl_threading_layer': os.environ['MKL_THREADING_LAYER'],
                   'device': torch.cuda.get_device_name(), 'gpu_bytes': torch.cuda.get_device_properties(0).total_memory,
                   'protocol_hash': core.digest(expected), 'split_hash': core.file_hash(core.MANIFEST)}
    core.require(timm.__version__ == '1.0.31', 'Unexpected timm version')
    core.save_json(STATE / 'environment.json', environment)
    return fitting, development


def evaluation_loader(rows, condition='identity', purpose='dev'):
    folder = core.ensure_cache(rows, condition, purpose)
    return DataLoader(core.EvaluationDataset(folder), batch_size=16, shuffle=False, num_workers=0,
                      collate_fn=core.collate_evaluation, pin_memory=True, generator=torch.Generator().manual_seed(17002))


def evaluate(model, loader):
    model.eval()
    predictions = []
    with torch.inference_mode():
        for batch in loader:
            scores = []
            for kind in ('global', 'local'):
                images = batch[kind]
                logits = torch.cat([model(core.normalize(images[start:start + 64])).float().flatten() for start in range(0, len(images), 64)])
                sums = torch.zeros(len(batch['records']), device='cuda', dtype=torch.float32)
                sums.index_add_(0, batch[f'{kind}_owners'].cuda(), logits)
                scores.append(sums / batch[f'{kind}_counts'].cuda())
            logits = .5 * (scores[0] + scores[1])
            for record, logit in zip(batch['records'], logits.cpu().tolist()):
                predictions.append({key: record[key] for key in ('image_id', 'group_id', 'label', 'width', 'height', 'condition')} |
                                   {'logit': logit, 'probability': float(expit(logit)), 'prediction': int(logit >= 0),
                                    'global_views': record['global_count'], 'local_views': record['local_count']})
    core.require(len(predictions) == len(loader.dataset), 'Image aggregation count mismatch')
    core.require(len({row['image_id'] for row in predictions}) == len(predictions), 'Repeated image ID in evaluation')
    return predictions


def run_directory(experiment):
    core.require(experiment in core.ORDER, 'Unknown run')
    return ROOT / 'runs' / f'RP1_{experiment}_s17'


def checkpoint_save(path, model, optimizer, step, best, exposure_digest, configuration):
    temporary = path.with_suffix('.writing')
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'step': step, 'best': best,
                'rng': core.rng_state(), 'exposure_digest': exposure_digest, 'configuration': configuration,
                'protocol_hash': core.digest(core.protocol()), 'source_hashes': core.source_hashes()}, temporary)
    os.replace(temporary, path)


def checkpoint_read(path, model, optimizer=None):
    value = torch.load(path, map_location='cpu', weights_only=False)
    core.require(value['protocol_hash'] == core.digest(core.protocol()), 'Checkpoint protocol mismatch')
    core.require(value['source_hashes'] == core.source_hashes(), 'Checkpoint sources changed')
    model.load_state_dict(value['model'], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(value['optimizer'])
        core.restore_rng(value['rng'])
    return value


def preflight():
    fitting, development = prepare()
    status('preflight')
    from representation_v1_checks import run_checks
    result = run_checks(fitting, development)
    core.save_json(STATE / 'preflight.json', {'at': core.now(), 'passed': True, 'source_hashes': core.source_hashes(), **result})
    status('preflight_passed', details=result)
    event('preflight_passed', details=result)


def trace_summary(traces):
    return {'jpeg': dict(Counter(str(item['quality']) for item in traces)),
            'new_jpeg_encodings': sum(item['new_jpeg_encodings'] for item in traces),
            'global_upsamples': sum(view['upsampled'] for item in traces for view in item['views'] if view['kind'] == 'global'),
            'local_upsamples': sum(view['upsampled'] for item in traces for view in item['views'] if view['kind'] == 'local'),
            'minimum_source_side': min(view['source_side'] for item in traces for view in item['views']),
            'maximum_source_side': max(view['source_side'] for item in traces for view in item['views'])}


def train(experiment, resume=False):
    core.validate_sources()
    preflight_result = core.load_json(STATE / 'preflight.json')
    core.require(preflight_result['passed'] and preflight_result['source_hashes'] == core.source_hashes(), 'Preflight must pass for frozen source')
    folder = run_directory(experiment)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'completed.json').exists():
        event('already_completed', experiment=experiment)
        return
    core.require(resume or not (folder / 'config.json').exists(), 'Existing attempt requires explicit --resume')
    core.setup()
    model = core.build_model(experiment).cuda()
    initialization_hash = core.model_hash(model)
    configuration = {'experiment': experiment, 'seed': 17, 'initialization_hash': initialization_hash,
                     'parameter_count': sum(parameter.numel() for parameter in model.parameters()),
                     'protocol_hash': core.digest(core.protocol()), 'manifest_hash': core.file_hash(core.MANIFEST)}
    if (folder / 'config.json').exists():
        core.require(core.load_json(folder / 'config.json') == configuration, 'Run configuration changed')
    else:
        core.save_json(folder / 'config.json', configuration)
    if experiment != 'M0':
        identity_path = STATE / 'vit_initialization.json'
        if identity_path.exists():
            core.require(core.load_json(identity_path)['hash'] == initialization_hash, 'Common ViT initialization differs')
        else:
            core.save_json(identity_path, {'hash': initialization_hash})
    optimizer = core.optimizer_for(model)
    start_step, best, exposure_digest = 0, None, hashlib.sha256(b'RP1').hexdigest()
    if resume and (folder / 'last.pt').exists():
        saved = checkpoint_read(folder / 'last.pt', model, optimizer)
        start_step, best, exposure_digest = saved['step'], saved['best'], saved['exposure_digest']
    fitting, development = core.split_rows('train'), core.split_rows('dev')
    sampler = core.ExposureSampler(fitting, start_step)
    train_loader = DataLoader(core.TrainingDataset(fitting), batch_sampler=sampler, num_workers=2,
                              persistent_workers=True, pin_memory=True, collate_fn=core.collate_training,
                              generator=torch.Generator().manual_seed(17001), prefetch_factor=2)
    status('building_dev_cache', experiment=experiment, step=start_step)
    validation_loader = evaluation_loader(development)
    event('training_started', experiment=experiment, step=start_step, configuration=configuration)
    started = time.monotonic()
    block_values, step_seconds = [], []
    step = start_step
    global_images = local_images = None
    checkpoint_time = core.now()
    for step_index, batch in enumerate(train_loader, start_step):
        current_start = time.monotonic()
        core.require(len(batch['ids']) == 128 and len(set(batch['ids'])) == 128, 'Batch must contain 128 distinct originals')
        core.require(batch['labels'].tolist() == [0.] * 64 + [1.] * 64, 'Balanced batch order changed')
        model.train()
        optimizer.zero_grad(set_to_none=True)
        rate = core.learning_rate(step_index)
        for group in optimizer.param_groups:
            group['lr'] = rate
        global_images, local_images = core.normalize(batch['global']), core.normalize(batch['local'])
        values = core.cached_backward(model, global_images, local_images, batch['labels'].cuda(), experiment, core.contrast_weight(step_index))
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        step = step_index + 1
        batch_digest = core.digest(batch['traces'])
        exposure_digest = hashlib.sha256((exposure_digest + batch_digest).encode()).hexdigest()
        block_values.append(values)
        elapsed = time.monotonic() - current_start
        step_seconds.append(elapsed)
        core.append_json(folder / 'exposures.jsonl', {'step': step, 'batch_digest': batch_digest, 'chain': exposure_digest, **trace_summary(batch['traces'])})
        if step == 1 or step % core.STEPS_PER_BLOCK == 1:
            core.append_json(folder / 'input_trace.jsonl', {'step': step, 'traces': batch['traces']})
        if step == 1 or step % core.STEPS_PER_BLOCK == 0:
            aggregate = {key: float(np.mean([entry[key] for entry in block_values])) for key in block_values[0]}
            record = {'at': core.now(), 'step': step, 'block': step / core.STEPS_PER_BLOCK, 'lr': rate,
                      'contrast_weight': core.contrast_weight(step_index), 'gradient_norm_before_clip': float(norm),
                      'mean_seconds_per_update': float(np.mean(step_seconds[-44:])), 'elapsed_seconds_this_invocation': time.monotonic() - started,
                      'exposure_digest': exposure_digest, **aggregate}
            core.append_json(folder / 'training.jsonl', record)
            block_values = []
            status('training', experiment=experiment, **record, checkpoint_at=checkpoint_time)
            if step == 1:
                event('first_update_passed', experiment=experiment, **record)
        if step % core.EVAL_INTERVAL == 0:
            status('evaluating_dev', experiment=experiment, step=step)
            before_hash = core.model_hash(model)
            predictions = evaluate(model, validation_loader)
            measured = core.metrics(predictions)
            core.require(core.model_hash(model) == before_hash, 'Evaluation mutated model')
            candidate_key = (measured['balanced_accuracy'], -measured['bce'], -step)
            best_key = tuple(best['key']) if best else (-1., -float('inf'), -float('inf'))
            selected = candidate_key > best_key
            core.write_csv(folder / 'evaluations' / f'step_{step:06d}.csv', predictions, core.FIELDS)
            evaluation = {'at': core.now(), 'step': step, 'selected': selected, 'metrics': measured}
            core.append_json(folder / 'evaluation.jsonl', evaluation)
            if selected:
                best = {'step': step, 'key': list(candidate_key), 'metrics': measured}
                checkpoint_save(folder / 'best.pt', model, optimizer, step, best, exposure_digest, configuration)
                core.save_json(folder / 'selection.json', best)
            event('dev_evaluation', experiment=experiment, **evaluation)
        if step == 1 or step % core.STEPS_PER_BLOCK == 0:
            checkpoint_save(folder / 'last.pt', model, optimizer, step, best, exposure_digest, configuration)
            checkpoint_time = core.now()
            status('training', experiment=experiment, step=step, best=best, checkpoint_at=checkpoint_time,
                   mean_seconds_per_update=float(np.mean(step_seconds[-44:])),
                   estimated_remaining_training_seconds=(core.TOTAL_STEPS - step) * float(np.mean(step_seconds[-44:])))
    core.require(step == core.TOTAL_STEPS and best is not None, 'Incomplete formal training')
    del train_loader, validation_loader, optimizer, model, global_images, local_images
    torch.cuda.empty_cache()
    core.save_json(folder / 'trained.json', {'at': core.now(), 'step': step, 'best': best, 'elapsed_seconds_this_invocation': time.monotonic() - started,
                                             'exposure_digest': exposure_digest, 'configuration': configuration})
    finalize(experiment)


def replay(experiment, which='best'):
    core.validate_sources()
    folder = run_directory(experiment)
    core.setup()
    model = core.build_model(experiment).cuda()
    checkpoint = checkpoint_read(folder / f'{which}.pt', model)
    status('independent_replay', experiment=experiment, step=checkpoint['step'], checkpoint=which)
    predictions = evaluate(model, evaluation_loader(core.split_rows('dev')))
    saved = core.read_csv(folder / 'evaluations' / f'step_{checkpoint["step"]:06d}.csv')
    core.require([row['image_id'] for row in saved] == [row['image_id'] for row in predictions], 'Replay ID order mismatch')
    maximum_error = max(abs(float(first['logit']) - second['logit']) for first, second in zip(saved, predictions))
    core.require(maximum_error <= 1e-6, f'FP32 replay differs: {maximum_error}')
    measured = core.metrics(predictions)
    core.write_csv(folder / 'replay' / f'{which}_dev.csv', predictions, core.FIELDS)
    core.save_json(folder / 'replay' / f'{which}.json', {'checkpoint_hash': core.file_hash(folder / f'{which}.pt'),
                                                       'step': checkpoint['step'], 'maximum_logit_error': maximum_error,
                                                       'metrics': measured, 'groups': core.grouped_metrics(predictions)})
    del model
    torch.cuda.empty_cache()
    return measured


def test_rows():
    template = core.read_csv(ROOT / 'data/sample_submission.csv')
    core.require(len(template) == 1000 and len({row['image_id'] for row in template}) == 1000, 'Official template mismatch')
    rows = []
    for row in template:
        image_id = row['image_id']
        path = (ROOT / 'data/dataset/test' / image_id).resolve()
        core.require(path.parent == (ROOT / 'data/dataset/test').resolve(), 'Test ID path escape')
        with Image.open(path) as source:
            width, height = source.size
        rows.append({'image_id': image_id, 'image_path': f'dataset/test/{image_id}', 'label': '-1', 'split': 'test',
                     'group_id': 'unlabeled', 'width': str(width), 'height': str(height)})
    return rows


def export(experiment):
    core.validate_sources()
    folder = run_directory(experiment)
    checked = core.load_json(folder / 'replay/best.json')
    checkpoint_hash = core.file_hash(folder / 'best.pt')
    core.require(checked['checkpoint_hash'] == checkpoint_hash, 'Selected checkpoint must pass independent replay')
    freeze = {'experiment': experiment, 'checkpoint_hash': checkpoint_hash, 'step': checked['step'], 'configuration': core.load_json(folder / 'config.json'),
              'protocol_hash': core.digest(core.protocol()), 'dev_metrics': checked['metrics'], 'threshold': .5,
              'manual_upload': True, 'competition_score': None}
    freeze_path = folder / 'freeze.json'
    if freeze_path.exists():
        core.require(core.load_json(freeze_path) == freeze, 'Frozen candidate changed')
    else:
        core.save_json(freeze_path, freeze)
    output = folder / 'submission'
    if (output / 'receipt.json').exists():
        receipt = core.load_json(output / 'receipt.json')
        core.require(receipt['checkpoint_hash'] == checkpoint_hash and receipt['csv_hash'] == core.file_hash(output / 'result.csv'), 'Existing submission changed')
        return
    status('exporting_test', experiment=experiment, step=checked['step'])
    core.setup()
    model = core.build_model(experiment).cuda()
    checkpoint_read(folder / 'best.pt', model)
    rows = test_rows()
    predictions = evaluate(model, evaluation_loader(rows, purpose='test'))
    core.require(all(np.isfinite(row['logit']) for row in predictions), 'Nonfinite test prediction')
    core.require([row['image_id'] for row in rows] == [row['image_id'] for row in predictions], 'Submission order differs from template')
    submission = [{'image_id': row['image_id'], 'label': int(row['logit'] >= 0)} for row in predictions]
    core.write_csv(output / 'result.csv', submission, ['image_id', 'label'])
    core.write_csv(output / 'predictions.csv', predictions, core.FIELDS)
    reloaded = core.read_csv(output / 'result.csv')
    core.require([row['image_id'] for row in reloaded] == [row['image_id'] for row in rows], 'Written CSV order mismatch')
    core.require([int(row['label']) for row in reloaded] == [int(row['probability'] >= .5) for row in predictions], 'Threshold mismatch')
    core.save_json(output / 'receipt.json', {'at': core.now(), **freeze, 'rows': len(submission), 'checkpoint_hash': checkpoint_hash,
                                            'csv_hash': core.file_hash(output / 'result.csv'), 'predictions_hash': core.file_hash(output / 'predictions.csv'),
                                            'label_counts_diagnostic_only': dict(Counter(str(row['label']) for row in submission))})
    event('submission_ready', experiment=experiment, path=str(output / 'result.csv'), rows=len(submission), csv_hash=core.file_hash(output / 'result.csv'))
    del model
    torch.cuda.empty_cache()


def diagnose(experiment):
    folder = run_directory(experiment)
    core.setup()
    model = core.build_model(experiment).cuda()
    checkpoint_read(folder / 'best.pt', model)
    model_digest = core.model_hash(model)
    results = {}
    for condition in core.CONDITIONS:
        status('final_diagnostics', experiment=experiment, condition=condition)
        path = folder / 'diagnostics' / f'{condition}.csv'
        if path.exists():
            predictions = core.read_csv(path)
        else:
            predictions = evaluate(model, evaluation_loader(core.split_rows('dev'), condition))
            core.write_csv(path, predictions, core.FIELDS)
        results[condition] = {'metrics': core.metrics(predictions), 'groups': core.grouped_metrics(predictions), 'csv_hash': core.file_hash(path)}
    core.require(core.model_hash(model) == model_digest, 'Diagnostic evaluation mutated weights')
    core.save_json(folder / 'diagnostics/summary.json', results)
    del model
    torch.cuda.empty_cache()
    return results


def finalize(experiment):
    folder = run_directory(experiment)
    core.require((folder / 'trained.json').exists(), 'Training must complete before finalization')
    replay(experiment, 'best')
    export(experiment)
    replay(experiment, 'last')
    results = diagnose(experiment)
    core.save_json(folder / 'completed.json', {'at': core.now(), 'state': 'completed', 'configuration': core.load_json(folder / 'config.json'),
                                               'selected': core.load_json(folder / 'selection.json'), 'diagnostics': results,
                                               'checkpoints': {name: core.file_hash(folder / f'{name}.pt') for name in ('best', 'last')},
                                               'submission': core.load_json(folder / 'submission/receipt.json')})
    report()
    event('experiment_completed', experiment=experiment, selected=core.load_json(folder / 'selection.json'))


def report():
    rows, effects = [], []
    for experiment in core.ORDER:
        folder = run_directory(experiment)
        if not (folder / 'config.json').exists():
            continue
        complete = (folder / 'completed.json').exists()
        row = {'experiment': experiment, 'state': 'completed' if complete else 'incomplete', 'competition_score': '', 'verdict': 'awaiting manual competition feedback'}
        if (folder / 'selection.json').exists():
            selected = core.load_json(folder / 'selection.json')
            row.update(selected_step=selected['step'], **selected['metrics'])
        if (folder / 'submission/result.csv').exists():
            row['submission'] = str(folder / 'submission/result.csv')
        if (folder / 'diagnostics/summary.json').exists():
            result = core.load_json(folder / 'diagnostics/summary.json')
            row.update({condition + '_accuracy': result[condition]['metrics']['accuracy'] for condition in core.CONDITIONS})
        rows.append(row)
        effects.append({'experiment': experiment, 'parent': {'T0': 'historical complete systems, unmatched', 'T1': 'T0', 'T2': 'T1', 'M0': 'T0'}[experiment],
                        'change': core.protocol()['models'][experiment], 'verdict': 'inconclusive until competition feedback; no universal architecture claim'})
    if rows:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        core.write_csv(STATE / 'comparison.csv', rows, fields)
    core.save_json(STATE / 'effect_map.json', effects)
    core.save_json(STATE / 'handoff.json', {'at': core.now(), 'incumbent_competition_accuracy': .611,
                                          'queue': list(core.ORDER), 'completed': [row['experiment'] for row in rows if row['state'] == 'completed'],
                                          'remaining': [experiment for experiment in core.ORDER if not (run_directory(experiment) / 'completed.json').exists()],
                                          'pending_manual_feedback': [row['experiment'] for row in rows if row.get('submission')],
                                          'new_competition_improvement_proven': False})
    lines = ['# RP1：四项单种子实验', '', '历史比赛最好0.611；本表开发分数不是测试准确率估计。每项完成即交付CSV，比赛成绩需手动反馈。', '',
             '| 实验 | 状态 | 选中步数 | 开发Accuracy | 开发AUC | 比赛 |', '|---|---|---:|---:|---:|---|']
    for row in rows:
        lines.append(f'| {row["experiment"]} | {row["state"]} | {row.get("selected_step", "")} | {row.get("accuracy", "")} | {row.get("auc", "")} | 待反馈 |')
    lines += ['', '## 解释限制', '', '- T0相对旧模型同时改变视野、架构和训练配方，不能归因于单一组件。',
              '- T1/T2在同初始化、同视图、同曝光下改变监督；T2还增加正则强度，不能仅据提升证明空间语义机制。',
              '- 所有结果仅seed17；历史开发集已多次观察。原版CoDE的大数据性能不能搬到本适配。',
              '- JPEG仅为冻结的训练扰动，既未证明修复原有处理历史，也未在本轮单独消融。',
              '- 只有实际比赛超过0.611，才记录历史最好提升。没有自动补种子、融合、全8000重训或排行榜阈值搜索。']
    core.atomic_bytes(STATE / '结果报告.md', ('\n'.join(lines) + '\n').encode('utf-8'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('preflight', 'run', 'replay', 'export', 'report'))
    parser.add_argument('--experiment', choices=(*core.ORDER, 'all'), default='all')
    parser.add_argument('--checkpoint', choices=('best', 'last'), default='best')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    STATE.mkdir(parents=True, exist_ok=True)
    core.setup()
    stopping = threading.Event()
    watcher = threading.Thread(target=monitor, args=(stopping,), daemon=True)
    watcher.start()
    try:
        with core.lock(STATE / 'execution.lock'):
            if args.command == 'preflight':
                preflight()
            elif args.command == 'report':
                report()
            elif args.command == 'run':
                for experiment in core.ORDER if args.experiment == 'all' else (args.experiment,):
                    folder = run_directory(experiment)
                    if (folder / 'trained.json').exists() and not (folder / 'completed.json').exists():
                        core.require(args.resume, 'Finalization recovery requires --resume')
                        finalize(experiment)
                    else:
                        train(experiment, args.resume)
                status('completed_queue', experiments=list(core.ORDER) if args.experiment == 'all' else [args.experiment])
            else:
                core.require(args.experiment != 'all', 'Select one experiment for replay/export')
                if args.command == 'replay':
                    replay(args.experiment, args.checkpoint)
                else:
                    export(args.experiment)
    except BaseException as error:
        failure = {'at': core.now(), 'type': type(error).__name__, 'message': str(error), 'traceback': traceback.format_exc()}
        core.append_json(STATE / 'failures.jsonl', failure)
        status('failed', **failure)
        event('failed', **failure)
        raise
    finally:
        stopping.set()


if __name__ == '__main__':
    main()

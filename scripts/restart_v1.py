import argparse
import collections
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback

os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import numpy as np
from PIL import Image
import psutil
from scipy.special import expit
import torch
from torch.nn import functional as functional
from torch.utils.data import DataLoader

import restart_v1_core as core


common = core.common


def status(phase, **values):
    record = {'at': common.now(), 'pid': os.getpid(), 'phase': phase, **values}
    common.save_json(core.STATE / 'status.json', record)
    return record


def event(name, **values):
    record = {'at': common.now(), 'event': name, **values}
    common.append_json(core.STATE / 'events.jsonl', record)
    print(json.dumps(record, ensure_ascii=True, allow_nan=False), flush=True)


def monitor(stop):
    while not stop.wait(1200):
        try:
            current = common.load_json(core.STATE / 'status.json')
            output = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader'], capture_output=True, text=True, timeout=10)
            common.append_json(core.STATE / 'monitor_20min.jsonl', {'at': common.now(), 'status': current, 'gpu': output.stdout.strip(),
                                                                 'process_alive': psutil.pid_exists(current['pid']), 'rss_bytes': psutil.Process().memory_info().rss})
        except Exception as error:
            common.append_json(core.STATE / 'monitor_20min.jsonl', {'at': common.now(), 'error': str(error)})


def evaluation_loader(rows, condition='identity', purpose='dev'):
    folder = core.ensure_cache(rows, purpose, condition)
    return DataLoader(core.CachedBags(folder), batch_size=8, shuffle=False, num_workers=0, pin_memory=True,
                      collate_fn=core.collate_bags, generator=torch.Generator().manual_seed(17006))


def record_prediction(row, trace, logit, **extra):
    return {'image_id': row['image_id'], 'label': int(row.get('label', -1)), 'group_id': row.get('group_id', row['image_id']),
            'width': int(row['width']), 'height': int(row['height']), 'condition': trace['condition'], 'logit': float(logit),
            'probability': float(expit(logit)), 'prediction': int(logit >= 0), 'supplemented': int(trace['supplemented']),
            'unique_regions': trace['unique_regions'], 'coverage': trace['coverage'], **extra}


def evaluate_attention(model, loader, diagnostics=False):
    model.eval()
    output = []
    with torch.inference_mode():
        for batch in loader:
            images = batch['images'].cuda(non_blocking=True).float() / 127.5 - 1
            logits, attention, patch_logits = model(images, details=True)
            entropy = -(attention * attention.clamp_min(1e-20).log()).sum(1)
            duplicate_logits = model(images[:, 4:5].expand(-1, 9, -1, -1, -1).contiguous()) if diagnostics else None
            for index, (row, trace, logit) in enumerate(zip(batch['rows'], batch['traces'], logits.cpu().tolist())):
                extra = {'attention_entropy': float(entropy[index]), 'mean_patch_logit': float(patch_logits[index].mean())}
                if diagnostics:
                    extra['one_region_repeated_logit'] = float(duplicate_logits[index])
                output.append(record_prediction(row, trace, logit, **extra))
    common.require(len(output) == len(loader.dataset) and len({row['image_id'] for row in output}) == len(output), 'Evaluation aggregation mismatch')
    return output


def save_checkpoint(path, model, optimizer, step, configuration, exposure):
    temporary = path.with_suffix('.writing')
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'step': step,
                'rng': common.rng_state(), 'configuration': configuration, 'sources': core.sources(), 'exposure_hash': exposure}, temporary)
    os.replace(temporary, path)


def read_checkpoint(path, model, optimizer=None):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    common.require(saved['sources'] == core.sources(), 'Checkpoint source mismatch')
    model.load_state_dict(saved['model'], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(saved['optimizer'])
        common.restore_rng(saved['rng'])
    return saved


def fit_loader(rows, start, stop, predictor=False, workers=6):
    sampler = core.BalancedSampler(rows, start, stop, batch=64 if predictor else 32, predictor=predictor)
    return DataLoader(core.FitDataset(rows, predictor), batch_sampler=sampler, num_workers=workers,
                      persistent_workers=workers > 0, pin_memory=True, collate_fn=core.collate_fit,
                      generator=torch.Generator().manual_seed(17004), **({'prefetch_factor': 2} if workers else {}))


def train(experiment, resume=False):
    core.validate()
    common.require(common.load_json(core.STATE / 'preflight.json')['passed'], 'Preflight required')
    folder = core.run_folder(experiment)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'trained.json').exists():
        event('training_already_complete', experiment=experiment)
        return
    core.setup()
    predictor = experiment == 'B1'
    rows = core.partitions()[0] if predictor else core.train_rows()
    model = (core.ConditionalPredictor() if predictor else core.AttentionDetector()).cuda()
    initialization = common.model_hash(model)
    total, maximum, decay, warmup, minimum = (10000, .001, .0001, 250, .00001) if predictor else (26250, .0003, .05, 875, .000001)
    optimizer = torch.optim.AdamW(model.parameters(), lr=maximum, weight_decay=decay)
    configuration = {'experiment': experiment, 'seed': 17, 'initialization_hash': initialization, 'fit_ids_hash': common.digest([row['image_id'] for row in rows]),
                     'parameters': sum(parameter.numel() for parameter in model.parameters()), 'total_updates': total,
                     'optimizer': 'AdamW', 'lr': maximum, 'weight_decay': decay, 'warmup': warmup, 'minimum_lr': minimum,
                     'submission_checkpoint': 'fixed last update', 'micro_originals': 64 if predictor else common.load_json(core.STATE / 'benchmark.json')['chosen_micro_originals']}
    path = folder / 'config.json'
    if path.exists():
        common.require(common.load_json(path) == configuration, 'Training configuration differs')
        common.require(resume, 'Existing attempt requires --resume')
    else:
        common.save_json(path, configuration)
    start, exposure = 0, hashlib.sha256(experiment.encode()).hexdigest()
    if resume and (folder / 'last.pt').exists():
        saved = read_checkpoint(folder / 'last.pt', model, optimizer)
        start, exposure = saved['step'], saved['exposure_hash']
    loader = fit_loader(rows, start, total, predictor)
    validation = None if predictor else evaluation_loader(common.split_rows('dev'))
    status('training', experiment=experiment, step=start, total=total)
    event('training_started', **configuration, resumed_step=start)
    aggregate, durations, waits = [], [], []
    last_end = time.monotonic()
    for step_index, batch in enumerate(loader, start):
        iteration_start = time.monotonic()
        waits.append(iteration_start - last_end)
        expected = 64 if predictor else 32
        common.require(len(batch['traces']) == expected and len({item['image_id'] for item in batch['traces']}) == expected, 'Batch identity mismatch')
        common.require(batch['labels'].tolist() == ([0.] * 64 if predictor else [0.] * 16 + [1.] * 16), 'Class balance changed')
        model.train()
        optimizer.zero_grad(set_to_none=True)
        rate = core.learning_rate(step_index, total, maximum, warmup, minimum)
        for group in optimizer.param_groups:
            group['lr'] = rate
        images = batch['images'].cuda(non_blocking=True).float()
        if predictor:
            images = images / 255
            phases = (torch.arange(len(images), device='cuda') + step_index) % 4
            loss = core.predictor_loss(model, images, phases)
            common.require(bool(torch.isfinite(loss)), 'Nonfinite predictor loss')
            loss.backward()
            values = {'loss': float(loss.detach())}
        else:
            images = images / 127.5 - 1
            labels = batch['labels'].cuda()
            micro = configuration['micro_originals']
            loss_total, correct = 0., 0
            for offset in range(0, expected, micro):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits = model(images[offset:offset + micro])
                loss = functional.binary_cross_entropy_with_logits(logits.float(), labels[offset:offset + micro], reduction='sum') / expected
                common.require(bool(torch.isfinite(loss)), 'Nonfinite classification loss')
                loss.backward()
                loss_total += float(loss.detach())
                correct += int(((logits >= 0) == labels[offset:offset + micro].bool()).sum())
            values = {'loss': loss_total, 'accuracy': correct / expected}
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        step = step_index + 1
        torch.cuda.synchronize()
        durations.append(time.monotonic() - iteration_start)
        aggregate.append(values)
        exposure = hashlib.sha256((exposure + common.digest(batch['traces'])).encode()).hexdigest()
        if step == 1 or step % 175 == 1:
            common.append_json(folder / 'input_trace.jsonl', {'step': step, 'traces': batch['traces']})
        if step == 1 or step % 175 == 0 or step == total:
            record = {'at': common.now(), 'step': step, 'lr': rate, 'gradient_norm_before_clip': float(gradient_norm),
                      'mean_update_seconds': float(np.mean(durations)), 'mean_data_wait_seconds': float(np.mean(waits)),
                      'exposure_hash': exposure, **{key: float(np.mean([item[key] for item in aggregate])) for key in values}}
            common.append_json(folder / 'training.jsonl', record)
            save_checkpoint(folder / 'last.pt', model, optimizer, step, configuration, exposure)
            status('training', experiment=experiment, total=total, **record)
            if step == 1:
                event('first_update_passed', experiment=experiment, **record)
            aggregate, durations, waits = [], [], []
        if not predictor and step % 875 == 0:
            status('evaluating_dev', experiment=experiment, step=step)
            predictions = evaluate_attention(model, validation)
            measured = common.metrics(predictions)
            common.write_csv(folder / 'evaluations' / f'step_{step:06d}.csv', predictions)
            common.append_json(folder / 'evaluation.jsonl', {'step': step, 'metrics': measured})
            event('dev_evaluation', experiment=experiment, step=step, metrics=measured, selection='none; fixed last')
            status('training', experiment=experiment, step=step, total=total, latest_dev=measured)
        last_end = time.monotonic()
    common.require(step == total, 'Incomplete training')
    common.save_json(folder / 'trained.json', {'at': common.now(), 'experiment': experiment, 'step': step, 'checkpoint_sha256': common.file_hash(folder / 'last.pt'),
                                             'initialization_hash': initialization, 'exposure_hash': exposure, 'fixed_last': True})
    del loader, validation, optimizer, model, images
    torch.cuda.empty_cache()
    event('training_completed', experiment=experiment, step=step)


def test_rows():
    template = common.read_csv(core.ROOT / 'data/sample_submission.csv')
    result = []
    for item in template:
        identifier = item['image_id']
        path = core.ROOT / 'data/dataset/test' / identifier
        common.require(path.parent.resolve() == (core.ROOT / 'data/dataset/test').resolve(), 'Invalid test ID')
        with Image.open(path) as image:
            width, height = image.size
        result.append({'image_id': identifier, 'image_path': f'dataset/test/{identifier}', 'label': '-1', 'group_id': identifier,
                       'width': str(width), 'height': str(height), 'split': 'test'})
    common.require(len(result) == 1000 and len({row['image_id'] for row in result}) == 1000, 'Test template mismatch')
    return result


def report_groups(predictions):
    annotations = {row['image_id']: row['category'] for row in common.read_csv(core.ROOT / 'research/debias_v5/content/annotations.csv')}
    groups = collections.defaultdict(list)
    for row in predictions:
        groups['all'].append(row)
        groups['supplemented' if row['supplemented'] else 'native_no_supplement'].append(row)
        label = int(row['label'])
        short = min(int(row['width']), int(row['height']))
        name = f'AI_export_{row["width"]}x{row["height"]}' if label else 'real_short_' + str(sum(short >= bound for bound in (128, 192, 256, 384, 512, 768)))
        groups[name].append(row)
        groups['theme_' + annotations.get(row['image_id'], 'unknown')].append(row)
    return {key: common.metrics(rows) for key, rows in groups.items()}


def freeze(experiment, extra=None):
    folder = core.run_folder(experiment)
    path = folder / 'freeze.json'
    record = {'experiment': experiment, 'checkpoint_sha256': common.file_hash(folder / 'last.pt'), 'sources': core.sources(),
              'configuration': common.load_json(folder / 'config.json'), 'threshold': .5, 'selection': 'fixed last', **(extra or {})}
    if path.exists():
        common.require(common.load_json(path) == record, 'Frozen artifact changed')
    else:
        common.save_json(path, record)
    return common.file_hash(path)


def submission(experiment, predictions):
    template = common.read_csv(core.ROOT / 'data/sample_submission.csv')
    common.require([row['image_id'] for row in predictions] == [row['image_id'] for row in template], 'Submission ID order mismatch')
    common.require(len(predictions) == 1000 and all(np.isfinite(row['logit']) for row in predictions), 'Invalid test prediction')
    rows = [{'image_id': row['image_id'], 'label': int(row['logit'] >= 0)} for row in predictions]
    common.require(all(row['label'] in (0, 1) for row in rows), 'Invalid submission labels')
    output = core.STATE / 'submissions' / f'submission_{experiment}.csv'
    common.write_csv(output, rows, ('image_id', 'label'))
    common.write_csv(output.with_name(f'{experiment}_test_logits.csv'), predictions)
    receipt = {'experiment': experiment, 'rows': len(rows), 'sha256': common.file_hash(output), 'freeze_sha256': common.file_hash(core.run_folder(experiment) / 'freeze.json'),
               'threshold': .5, 'template_order_verified': True, 'competition_score': None, 'uploaded': False,
               'note': 'Manual upload only after quota recovery; no automatic submission'}
    common.save_json(output.with_suffix('.json'), receipt)
    event('submission_file_ready', **receipt, path=str(output))


def same_region_rows():
    selected = []
    for label in (0, 1):
        eligible = [row for row in common.split_rows('dev') if int(row['label']) == label and min(int(row['width']), int(row['height'])) >= 128]
        selected += sorted(eligible, key=lambda row: common.digest(['RST1-region', row['image_id']]))[:128]
    return selected


def finalize_attention():
    folder = core.run_folder('A1')
    if (folder / 'completed.json').exists():
        return
    core.setup()
    model = core.AttentionDetector().cuda().eval()
    saved = read_checkpoint(folder / 'last.pt', model)
    common.require(saved['step'] == 26250, 'A1 submission requires final update')
    freeze('A1')
    reports = {}
    for condition in core.CONDITIONS:
        status('final_dev_diagnostics', experiment='A1', condition=condition)
        predictions = evaluate_attention(model, evaluation_loader(common.split_rows('dev'), condition), diagnostics=condition == 'identity')
        common.write_csv(folder / 'diagnostics' / f'{condition}.csv', predictions)
        reports[condition] = report_groups(predictions)
        if condition == 'identity':
            replay = evaluate_attention(model, evaluation_loader(common.split_rows('dev')))
            error = max(abs(first['logit'] - second['logit']) for first, second in zip(predictions, replay))
            common.require(error <= 1e-6, 'A1 final replay differs')
            common.save_json(folder / 'replay.json', {'max_logit_error': error, 'checkpoint_sha256': common.file_hash(folder / 'last.pt')})
    region = evaluate_attention(model, evaluation_loader(same_region_rows(), 'half_restore_region'))
    common.write_csv(folder / 'diagnostics/half_restore_region.csv', region)
    reports['half_restore_region'] = report_groups(region)
    common.save_json(folder / 'diagnostics/summary.json', reports)
    rows = test_rows()
    status('frozen_test_inference', experiment='A1')
    predictions = evaluate_attention(model, evaluation_loader(rows, purpose='test'))
    submission('A1', predictions)
    common.save_json(folder / 'completed.json', {'at': common.now(), 'experiment': 'A1', 'dev': reports['identity']['all'], 'competition_accuracy': None})
    del model
    torch.cuda.empty_cache()


def feature_predictions(classifier, features, identifiers, folder):
    rows = common.read_csv(folder / 'rows.csv')
    traces = common.load_json(folder / 'traces.json')
    common.require(identifiers == [row['image_id'] for row in rows], 'Feature row order differs')
    logits = classifier.decision_function(features)
    return [record_prediction(row, trace, logit) for row, trace, logit in zip(rows, traces, logits)]


def finalize_predictor():
    import restart_v1_features as features
    folder = core.run_folder('B1')
    if (folder / 'completed.json').exists():
        return
    core.setup()
    model = core.ConditionalPredictor().cuda().eval()
    saved = read_checkpoint(folder / 'last.pt', model)
    common.require(saved['step'] == 10000, 'B1 submission requires final update')
    predictor_rows, classifier_rows = core.partitions()
    status('B0_statistics_fit', experiment='B1')
    predictor_cache = core.ensure_cache(predictor_rows, 'fit')
    fixed_path = core.STATE / 'B0_fixed_predictor.json'
    fixed = common.load_json(fixed_path) if fixed_path.exists() else features.fit_fixed_predictor(predictor_cache)
    classifier_cache = core.ensure_cache(classifier_rows, 'fit')
    classifiers = {}
    for method, control in (('B0', fixed), ('B1', None)):
        status('classifier_features_and_fit', experiment=method)
        values, identifiers = features.extract(model, classifier_cache, method, control)
        classifiers[method] = features.fit_classifier(values, identifiers, classifier_rows, method)
    freeze('B1', {'classifier_sha256': common.file_hash(core.STATE / 'classifiers/B1.joblib')})
    reports = {method: {} for method in classifiers}
    for condition in (*core.CONDITIONS, 'half_restore_region'):
        rows = same_region_rows() if condition == 'half_restore_region' else common.split_rows('dev')
        cache = core.ensure_cache(rows, 'dev', condition)
        for method, control in (('B0', fixed), ('B1', None)):
            status('final_dev_features', experiment=method, condition=condition)
            values, identifiers = features.extract(model, cache, method, control)
            predictions = feature_predictions(classifiers[method], values, identifiers, cache)
            common.write_csv(folder / 'diagnostics' / method / f'{condition}.csv', predictions)
            reports[method][condition] = report_groups(predictions)
    common.save_json(folder / 'diagnostics/summary.json', reports)
    cache = core.ensure_cache(test_rows(), 'test')
    status('frozen_test_features', experiment='B1')
    values, identifiers = features.extract(model, cache, 'B1')
    predictions = feature_predictions(classifiers['B1'], values, identifiers, cache)
    submission('B1', predictions)
    common.save_json(folder / 'completed.json', {'at': common.now(), 'experiment': 'B1', 'dev': reports['B1']['identity']['all'],
                                               'B0_control': reports['B0']['identity']['all'], 'competition_accuracy': None})
    del model
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('prepare', 'check', 'benchmark', 'run', 'finalize'))
    parser.add_argument('--experiment', choices=('A1', 'B1', 'all'), default='all')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    core.setup()
    if args.command == 'prepare':
        fit, dev = core.prepare()
        event('prepared', fit=len(fit), dev=len(dev))
        return
    core.validate()
    if args.command in ('check', 'benchmark'):
        from restart_v1_checks import checks, benchmark
        (checks if args.command == 'check' else benchmark)()
        return
    stop = threading.Event()
    thread = threading.Thread(target=monitor, args=(stop,), daemon=True)
    thread.start()
    try:
        with common.lock(core.STATE / 'training.lock'):
            for experiment in (('A1', 'B1') if args.experiment == 'all' else (args.experiment,)):
                if args.command == 'run':
                    train(experiment, args.resume)
                (finalize_attention if experiment == 'A1' else finalize_predictor)()
            status('completed_core_queue_await_manual_scores', candidates=['A1', 'B1'], new_competition_improvement_proven=False)
            event('core_queue_completed', upload_performed=False, A2_started=False)
    except Exception:
        error = traceback.format_exc()
        status('failed', error=error)
        event('failed', error=error)
        raise
    finally:
        stop.set()
        thread.join(timeout=2)


if __name__ == '__main__':
    main()

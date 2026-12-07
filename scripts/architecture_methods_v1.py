import argparse
import ast
from collections import Counter
import copy
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import numpy as np
import timm
import torch
from torch import nn
from torch.nn import functional

import architecture_methods_models_v1 as models
import processing_bridge_v2 as bridge
from audit_competition_update import DATA, read_csv, require, save_json, write_csv
from canonical95 import run_lock
from src.data import file_sha256


STATE = ROOT / 'research/architecture_methods_v1_20261126'
RUNS = {'MR': 'AM1R1_MR_mambaout_femto_native512_J0_s17', 'FR': 'AM1R1_FR_ferretnet_S_median3_native512_J0_s17'}


def event(name, **values):
    record = {'event': name, 'at': bridge.timestamp(), **values}
    bridge.append_json(STATE / 'events.jsonl', record)
    print(json.dumps(record, ensure_ascii=False), flush=True)


def status(phase, **values):
    save_json(STATE / 'status.json', {'phase': phase, 'at': bridge.timestamp(), 'pid': os.getpid(), **values})


def folder(method):
    return ROOT / 'runs' / RUNS[method]


def config_for(method, microbatch=None):
    files = [Path(__file__), ROOT / 'scripts/architecture_methods_models_v1.py', ROOT / 'scripts/processing_bridge_v2.py',
             ROOT / 'scripts/full_image_v1.py', ROOT / 'scripts/history_control_v1.py', bridge.current.MANIFEST,
             STATE / 'contract.json', ROOT / 'research/history_control_v1/panels.json']
    files.extend(sorted((ROOT / 'src').rglob('*.py')))
    if method == 'FR':
        files.extend(ROOT / 'research/web_lookup_20261125/sources' / name for name in
                     ('ferret_model.decoded.txt', 'ferret_lpd.decoded.txt', 'ferret_config.decoded.txt'))
    return {'run_id': RUNS[method], 'method': method, 'seed': 17, 'epochs': 40, 'batch_size': 32,
            'microbatch': microbatch or 32, 'input': 'native_full_RGB512', 'processing': 'J0',
            'learning_rate': 3e-4 if method == 'MR' else 2e-4, 'minimum_learning_rate': 1e-6,
            'weight_decay': 0.05 if method == 'MR' else 5e-4, 'warmup_epochs': 5 if method == 'MR' else 0,
            'schedule': '40epoch_cosine' if method == 'MR' else 'fixed_author_LR',
            'gradient_clip': 1.0 if method == 'MR' else None, 'optimizer': 'AdamW' if method == 'MR' else 'Adam',
            'Adam_betas': [0.9, 0.999] if method == 'MR' else [0.937, 0.999],
            'normalization_mean': list(bridge.RGB_MEAN), 'normalization_std': list(bridge.RGB_STD),
            'pretrained': False, 'amp': 'BF16', 'evaluation': 'strict_FP32', 'timm': timm.__version__,
            'selection': 'Two-boundarymeanBCE_at10registeredpoints;rawBCE_thenearlier',
            'source_hashes': {str(path.relative_to(ROOT)): file_sha256(path) for path in files}}


def optimizer_for(model, config):
    if config['method'] == 'FR':
        return torch.optim.Adam(model.parameters(), lr=config['learning_rate'], betas=tuple(config['Adam_betas']),
                                 weight_decay=config['weight_decay'])
    decayed, exempt = [], []
    for name, parameter in model.named_parameters():
        (exempt if parameter.ndim <= 1 or name.endswith('.bias') else decayed).append(parameter)
    return torch.optim.AdamW([{'params': decayed, 'weight_decay': config['weight_decay']},
                             {'params': exempt, 'weight_decay': 0.0}], lr=config['learning_rate'])


def rate_for(config, step):
    if config['method'] == 'FR':
        return config['learning_rate']
    return bridge.legacy.learning_rate(config, step, 7000, 875)


def update(model, optimizer, batch, config, step):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    rate = rate_for(config, step)
    for group in optimizer.param_groups:
        group['lr'] = rate
    mean, std = bridge.normalization()
    labels = batch['labels'].cuda(non_blocking=True)
    images = batch['images'].cuda(non_blocking=True)
    all_logits = []
    total_loss = 0.0
    for start in range(0, len(labels), config['microbatch']):
        stop = min(start + config['microbatch'], len(labels))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model((images[start:stop] - mean) / std).flatten()
            loss = functional.binary_cross_entropy_with_logits(logits.float(), labels[start:stop], reduction='sum') / len(labels)
        require(bool(torch.isfinite(loss)), 'Nonfinite architecture training loss')
        loss.backward()
        total_loss += float(loss.detach())
        all_logits.append(logits.detach().float().cpu())
    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip'] or float('inf'), error_if_nonfinite=True)
    optimizer.step()
    return total_loss, float(gradient), torch.cat(all_logits), rate


def author_equivalence():
    namespace = {'torch': torch, 'nn': nn, 'F': functional}
    for name, classes in [('ferret_lpd.decoded.txt', {'MaskMedianValues'}),
                          ('ferret_model.decoded.txt', {'SeparableConv2d', 'DilatedConv2d', 'DSBlock', 'Ferret'})]:
        path = ROOT / 'research/web_lookup_20261125/sources' / name
        source = ast.parse(path.read_text(encoding='utf-8'))
        selected = ast.Module(body=[node for node in source.body if isinstance(node, ast.ClassDef) and node.name in classes],
                              type_ignores=[])
        require(len(selected.body) == len(classes), 'Archived author classes missing')
        exec(compile(selected, str(path), 'exec'), namespace)
    bridge.current.setup()
    adapted = models.Ferret().cuda().eval()
    bridge.current.setup()
    original = namespace['Ferret'](3, 1, 32, [2, 2], 'median', 3,
                                   {'median': namespace['MaskMedianValues']}).cuda().eval()
    require(bridge.legacy.state_hash(adapted) == bridge.legacy.state_hash(original), 'Author initialization/keys differ')
    inputs = torch.linspace(-2, 2, 3 * 3 * 32 * 32, device='cuda').reshape(3, 3, 32, 32)
    with bridge.inference_settings(), torch.inference_mode():
        median_difference = float((adapted.lpd(inputs) - original.lpd(inputs)).abs().max())
        output_difference = float((adapted(inputs) - original(inputs)).abs().max())
    require(median_difference == 0.0 and output_difference <= 1e-7, 'Chunked author method differs')
    return {'passed': True, 'initialization_and_parameter_keys_identical': True,
            'median_max_difference': median_difference, 'model_max_difference': output_difference,
            'adaptation': 'Batch-chunked fixed median only; fullbatchBN preserved; native512 and common RGB normalization'}


def prepare():
    contract = bridge.load_json(STATE / 'contract.json')
    require(contract['methods'] == ['MR', 'FR'] and contract['maximum_new_training_updates'] == 14000,
            'Architecture scope differs')
    require(timm.__version__ == '1.0.31', 'Unexpected model-library version')
    cache = bridge.load_json(bridge.current.STATE / 'rgb_cache.json')
    require(file_sha256(bridge.current.CACHE) == cache['cache_sha256'], 'Training cache changed')
    fit = bridge.current.read_split(bridge.current.MANIFEST, 'train')
    development, selected = bridge.panels()
    require(not ({row['image_id'] for row in fit} & {row['image_id'] for row in development}), 'Train/dev overlap')
    sampler = bridge.history.HistorySampler(fit, 32, 17)
    expected = {row['epoch']: row for row in bridge.read_metrics(bridge.directory('J0') / 'metrics.jsonl')}
    for epoch in range(40):
        sampler.epoch = epoch
        require(sampler.fingerprint() == expected[epoch + 1]['sample_order_sha256'], 'Original order differs')
    sampler.epoch = 0
    keys = list(iter(sampler))[:2]
    dataset = bridge.BridgeImages(fit, 'J0')
    batches = [bridge.training_collate([dataset[key] for key in batch]) for batch in keys]
    save_json(STATE / 'author_equivalence.json', author_equivalence())
    checked = []
    for method in RUNS:
        status('preflight', method=method)
        success = None
        for microbatch in ([32, 8] if method == 'MR' else [32]):
            bridge.current.setup()
            model = models.build_model(method).cuda()
            config = config_for(method, microbatch)
            optimizer = optimizer_for(model, config)
            initialization = bridge.legacy.state_hash(model)
            try:
                torch.cuda.reset_peak_memory_stats()
                first = update(model, optimizer, batches[0], config, 0)
                saved = {'model': bridge.state_cpu(model), 'optimizer': copy.deepcopy(optimizer.state_dict()),
                         'rng': bridge.legacy.rng_state()}
                disk_probe = STATE / f'preflight_state_{method}.pt'
                bridge.legacy.atomic_checkpoint(disk_probe, saved)
                disk_saved = torch.load(disk_probe, map_location='cpu', weights_only=False)
                require(bridge.digest(saved['model']) == bridge.digest(disk_saved['model']), 'Checkpoint serialization differs')
                second = update(model, optimizer, batches[1], config, 1)
                expected_hash = bridge.legacy.state_hash(model)
                model.load_state_dict(saved['model'])
                optimizer.load_state_dict(saved['optimizer'])
                bridge.legacy.restore_rng(saved['rng'])
                replay = update(model, optimizer, batches[1], config, 1)
                require(replay[:2] == second[:2] and bridge.legacy.state_hash(model) == expected_hash, 'Resumed update differs')
                probe = bridge.loader(bridge.full.FullEvaluation([(row, 'raw') for row in selected[:8]]), batch_size=8)
                observed = bridge.predict(model, probe, forward_batch=4)
                repeated = bridge.predict(model, probe, forward_batch=2)
                difference = max(abs(first_row['logit'] - second_row['logit']) for first_row, second_row in zip(observed, repeated))
                require(difference <= 1e-4, 'FP32 batch replay differs')
                success = {'method': method, 'passed': True, 'microbatch': microbatch, 'effective_batch': 32,
                           'initial_weights_sha256': initialization, 'parameters': sum(value.numel() for value in model.parameters()),
                           'first_loss': first[0], 'first_gradient': first[1], 'resume_identical': True,
                           'checkpoint_disk_roundtrip_identical': True,
                           'FP32_batch_replay_max_difference': difference,
                           'peak_gpu_gib': torch.cuda.max_memory_allocated() / 1024 ** 3,
                           'pretrained': False, 'preflight_updates_not_formal_training': 3}
                save_json(STATE / f'configuration_{method}.json', config)
                break
            except torch.OutOfMemoryError:
                bridge.append_json(STATE / 'memory_preflight_failures.jsonl', {'method': method, 'microbatch': microbatch,
                                   'error': traceback.format_exc(), 'formal_training': False})
                if method != 'MR' or microbatch != 32:
                    raise
            finally:
                del model, optimizer
                gc.collect()
                torch.cuda.empty_cache()
        require(success is not None, 'No valid architecture preflight')
        checked.append(success)
        event('method_preflight_passed', **success)
    save_json(STATE / 'preflight.json', {'passed': True, 'methods': checked, 'all40_original_orders_match': True,
              'no_test_training': True, 'cache_verified': True})


def train(method, resume):
    config_path = STATE / f'configuration_{method}.json'
    config = bridge.load_json(config_path)
    require(config == config_for(method, config['microbatch']) and bridge.load_json(STATE / 'preflight.json')['passed'],
            'Frozen architecture configuration differs')
    target = folder(method)
    target.mkdir(parents=True, exist_ok=True)
    (target / 'checkpoints').mkdir(parents=True, exist_ok=True)
    require(not (target / 'result.json').exists(), 'Architecture run already completed')
    require(resume or not (target / 'config.json').exists(), 'Architecture run requires explicit resume')
    bridge.current.setup()
    model = models.build_model(method).cuda()
    optimizer = optimizer_for(model, config)
    initialization = bridge.legacy.state_hash(model)
    preflight = next(row for row in bridge.load_json(STATE / 'preflight.json')['methods'] if row['method'] == method)
    require(initialization == preflight['initial_weights_sha256'], 'Architecture initialization changed')
    fit = bridge.current.read_split(bridge.current.MANIFEST, 'train')
    development, selected = bridge.panels()
    panel_ids = {row['image_id'] for row in selected}
    sampler = bridge.history.HistorySampler(fit, 32, 17)
    train_loader = bridge.loader(bridge.BridgeImages(fit, 'J0'), sampler=sampler)
    dev_loader = bridge.loader(bridge.full.FullEvaluation([(row, 'raw') for row in development]))
    diagnostic_loader = bridge.loader(bridge.full.FullEvaluation([(row, condition) for condition in bridge.CONDITIONS[1:]
                                                                 for row in selected]))
    config_hash = file_sha256(config_path)
    start_epoch, global_step, offset = 0, 0, 0.0
    best_native, best_boundary = None, None
    if resume:
        checkpoint = torch.load(target / 'last.pt', map_location='cpu', weights_only=False)
        require(checkpoint['configuration_sha256'] == config_hash, 'Resume config differs')
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        bridge.legacy.restore_rng(checkpoint['rng'])
        train_loader.generator.set_state(checkpoint['loader_rng'])
        start_epoch, global_step, offset = checkpoint['epoch'], checkpoint['global_step'], checkpoint['wall_seconds']
        best_native, best_boundary = checkpoint['best_native'], checkpoint['best_boundary']
        if (target / 'metrics.jsonl').exists():
            require(all(row['epoch'] <= start_epoch for row in bridge.read_metrics(target / 'metrics.jsonl')), 'Log ahead of resume')
    else:
        save_json(target / 'config.json', config)
        save_json(target / 'environment.json', {'python': sys.version, 'torch': torch.__version__, 'timm': timm.__version__,
                  'parameters': preflight['parameters'], 'initial_weights_sha256': initialization,
                  'pretrained': False, 'normalization': [list(bridge.RGB_MEAN), list(bridge.RGB_STD)]})
    started = time.monotonic()
    heartbeat = 0.0
    expected_orders = {row['epoch']: row['sample_order_sha256'] for row in bridge.read_metrics(bridge.directory('J0') / 'metrics.jsonl')}
    with run_lock(target):
        for epoch in range(start_epoch, 40):
            sampler.epoch = epoch
            epoch_started = time.monotonic()
            total_loss, total_correct, count = 0.0, 0, 0
            maximum_gradient = 0.0
            exposure = []
            torch.cuda.reset_peak_memory_stats()
            for batch_index, batch in enumerate(train_loader):
                loss, gradient, logits, rate = update(model, optimizer, batch, config, global_step)
                global_step += 1
                count += len(batch['labels'])
                total_loss += loss * len(batch['labels'])
                total_correct += int(((logits >= 0) == (batch['labels'] >= 0.5)).sum())
                maximum_gradient = max(maximum_gradient, gradient)
                exposure.extend(batch['image_ids'])
                if epoch == 0 and batch_index == 0:
                    save_json(target / 'first_batch_review.json', {'passed': True, 'loss': loss, 'gradient': gradient,
                              'class_counts': dict(Counter(batch['labels'].tolist())), 'processing': dict(Counter(batch['conditions'])),
                              'effective_batch': 32, 'microbatch': config['microbatch']})
                if time.monotonic() - heartbeat > 60:
                    status('training', method=method, epoch=epoch + 1, batch=batch_index + 1, updates=global_step,
                           loss=loss, gradient=gradient)
                    heartbeat = time.monotonic()
            require(count == len(set(exposure)) == 5600 and global_step == (epoch + 1) * 175, 'Exposure/update count differs')
            require(sampler.fingerprint() == expected_orders[epoch + 1], 'Original exposure order differs')
            status('validation', method=method, epoch=epoch + 1)
            raw = bridge.predict(model, dev_loader)
            require([row['image_id'] for row in raw] == [row['image_id'] for row in development], 'Development ID order differs')
            write_csv(target / f'dev/epoch{epoch + 1:03d}.csv', raw)
            if epoch == 0 and method == 'MR':
                original_path = ROOT / 'runs/AM1_MR_mambaout_femto_native512_J0_s17/dev/epoch001.csv'
                if original_path.exists():
                    old = read_csv(original_path)
                    first_difference = max(abs(row['logit'] - float(previous['logit'])) for row, previous in zip(raw, old))
                    require(first_difference <= 1e-7, 'First epoch differs after directory-only repair')
                    save_json(target / 'repair_first_epoch_equivalence.json', {'passed': True,
                              'dev_max_difference': first_difference, 'original': str(original_path.relative_to(ROOT))})
            values = bridge.history.metrics(raw)
            diagnostic = {}
            boundary_key = None
            if epoch + 1 in bridge.EVALUATION_EPOCHS:
                processed = bridge.predict(model, diagnostic_loader)
                panel_rows = [row for row in raw if row['image_id'] in panel_ids] + processed
                diagnostic = bridge.history.summarize(panel_rows)
                write_csv(target / f'diagnostics/epoch{epoch + 1:03d}.csv', panel_rows)
                boundary_key = (float(np.mean([diagnostic[name]['bce'] for name in bridge.history.BOUNDARIES])),
                                values['bce'], epoch + 1)
            if best_native is None or (values['bce'], epoch + 1) < tuple(best_native['key']):
                best_native = {'epoch': epoch + 1, 'key': [values['bce'], epoch + 1]}
            if boundary_key and (best_boundary is None or boundary_key < tuple(best_boundary['key'])):
                best_boundary = {'epoch': epoch + 1, 'key': list(boundary_key)}
            record = {'method': method, 'epoch': epoch + 1, 'global_step': global_step, 'at': bridge.timestamp(),
                      'train_bce': total_loss / count, 'train_accuracy': total_correct / count, 'train_images': count,
                      'dev': values, 'conditions': diagnostic, 'boundary_bce': boundary_key[0] if boundary_key else None,
                      'gradient_norm_max': maximum_gradient, 'learning_rate': rate, 'sample_order_sha256': sampler.fingerprint(),
                      'epoch_seconds': time.monotonic() - epoch_started, 'wall_seconds': offset + time.monotonic() - started,
                      'peak_gpu_gib': torch.cuda.max_memory_allocated() / 1024 ** 3}
            payload = {'model': bridge.state_cpu(model), 'epoch': epoch + 1, 'global_step': global_step,
                       'record': record, 'config': config, 'configuration_sha256': config_hash}
            bridge.legacy.atomic_checkpoint(target / f'checkpoints/epoch{epoch + 1:03d}.pt', payload)
            bridge.legacy.atomic_checkpoint(target / 'last.pt', {**payload, 'optimizer': optimizer.state_dict(),
                'scaler': {}, 'rng': bridge.legacy.rng_state(), 'loader_rng': train_loader.generator.get_state(),
                'wall_seconds': record['wall_seconds'], 'best_native': best_native, 'best_boundary': best_boundary})
            bridge.append_json(target / 'metrics.jsonl', record)
            save_json(target / 'selection.json', {'best_native': best_native, 'best_boundary': best_boundary,
                      'fixed_epoch': 20, 'test_not_used_for_selection': True})
            save_json(target / 'status.json', {'phase': 'epoch_complete', **record, 'best_boundary': best_boundary})
            event('epoch_complete', method=method, epoch=epoch + 1, train_accuracy=record['train_accuracy'],
                  raw_accuracy=values['accuracy'], boundary_bce=record['boundary_bce'], seconds=record['epoch_seconds'])
            if epoch == 0:
                require(all(bool(torch.isfinite(value).all()) for value in payload['model'].values()), 'Nonfinite first weights')
                save_json(target / 'first_epoch_review.json', {'passed': True, 'updates': global_step,
                          'originals': count, 'dev_images': len(raw), 'test_training': False})
    save_json(target / 'result.json', {'completed': True, 'method': method, 'epochs': 40, 'global_step': global_step,
              'best_native': best_native, 'best_boundary': best_boundary, 'wall_seconds': offset + time.monotonic() - started,
              'competition_accuracy': None})
    event('training_completed', method=method, updates=global_step)


def deliver(method):
    target = folder(method)
    require(bridge.load_json(target / 'result.json')['global_step'] == 7000, 'Architecture training incomplete')
    selection = bridge.load_json(target / 'selection.json')
    epochs = [('primary', selection['best_boundary']['epoch']), ('fixed020', 20)]
    frozen = []
    for role, epoch in epochs:
        source = target / f'checkpoints/epoch{epoch:03d}.pt'
        frozen.append({'role': role, 'epoch': epoch, 'checkpoint': str(source.relative_to(ROOT)),
                       'checkpoint_sha256': file_sha256(source)})
    output = STATE / 'delivery' / method
    freeze = {'method': method, 'selection': selection, 'candidates': frozen,
              'inference': 'nativeRGB512 FP32 threshold0.5', 'test_ratio_used_for_selection': False}
    freeze_path = output / 'freeze_before_test.json'
    require(not freeze_path.exists() or bridge.load_json(freeze_path) == freeze, 'Frozen candidate changed')
    save_json(freeze_path, freeze)
    bridge.current.setup()
    development, selected = bridge.panels()
    requests = [(row, 'raw') for row in development]
    requests += [(row, condition) for condition in bridge.CONDITIONS[1:] for row in selected]
    tests = read_csv(bridge.current.STATE / 'test_manifest.csv')
    template = read_csv(DATA / 'sample_submission.csv')
    receipts, used = [], set()
    for candidate in frozen:
        if candidate['epoch'] in used:
            continue
        used.add(candidate['epoch'])
        candidate_dir = output / candidate['role']
        if (candidate_dir / 'verification.json').exists():
            receipts.append(bridge.load_json(candidate_dir / 'verification.json'))
            continue
        status('delivery', method=method, role=candidate['role'], epoch=candidate['epoch'])
        model = models.build_model(method).cuda()
        saved = torch.load(ROOT / candidate['checkpoint'], map_location='cpu', weights_only=False)
        model.load_state_dict(saved['model'])
        predictions = bridge.predict(model, bridge.loader(bridge.full.FullEvaluation(requests)))
        raw = [row for row in predictions if row['condition'] == 'raw']
        recorded = read_csv(target / f'dev/epoch{candidate["epoch"]:03d}.csv')
        difference = max(abs(row['logit'] - float(old['logit'])) for row, old in zip(raw, recorded))
        probe = bridge.predict(model, bridge.loader(bridge.full.FullEvaluation([(row, 'raw') for row in selected])), forward_batch=8)
        by_id = {row['image_id']: row for row in raw}
        batch_difference = max(abs(row['logit'] - by_id[row['image_id']]['logit']) for row in probe)
        require(max(difference, batch_difference) <= 1e-4, 'Architecture development replay differs')
        test_rows = bridge.predict(model, bridge.loader(bridge.full.FullTest(tests)))
        require(len(test_rows) == len({row['image_id'] for row in test_rows}) == 1000, 'Wrong test count')
        require([row['image_id'] for row in test_rows] == [row['image_id'] for row in template], 'Submission order differs')
        write_csv(candidate_dir / 'development_predictions.csv', predictions)
        write_csv(candidate_dir / 'test_predictions.csv', test_rows)
        submission = candidate_dir / f'submission_{method}_{candidate["role"]}_epoch{candidate["epoch"]:03d}_s17.csv'
        write_csv(submission, [{'image_id': row['image_id'], 'label': row['prediction']} for row in test_rows])
        panel_ids = {row['image_id'] for row in selected}
        receipt = {**candidate, 'method': method, 'native_dev': bridge.history.metrics(raw),
                   'conditions': bridge.history.summarize([row for row in predictions if row['image_id'] in panel_ids]),
                   'source_groups': bridge.history.grouped_metrics(raw, development),
                   'submission': str(submission.relative_to(ROOT)), 'submission_sha256': file_sha256(submission),
                   'prediction_counts': dict(Counter(str(row['prediction']) for row in test_rows)),
                   'dev_replay_max_difference': difference, 'dev_batch_replay_max_difference': batch_difference,
                   'competition_accuracy': None, 'automatic_upload': False}
        save_json(candidate_dir / 'verification.json', receipt)
        receipts.append(receipt)
        del model, saved
        gc.collect()
        torch.cuda.empty_cache()
    save_json(output / 'summary.json', {'method': method, 'candidates': receipts, 'competition_accuracy': None})
    event('delivery_completed', method=method, files=len(receipts))


def monitor(stop):
    while not stop.wait(1200):
        try:
            gpu = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader'],
                                 capture_output=True, text=True, timeout=10).stdout.strip()
            bridge.append_json(STATE / 'monitor_20min.jsonl', {'at': bridge.timestamp(),
                               'status': bridge.load_json(STATE / 'status.json'), 'GPU': gpu})
        except Exception as error:
            bridge.append_json(STATE / 'monitor_errors.jsonl', {'error': repr(error), 'at': bridge.timestamp()})


def execute(name, arguments):
    status('starting_' + name)
    with (STATE / f'console_{name}.log').open('a', encoding='utf-8') as handle:
        child = subprocess.Popen([sys.executable, '-u', str(Path(__file__)), *arguments], cwd=ROOT,
                                 stdout=handle, stderr=subprocess.STDOUT)
        event('process_started', stage=name, child_pid=child.pid)
        require(child.wait() == 0, 'Architecture stage failed: ' + name)


def queue(resume):
    stop = threading.Event()
    thread = threading.Thread(target=monitor, args=(stop,), daemon=True)
    thread.start()
    try:
        with run_lock(STATE / 'queue'):
            if not (STATE / 'preflight.json').exists():
                execute('prepare', ['prepare'])
            for method in RUNS:
                if not (folder(method) / 'result.json').exists():
                    arguments = ['train', '--method', method]
                    if resume and (folder(method) / 'last.pt').exists():
                        arguments.append('--resume')
                    execute('train_' + method, arguments)
                if not (STATE / 'delivery' / method / 'summary.json').exists():
                    execute('deliver_' + method, ['deliver', '--method', method])
            status('completed', methods=list(RUNS), new_epochs=80, new_updates=14000,
                   competition_scores_unknown=True, GJ_SJ_LJ_started=False)
            event('architecture_queue_completed')
    finally:
        stop.set()
        thread.join(timeout=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('prepare', 'train', 'deliver', 'queue'))
    parser.add_argument('--method', choices=tuple(RUNS))
    parser.add_argument('--resume', action='store_true')
    arguments = parser.parse_args()
    STATE.mkdir(parents=True, exist_ok=True)
    try:
        if arguments.command == 'prepare':
            prepare()
        elif arguments.command == 'train':
            require(arguments.method in RUNS, 'Method required')
            train(arguments.method, arguments.resume)
        elif arguments.command == 'deliver':
            require(arguments.method in RUNS, 'Method required')
            deliver(arguments.method)
        else:
            queue(arguments.resume)
    except Exception as error:
        status('failed', command=arguments.command, method=arguments.method, error=repr(error), traceback=traceback.format_exc())
        bridge.append_json(STATE / 'failures.jsonl', bridge.load_json(STATE / 'status.json'))
        raise


if __name__ == '__main__':
    main()

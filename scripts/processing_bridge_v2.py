import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import copy
from datetime import datetime
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import numpy as np
from PIL import Image
from scipy.stats import spearmanr
import torch
from torch.utils.data import DataLoader

import full_image_v1 as full
import history_control_v1 as history
import updated_competition as current
from audit_competition_update import DATA, read_csv, require, save_json, write_csv
from canonical95 import run_lock
from checkpoint_retention_v1 import CheckpointRetention
from src import train as legacy
from src.data import RGB_MEAN, RGB_STD, collate_images, file_sha256, sample_rng, to_tensor
from src.models import build_model


STATE = ROOT / 'research/processing_bridge_v2_20261126'
PARENT = ROOT / 'runs/FI1R1_npr_full512_history_s17'
RUNS = {'R0': 'R0_full512_raw_s17', 'J0': 'J0_full512_JPEG_only_s17'}
EVALUATION_EPOCHS = (1, 3, 5, 10, 15, 20, 25, 30, 35, 40)
CONDITIONS = ('raw', 'JPEG75', 'JPEG85', 'resize_half_restore', 'resize_075_then_JPEG85_then_restore')
MAPPING = {'raw': 'raw', 'JPEG95': 'JPEG95', 'JPEG75': 'JPEG75', 'resize_half_restore': 'raw',
           'JPEG75_then_resize_half_restore': 'JPEG75', 'resize_half_then_JPEG75_then_restore': 'JPEG75',
           'resize_half_restore_then_JPEG75': 'JPEG75'}


def timestamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def append_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + '\n')


def status(phase, **values):
    record = {'phase': phase, 'at': timestamp(), 'pid': os.getpid(), **values}
    save_json(STATE / 'status.json', record)
    return record


def event(name, **values):
    record = {'event': name, 'at': timestamp(), **values}
    append_json(STATE / 'events.jsonl', record)
    print(json.dumps(record, ensure_ascii=False), flush=True)


def directory(variant):
    return ROOT / 'runs' / RUNS[variant]


def effective_condition(variant, original):
    require(variant in RUNS and original in MAPPING, 'Unknown variant or processing slot')
    return 'raw' if variant == 'R0' else MAPPING[original]


class BridgeImages(current.VersionedImages):
    def __init__(self, rows, variant):
        super().__init__(DATA, rows, 'native', 512, 17, True)
        self.variant = variant

    def __getitem__(self, key):
        index, epoch, batch_index, original = key
        condition = effective_condition(self.variant, original)
        image = history.history(self._image(index), condition)
        if sample_rng(17, epoch, index, 11).random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        require(image.size == (512, 512), 'Bridge changed native geometry')
        row = self.rows[index]
        return {'images': to_tensor(image).unsqueeze(0), 'label': int(row['label']),
                'image_id': row['image_id'], 'group_id': row['group_id'], 'small_image': False,
                'input_upsampled': False, 'condition': condition, 'original_condition': original}


def training_collate(items):
    result = collate_images(items)
    result['conditions'] = [item['condition'] for item in items]
    result['original_conditions'] = [item['original_condition'] for item in items]
    return result


def loader(dataset, batch_size=16, sampler=None):
    options = {'num_workers': 1, 'persistent_workers': True, 'prefetch_factor': 1,
               'pin_memory': True, 'generator': torch.Generator().manual_seed(10017)}
    if sampler is None:
        return DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=history.collate, **options)
    return DataLoader(dataset, batch_sampler=sampler, collate_fn=training_collate, **options)


@contextmanager
def inference_settings():
    random_state = legacy.rng_state()
    precision = (torch.get_float32_matmul_precision(), torch.backends.cuda.matmul.allow_tf32,
                 torch.backends.cudnn.allow_tf32)
    try:
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        yield
    finally:
        torch.set_float32_matmul_precision(precision[0])
        torch.backends.cuda.matmul.allow_tf32 = precision[1]
        torch.backends.cudnn.allow_tf32 = precision[2]
        legacy.restore_rng(random_state)


def normalization():
    return (torch.tensor(RGB_MEAN, device='cuda').reshape(1, 3, 1, 1),
            torch.tensor(RGB_STD, device='cuda').reshape(1, 3, 1, 1))


def predict(model, batches, forward_batch=16):
    model.eval()
    mean, std = normalization()
    records = []
    with inference_settings(), torch.inference_mode():
        for batch in batches:
            images = batch['images'].cuda(non_blocking=True)
            logits = torch.cat([model((images[start:start + forward_batch] - mean) / std).float().flatten()
                                for start in range(0, len(images), forward_batch)]).cpu().tolist()
            require(len(logits) == len(batch['image_ids']) and all(math.isfinite(value) for value in logits),
                    'Invalid single-image evaluation output')
            for index, logit in enumerate(logits):
                records.append({'image_id': batch['image_ids'][index], 'label': int(batch['labels'][index]),
                                'condition': batch['conditions'][index], 'logit': logit,
                                'probability': float(torch.sigmoid(torch.tensor(logit, dtype=torch.float64))),
                                'prediction': int(logit >= 0), 'view_count': 1})
    return records


def panels():
    development = current.read_split(current.MANIFEST, 'dev')
    by_id = {row['image_id']: row for row in development}
    identities = load_json(history.STATE / 'panels.json')['dev']
    selected = [by_id[identity] for identity in identities]
    require(len(selected) == 256 and Counter(int(row['label']) for row in selected) == {0: 128, 1: 128},
            'Frozen development panel differs')
    return development, selected


def dependencies():
    paths = [Path(__file__), current.MANIFEST, STATE / 'contract.json', ROOT / 'scripts/full_image_v1.py',
             ROOT / 'scripts/history_control_v1.py', ROOT / 'scripts/updated_competition.py',
             ROOT / 'scripts/checkpoint_retention_v1.py', history.STATE / 'panels.json']
    paths.extend(sorted((ROOT / 'src').rglob('*.py')))
    return {str(path.relative_to(ROOT)): file_sha256(path) for path in paths}


def configuration(variant):
    base = load_json(PARENT / 'config.json')
    return {**base, 'run_id': RUNS[variant], 'variant': variant, 'execution_stop_epoch': 40,
            'epochs': 150, 'processing_evaluation_epochs': list(EVALUATION_EPOCHS),
            'history_mixture': dict(Counter(effective_condition(variant, value) for value in history.QUOTA)),
            'original_history_slots_preserved': True, 'lr_multiplier_from_epoch31': 0.25,
            'selection_rule': 'Minimum boundary BCE at registered epochs, then dev1200 BCE, then earlier epoch',
            'source_and_dataset_hashes': dependencies()}


def digest(value):
    result = hashlib.sha256()
    for name, tensor in value.items():
        result.update(name.encode())
        result.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def train_step(model, optimizer, batch, rate):
    model.train()
    for group in optimizer.param_groups:
        group['lr'] = rate
    optimizer.zero_grad(set_to_none=True)
    mean, std = normalization()
    labels = batch['labels'].cuda(non_blocking=True)
    images = batch['images'].cuda(non_blocking=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        logits = model((images - mean) / std).flatten()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), labels)
    require(bool(torch.isfinite(loss)), 'Nonfinite loss')
    loss.backward()
    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
    optimizer.step()
    losses = torch.nn.functional.binary_cross_entropy_with_logits(logits.detach().float(), labels, reduction='none')
    return float(loss.detach()), float(gradient), logits.detach().float().cpu(), losses.cpu()


def prepare():
    STATE.mkdir(parents=True, exist_ok=True)
    proposal = load_json(STATE / 'proposal.json')
    require(proposal['seed'] == 17 and proposal['core_new_updates'] == 14000, 'Registered core scope changed')
    contract = {**proposal, 'authorization': 'User requested implementation on 2026-11-26',
                'status': 'authorized', 'conditional_run_auto_start': False}
    contract_path = STATE / 'contract.json'
    require(not contract_path.exists() or load_json(contract_path) == contract, 'Existing contract changed')
    save_json(contract_path, contract)
    parent_config = load_json(PARENT / 'config.json')
    for relative, expected in parent_config['source_and_dataset_hashes'].items():
        require(file_sha256(ROOT / relative) == expected, 'Frozen parent dependency differs: ' + relative)
    cache = load_json(current.STATE / 'rgb_cache.json')
    require(file_sha256(current.CACHE) == cache['cache_sha256'], 'RGB cache hash differs')
    records = current.read_split(current.MANIFEST, 'train')
    development, selected = panels()
    tests = read_csv(current.STATE / 'test_manifest.csv')
    require(not ({row['image_id'] for row in records} & {row['image_id'] for row in development}), 'Split ID overlap')
    require(not ({row['image_id'] for row in records} & {row['image_id'] for row in tests}), 'Test ID in training')
    expected_records = {row['epoch']: row for row in read_metrics(PARENT / 'metrics.jsonl')}
    sampler = history.HistorySampler(records, 32, 17)
    schedule_checks = []
    for epoch in range(40):
        sampler.epoch = epoch
        require(sampler.fingerprint() == expected_records[epoch + 1]['sample_order_sha256'], 'Original order differs')
        seen = []
        processing_digest = hashlib.sha256()
        for batch in sampler:
            seen.extend(key[0] for key in batch)
            for label in (0, 1):
                slots = [key[3] for key in batch if int(records[key[0]]['label']) == label]
                require(Counter(slots) == Counter(history.QUOTA), 'Original history quota differs')
                for variant in RUNS:
                    counts = Counter(effective_condition(variant, slot) for slot in slots)
                    require(counts == ({'raw': 16} if variant == 'R0' else {'raw': 6, 'JPEG95': 2, 'JPEG75': 8}),
                            'Effective processing quota differs')
            processing_digest.update(json.dumps(batch).encode())
        require(len(seen) == len(set(seen)) == 5600, 'Exposure count differs')
        schedule_checks.append({'epoch': epoch + 1, 'original_order_sha256': sampler.fingerprint(),
                                'original_slots_sha256': processing_digest.hexdigest()})
    save_json(STATE / 'schedule_checks.json', schedule_checks)
    results = []
    for variant in RUNS:
        config = configuration(variant)
        config_path = STATE / f'configuration_{variant}.json'
        require(not config_path.exists() or load_json(config_path) == config, 'Prepared configuration differs')
        save_json(config_path, config)
        current.setup()
        model = build_model('npr').cuda()
        initial_hash = legacy.state_hash(model)
        require(initial_hash == load_json(PARENT / 'environment.json')['initial_weights_sha256'], 'Initialization differs')
        sampler.epoch = 0
        keys = list(iter(sampler))[:2]
        dataset = BridgeImages(records, variant)
        batches = [training_collate([dataset[key] for key in batch]) for batch in keys]
        first_checks = []
        for key, observed in zip(keys[0], batches[0]['images']):
            image = dataset._image(key[0])
            condition = effective_condition(variant, key[3])
            expected = history.history(image, condition)
            if sample_rng(17, key[1], key[0], 11).random() < 0.5:
                expected = expected.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            require(torch.equal(observed, to_tensor(expected)), 'Unexpected pixel processing or flip')
            first_checks.append({'image_id': records[key[0]]['image_id'], 'original_slot': key[3],
                                 'effective': condition, 'JPEG_count': int(condition.startswith('JPEG')),
                                 'resize_count': 0, 'shape': list(observed.shape)})
        loaded = next(iter(loader(BridgeImages(records, variant), sampler=[keys[0]])))
        require(torch.equal(loaded['images'], batches[0]['images']) and loaded['image_ids'] == batches[0]['image_ids'],
                'Worker loader changed pixels or order')
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        torch.cuda.reset_peak_memory_stats()
        first = train_step(model, optimizer, batches[0], legacy.learning_rate(config, 0, 26250, 875))
        require(first[1] > 0, 'No first-batch gradient')
        saved = {'model': copy.deepcopy(model.state_dict()), 'optimizer': copy.deepcopy(optimizer.state_dict()),
                 'rng': legacy.rng_state()}
        second = train_step(model, optimizer, batches[1], legacy.learning_rate(config, 1, 26250, 875))
        expected_hash = legacy.state_hash(model)
        model.load_state_dict(saved['model'])
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        optimizer.load_state_dict(saved['optimizer'])
        legacy.restore_rng(saved['rng'])
        replay = train_step(model, optimizer, batches[1], legacy.learning_rate(config, 1, 26250, 875))
        require(replay[:2] == second[:2] and legacy.state_hash(model) == expected_hash, 'Next-update resume differs')
        probe = loader(full.FullEvaluation([(row, 'raw') for row in selected[:8]]), batch_size=8)
        rng_before = legacy.rng_state()['torch'].clone()
        predictions = predict(model, probe)
        repeated = predict(model, probe, forward_batch=4)
        difference = max(abs(first_row['logit'] - second_row['logit']) for first_row, second_row in zip(predictions, repeated))
        require(difference <= 1e-4 and torch.equal(rng_before, legacy.rng_state()['torch']), 'Evaluation replay/RNG differs')
        result = {'variant': variant, 'passed': True, 'initial_weights_sha256': initial_hash,
                  'first_loss': first[0], 'first_gradient': first[1], 'resume_next_update_identical': True,
                  'FP32_batch_replay_max_difference': difference, 'evaluation_restores_training_RNG': True,
                  'peak_gpu_gib': torch.cuda.max_memory_allocated() / 1024 ** 3, 'input_checks': first_checks,
                  'preflight_updates_not_formal_training': 3, 'configuration_sha256': file_sha256(config_path)}
        results.append(result)
        del model, optimizer, dataset, batches, loaded, probe
        gc.collect()
        torch.cuda.empty_cache()
    save_json(STATE / 'preflight.json', {'passed': True, 'variants': results, 'no_test_training': True,
              'cache_hash_verified': True, 'all40_epoch_orders_and_quotas_verified': True})
    status('prepared', variants=list(RUNS), new_formal_updates=0)
    event('preflight_passed', variants=list(RUNS))


def read_metrics(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def state_cpu(model):
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def summarize_diagnostics(raw, processed):
    return history.summarize(raw + processed)


def train(variant, resume):
    checked = load_json(STATE / 'preflight.json')
    require(checked['passed'], 'Preflight required')
    config = load_json(STATE / f'configuration_{variant}.json')
    require(config == configuration(variant), 'Frozen configuration or dependency changed')
    folder = directory(variant)
    folder.mkdir(parents=True, exist_ok=True)
    require(not (folder / 'result.json').exists(), 'Completed run already exists')
    require(resume or not (folder / 'config.json').exists(), 'Existing run requires explicit resume')
    current.setup()
    model = build_model('npr').cuda()
    require(legacy.state_hash(model) == load_json(PARENT / 'environment.json')['initial_weights_sha256'], 'Initialization mismatch')
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    records = current.read_split(current.MANIFEST, 'train')
    development, selected = panels()
    panel_ids = {row['image_id'] for row in selected}
    sampler = history.HistorySampler(records, 32, 17)
    training_loader = loader(BridgeImages(records, variant), sampler=sampler)
    development_loader = loader(full.FullEvaluation([(row, 'raw') for row in development]))
    processing_loader = loader(full.FullEvaluation([(row, condition) for condition in CONDITIONS[1:] for row in selected]))
    initial_bn = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items() if 'running_' in name}
    best_native, best_boundary = None, None
    start_epoch, global_step, wall_offset = 0, 0, 0.0
    retention = CheckpointRetention(folder / 'checkpoints', legacy.atomic_checkpoint, every=5)
    config_sha = file_sha256(STATE / f'configuration_{variant}.json')
    if resume:
        saved = torch.load(folder / 'last.pt', map_location='cpu', weights_only=False)
        require(saved['configuration_sha256'] == config_sha, 'Resume config mismatch')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        legacy.restore_rng(saved['rng'])
        training_loader.generator.set_state(saved['loader_rng'])
        start_epoch, global_step = saved['epoch'], saved['global_step']
        wall_offset = saved['wall_seconds']
        best_native, best_boundary = saved['best_native'], saved['best_boundary']
        if (retention.directory / 'retention.json').exists():
            retained = load_json(retention.directory / 'retention.json')
            require(all(row['epoch'] <= start_epoch for row in retained['snapshots']), 'Snapshot ahead of durable resume')
            retention.snapshots, retention.best = retained['snapshots'], retained['global_best']
        old_records = read_metrics(folder / 'metrics.jsonl') if (folder / 'metrics.jsonl').exists() else []
        require(all(row['epoch'] <= start_epoch for row in old_records), 'Metrics ahead of durable resume')
    else:
        save_json(folder / 'config.json', config)
        save_json(folder / 'environment.json', {'python': sys.version, 'torch': torch.__version__,
                  'gpu': torch.cuda.get_device_name(0), 'initial_weights_sha256': legacy.state_hash(model),
                  'parameters': sum(value.numel() for value in model.parameters()), 'pretrained': False,
                  'split_sha256': file_sha256(current.MANIFEST), 'configuration_sha256': config_sha})
    previous_predictions = read_csv(folder / f'dev/epoch{start_epoch:03d}.csv') if start_epoch else None
    previous_bn = initial_bn if not start_epoch else {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items() if 'running_' in name}
    started = time.monotonic()
    last_heartbeat = 0.0
    with run_lock(folder):
        for epoch in range(start_epoch, 40):
            sampler.epoch = epoch
            epoch_start = time.monotonic()
            model.train()
            totals = {'loss': 0.0, 'correct': 0, 'images': 0, 'gradient_sum': 0.0, 'gradient_max': 0.0}
            slots = defaultdict(lambda: {'images': 0, 'loss_sum': 0.0, 'correct': 0})
            exposure_ids = []
            torch.cuda.reset_peak_memory_stats()
            for batch_index, batch in enumerate(training_loader):
                rate = legacy.learning_rate(config, global_step, 26250, 875) * (0.25 if epoch >= 30 else 1.0)
                loss, gradient, logits, losses = train_step(model, optimizer, batch, rate)
                labels = batch['labels']
                correct = (logits >= 0) == (labels >= 0.5)
                totals['loss'] += loss * len(labels)
                totals['images'] += len(labels)
                totals['correct'] += int(correct.sum())
                totals['gradient_sum'] += gradient
                totals['gradient_max'] = max(totals['gradient_max'], gradient)
                exposure_ids.extend(batch['image_ids'])
                for index, (label, original) in enumerate(zip(labels.tolist(), batch['original_conditions'])):
                    entry = slots[f'label{int(label)}:{original}']
                    entry['images'] += 1
                    entry['loss_sum'] += float(losses[index])
                    entry['correct'] += int(correct[index])
                global_step += 1
                if time.monotonic() - last_heartbeat >= 60:
                    save_json(folder / 'status.json', {'phase': 'train', 'epoch': epoch + 1, 'batch': batch_index + 1,
                              'batches': 175, 'at': timestamp(), 'loss': loss, 'gradient_norm': gradient})
                    status('training', variant=variant, epoch=epoch + 1, batch=batch_index + 1, global_step=global_step)
                    last_heartbeat = time.monotonic()
                if epoch == 0 and batch_index == 0:
                    save_json(folder / 'first_batch_review.json', {'passed': True, 'loss': loss, 'gradient': gradient,
                              'finite': True, 'originals': 32, 'class_counts': dict(Counter(labels.tolist())),
                              'effective_conditions': dict(Counter(batch['conditions'])), 'image_ids': batch['image_ids']})
            require(totals['images'] == len(set(exposure_ids)) == 5600 and global_step == (epoch + 1) * 175,
                    'Epoch exposure or optimizer count differs')
            status('validation', variant=variant, epoch=epoch + 1)
            raw = predict(model, development_loader)
            require([row['image_id'] for row in raw] == [row['image_id'] for row in development], 'Development ID order differs')
            write_csv(folder / f'dev/epoch{epoch + 1:03d}.csv', raw)
            raw_metrics = history.metrics(raw)
            panel_raw = [row for row in raw if row['image_id'] in panel_ids]
            processed = predict(model, processing_loader) if epoch + 1 in EVALUATION_EPOCHS else []
            diagnostic = summarize_diagnostics(panel_raw, processed)
            if processed:
                write_csv(folder / f'diagnostics/epoch{epoch + 1:03d}.csv', panel_raw + processed)
            boundary_key = None
            if processed:
                boundary_key = (float(np.mean([diagnostic[name]['bce'] for name in history.BOUNDARIES])),
                                raw_metrics['bce'], epoch + 1)
            volatility = {}
            if previous_predictions:
                require([row['image_id'] for row in previous_predictions] == [row['image_id'] for row in raw], 'Adjacent IDs differ')
                before = np.asarray([float(row['logit']) for row in previous_predictions])
                after = np.asarray([row['logit'] for row in raw])
                labels = np.asarray([row['label'] for row in raw])
                volatility = {'flips': int(np.sum((before >= 0) != (after >= 0))),
                              'spearman': float(spearmanr(before, after).statistic),
                              'common_logit_change': float(np.mean([np.mean((after - before)[labels == label]) for label in (0, 1)]))}
            bn = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items() if 'running_' in name}
            bn_change = {kind: math.sqrt(sum(float(((value.float() - previous_bn[name].float()) ** 2).sum())
                                              for name, value in bn.items() if kind in name))
                         for kind in ('running_mean', 'running_var')}
            record = {'epoch': epoch + 1, 'run_id': RUNS[variant], 'global_step': global_step,
                      'at': timestamp(), 'train_bce': totals['loss'] / 5600,
                      'train_accuracy': totals['correct'] / 5600, 'train_images': 5600, 'dev': raw_metrics,
                      'conditions': diagnostic, 'boundary_bce': boundary_key[0] if boundary_key else None,
                      'learning_rate': rate, 'gradient_norm_mean': totals['gradient_sum'] / 175,
                      'gradient_norm_max': totals['gradient_max'], 'BN_running_change_l2': bn_change,
                      'adjacent_dev1200': volatility, 'sample_order_sha256': sampler.fingerprint(),
                      'epoch_seconds': time.monotonic() - epoch_start,
                      'wall_seconds': wall_offset + time.monotonic() - started,
                      'peak_gpu_gib': torch.cuda.max_memory_allocated() / 1024 ** 3,
                      'training_slots': dict(slots)}
            payload = {'model': state_cpu(model), 'epoch': epoch + 1, 'global_step': global_step,
                       'record': record, 'config': config, 'configuration_sha256': config_sha}
            if epoch + 1 in (1, 3):
                legacy.atomic_checkpoint(folder / f'checkpoints/epoch{epoch + 1:03d}.pt', payload)
            retention.record(epoch + 1, payload, {'native_bce': raw_metrics['bce']})
            native_key = (raw_metrics['bce'], epoch + 1)
            if best_native is None or native_key < tuple(best_native['key']):
                best_native = {'epoch': epoch + 1, 'key': list(native_key)}
            if boundary_key and (best_boundary is None or boundary_key < tuple(best_boundary['key'])):
                best_boundary = {'epoch': epoch + 1, 'key': list(boundary_key)}
                legacy.atomic_checkpoint(folder / 'checkpoints/best_boundary_bce.pt', payload)
            saved = {**payload, 'optimizer': optimizer.state_dict(), 'scaler': {}, 'rng': legacy.rng_state(),
                     'loader_rng': training_loader.generator.get_state(), 'wall_seconds': record['wall_seconds'],
                     'best_native': best_native, 'best_boundary': best_boundary}
            legacy.atomic_checkpoint(folder / 'last.pt', saved)
            append_json(folder / 'metrics.jsonl', record)
            save_json(folder / 'selection.json', {'best_native': best_native, 'best_boundary': best_boundary,
                      'fixed_epoch': 20, 'test_not_read_for_selection': True})
            save_json(folder / 'status.json', {'phase': 'epoch_complete', 'epoch': epoch + 1, 'at': timestamp(),
                      'dev': raw_metrics, 'boundary_bce': record['boundary_bce'], 'best_boundary': best_boundary})
            event('epoch_complete', variant=variant, epoch=epoch + 1, raw_accuracy=raw_metrics['accuracy'],
                  boundary_bce=record['boundary_bce'], seconds=record['epoch_seconds'])
            if epoch == 0:
                require(all(bool(torch.isfinite(value).all()) for value in payload['model'].values()), 'Nonfinite first weights')
                save_json(folder / 'first_epoch_review.json', {'passed': True, 'originals': 5600,
                          'updates': global_step, 'dev_images': len(raw), 'processed_images': len(processed),
                          'all_single_view': True, 'finite_weights': True})
            previous_predictions, previous_bn = raw, bn
    result = {'state': 'completed', 'variant': variant, 'epochs': 40, 'global_step': global_step,
              'at': timestamp(), 'best_native': best_native, 'best_boundary': best_boundary,
              'configuration_sha256': config_sha, 'training_seconds_including_evaluation': wall_offset + time.monotonic() - started,
              'test_inference_performed': False, 'competition_accuracy': None}
    save_json(folder / 'result.json', result)
    event('training_completed', **result)


def deliver(variant):
    folder = directory(variant)
    require(load_json(folder / 'result.json')['global_step'] == 7000, 'Training budget incomplete')
    selection = load_json(folder / 'selection.json')
    development, selected = panels()
    requests = [(row, 'raw') for row in development] + [(row, condition) for condition in CONDITIONS[1:] for row in selected]
    sources = [('primary', folder / 'checkpoints/best_boundary_bce.pt'), ('fixed020', folder / 'checkpoints/epoch020.pt')]
    frozen = []
    seen = {}
    for role, source in sources:
        checkpoint = torch.load(source, map_location='cpu', weights_only=False)
        model_hash = digest(checkpoint['model'])
        frozen.append({'role': role, 'epoch': checkpoint['epoch'], 'checkpoint': str(source.relative_to(ROOT)),
                       'checkpoint_sha256': file_sha256(source), 'model_state_sha256': model_hash,
                       'duplicate_of': seen.get(model_hash), 'threshold': 0.5})
        seen.setdefault(model_hash, role)
    output = STATE / 'delivery' / variant
    output.mkdir(parents=True, exist_ok=True)
    freeze_path = output / 'freeze_before_test.json'
    freeze = {'variant': variant, 'selection': selection, 'checkpoints': frozen, 'strict_FP32': True,
              'inference': 'Native512 full image; one view; threshold0.5', 'test_ratio_used_for_selection': False}
    require(not freeze_path.exists() or load_json(freeze_path) == freeze, 'Frozen delivery selection differs')
    save_json(freeze_path, freeze)
    current.setup()
    summaries = []
    tests = read_csv(current.STATE / 'test_manifest.csv')
    template = read_csv(DATA / 'sample_submission.csv')
    test_loader = loader(full.FullTest(tests))
    for candidate in frozen:
        if candidate['duplicate_of']:
            continue
        candidate_dir = output / candidate['role']
        receipt_path = candidate_dir / 'verification.json'
        if receipt_path.exists():
            receipt = load_json(receipt_path)
            require(file_sha256(ROOT / receipt['submission']) == receipt['submission_sha256'], 'Existing submission changed')
            summaries.append(receipt)
            continue
        status('delivery', variant=variant, role=candidate['role'], epoch=candidate['epoch'])
        checkpoint = torch.load(ROOT / candidate['checkpoint'], map_location='cpu', weights_only=False)
        model = build_model('npr').cuda()
        model.load_state_dict(checkpoint['model'])
        evaluated = predict(model, loader(full.FullEvaluation(requests)))
        raw = [row for row in evaluated if row['condition'] == 'raw']
        require([row['image_id'] for row in raw] == [row['image_id'] for row in development], 'Delivery dev IDs differ')
        recorded = read_csv(folder / f'dev/epoch{candidate["epoch"]:03d}.csv')
        difference = max(abs(row['logit'] - float(old['logit'])) for row, old in zip(raw, recorded))
        replay = predict(model, loader(full.FullEvaluation([(row, 'raw') for row in selected])), forward_batch=8)
        by_id = {row['image_id']: row for row in raw}
        batch_difference = max(abs(row['logit'] - by_id[row['image_id']]['logit']) for row in replay)
        require(max(difference, batch_difference) <= 1e-4, 'Independent development replay differs')
        require([row['prediction'] for row in raw] == [int(row['prediction']) for row in recorded], 'Replayed labels differ')
        predictions = predict(model, test_loader)
        require(len(predictions) == len({row['image_id'] for row in predictions}) == 1000, 'Test count or uniqueness differs')
        require([row['image_id'] for row in predictions] == [row['image_id'] for row in template], 'Official submission order differs')
        write_csv(candidate_dir / 'development_predictions.csv', evaluated)
        write_csv(candidate_dir / 'test_predictions.csv', predictions)
        submission = candidate_dir / f'submission_{variant}_{candidate["role"]}_epoch{candidate["epoch"]:03d}_s17.csv'
        write_csv(submission, [{'image_id': row['image_id'], 'label': row['prediction']} for row in predictions])
        exported = read_csv(submission)
        require(list(exported[0]) == ['image_id', 'label'] and all(row['label'] in {'0', '1'} for row in exported), 'Invalid submission schema')
        panel_ids = {row['image_id'] for row in selected}
        receipt = {**candidate, 'variant': variant, 'submission': str(submission.relative_to(ROOT)),
                   'submission_sha256': file_sha256(submission), 'rows': 1000,
                   'prediction_counts': dict(Counter(str(row['prediction']) for row in predictions)),
                   'native_dev': history.metrics(raw),
                   'processing_panel': history.summarize([row for row in evaluated if row['image_id'] in panel_ids]),
                   'source_groups': history.grouped_metrics(raw, development),
                   'dev_replay_max_difference': difference, 'dev_batch_replay_max_difference': batch_difference,
                   'competition_accuracy': None, 'automatic_upload': False}
        save_json(receipt_path, receipt)
        summaries.append(receipt)
        del model, checkpoint
        gc.collect()
        torch.cuda.empty_cache()
    save_json(output / 'summary.json', {'candidates': summaries, 'freeze': freeze, 'competition_accuracy': None})
    event('delivery_completed', variant=variant, files=len(summaries))


def monitor(stop):
    while not stop.wait(1200):
        try:
            gpu = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader'],
                                 capture_output=True, text=True, timeout=10).stdout.strip()
            append_json(STATE / 'monitor_20min.jsonl', {'at': timestamp(), 'status': load_json(STATE / 'status.json'), 'GPU': gpu})
        except Exception as error:
            append_json(STATE / 'monitor_errors.jsonl', {'at': timestamp(), 'error': repr(error)})


def queue(resume):
    stop = threading.Event()
    thread = threading.Thread(target=monitor, args=(stop,), daemon=True)
    thread.start()
    try:
        with run_lock(STATE / 'queue'):
            if not (STATE / 'preflight.json').exists():
                execute('prepare', ['prepare'])
            for variant in RUNS:
                folder = directory(variant)
                if not (folder / 'result.json').exists():
                    arguments = ['train', '--variant', variant]
                    if resume and (folder / 'last.pt').exists():
                        arguments.append('--resume')
                    execute('train_' + variant, arguments)
                if not (STATE / 'delivery' / variant / 'summary.json').exists():
                    execute('deliver_' + variant, ['deliver', '--variant', variant])
            status('core_completed', new_training_runs=2, new_epochs=80, new_updates=14000,
                   conditional_run_started=False, competition_feedback_pending=True)
            event('core_completed', conditional_run_started=False)
    finally:
        stop.set()
        thread.join(timeout=2)


def execute(name, arguments):
    status('starting_' + name)
    with (STATE / f'console_{name}.log').open('a', encoding='utf-8') as handle:
        process = subprocess.Popen([sys.executable, '-u', str(Path(__file__)), *arguments], cwd=ROOT,
                                   stdout=handle, stderr=subprocess.STDOUT)
        event('process_started', stage=name, child_pid=process.pid)
        code = process.wait()
        require(code == 0, f'{name} failed with exit {code}; inspect console_{name}.log')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('prepare', 'train', 'deliver', 'queue'))
    parser.add_argument('--variant', choices=tuple(RUNS))
    parser.add_argument('--resume', action='store_true')
    arguments = parser.parse_args()
    STATE.mkdir(parents=True, exist_ok=True)
    try:
        if arguments.command == 'prepare':
            prepare()
        elif arguments.command == 'train':
            require(arguments.variant in RUNS, 'Training variant required')
            train(arguments.variant, arguments.resume)
        elif arguments.command == 'deliver':
            require(arguments.variant in RUNS, 'Delivery variant required')
            deliver(arguments.variant)
        else:
            queue(arguments.resume)
    except Exception as error:
        record = status('failed', command=arguments.command, variant=arguments.variant,
                        error=repr(error), traceback=traceback.format_exc())
        append_json(STATE / 'failures.jsonl', record)
        raise


if __name__ == '__main__':
    main()

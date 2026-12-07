import argparse
from collections import Counter
import copy
import gc
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import numpy as np
from PIL import Image
import torch
from torch.nn import functional
from torchvision import transforms
from torchvision.transforms import functional as vision

import optimization_v4 as shared
from methods_v5_models import MethodDetector, VARIANTS, author_augment, normalized
from audit_competition_update import DATA, read_csv, require
from canonical95 import run_lock
from src.data import file_sha256, sample_rng, to_tensor

bridge = shared.bridge
STATE = ROOT / 'research/methods_v5_20261127'
RUNS = {variant: ROOT / f'runs/MV5_{variant}_s17' for variant in VARIANTS}
PANEL_EPOCHS = (1, 3, 5, 10, 15, 20, 25, 30, 34, 35, 40)
table = shared.table


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f'.writing.{os.getpid()}.{threading.get_ident()}')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    for attempt in range(40):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(0.05)


def event(name, **values):
    record = {'event': name, 'at': bridge.timestamp(), **values}
    bridge.append_json(STATE / 'events.jsonl', record)
    print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)


def status(phase, **values):
    save_json(STATE / 'status.json', {'phase': phase, 'at': bridge.timestamp(), 'pid': os.getpid(), **values})


def dependencies():
    files = [Path(__file__), ROOT / 'scripts/methods_v5_models.py', ROOT / 'scripts/methods_v5_report.py',
             STATE / '完整实验方案.md', ROOT / 'scripts/optimization_v4.py', ROOT / 'scripts/next_round_v3.py',
             ROOT / 'scripts/processing_bridge_v2.py', ROOT / 'scripts/history_control_v1.py',
             ROOT / 'scripts/full_image_v1.py', ROOT / 'scripts/updated_competition.py', bridge.current.MANIFEST]
    files += list((ROOT / 'src').rglob('*.py'))
    return {str(path.relative_to(ROOT)): file_sha256(path) for path in files}


class TrainingImages(shared.TrainingImages):
    def __init__(self, rows, variant):
        super().__init__(rows)
        self.variant = variant

    def __getitem__(self, key):
        if self.variant != 'W1':
            result = super().__getitem__(key)
            result['author_augmentation'] = None
            return result
        index, epoch, batch_index, original, scale, reference = key
        require(scale == 512 and reference == 0, 'Unexpected geometry/reference')
        image = bridge.history.history(self._image(index), bridge.effective_condition('J0', original))
        flipped = sample_rng(17, epoch, index, 11).random() < 0.5
        if flipped:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        row = self.rows[index]
        tensor, augmentation = author_augment(image, row['image_id'], epoch * 175 + batch_index)
        condition = bridge.effective_condition('J0', original)
        return {'images': tensor.unsqueeze(0), 'label': int(row['label']), 'image_id': row['image_id'],
                'group_id': row['group_id'], 'small_image': False, 'input_upsampled': False,
                'condition': condition, 'original': original, 'scale': 512, 'reference': 0,
                'resize_count': 0, 'jpeg_count': int(condition != 'raw'), 'flipped': bool(flipped),
                'author_augmentation': augmentation}


def collate(items):
    batch = shared.training_collate(items)
    batch['author_augmentation'] = [item['author_augmentation'] for item in items]
    return batch


def train_step(model, optimizer, batch, rate, global_step):
    model.train()
    for group in optimizer.param_groups:
        group['lr'] = rate
    optimizer.zero_grad(set_to_none=True)
    images, labels = batch['images'].cuda(non_blocking=True), batch['labels'].cuda(non_blocking=True)
    outputs, total = [], 0.0
    for start in range(0, len(labels), 8):
        model.context(batch['image_ids'][start:start + 8], global_step)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(normalized(images[start:start + 8])).flatten()
            loss = functional.binary_cross_entropy_with_logits(logits.float(), labels[start:start + 8], reduction='sum') / len(labels)
        require(bool(torch.isfinite(loss)), 'Nonfinite loss')
        loss.backward()
        total += float(loss.detach())
        outputs.append(logits.detach().float().cpu())
    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
    optimizer.step()
    return total, float(gradient), torch.cat(outputs)


def predict(model, batches, forward_batch=16, capture=False):
    model.eval()
    model.capture = capture
    rows = []
    with bridge.inference_settings(), torch.inference_mode():
        for batch in batches:
            images = batch['images'].cuda(non_blocking=True)
            require(len(images) == len(batch['image_ids']), 'Expected one full image per owner')
            values = []
            diagnostics = []
            for start in range(0, len(images), forward_batch):
                identities = batch['image_ids'][start:start + forward_batch]
                model.context(identities)
                values.extend(model(normalized(images[start:start + forward_batch])).flatten().float().cpu().tolist())
                if capture:
                    diagnostics.append({'image_ids': identities, 'condition': batch.get('conditions', ['raw'])[start],
                                        'diagnostic': copy.deepcopy(model.last_diagnostic)})
            for index, logit in enumerate(values):
                require(math.isfinite(logit), 'Nonfinite inference')
                rows.append({'image_id': batch['image_ids'][index], 'label': int(batch['labels'][index]),
                             'condition': batch.get('conditions', ['raw'] * len(values))[index],
                             'logit': logit, 'probability': float(torch.sigmoid(torch.tensor(logit, dtype=torch.float64))),
                             'prediction': int(logit >= 0), 'view_count': 1})
            if capture:
                model.last_captured_batches.extend(diagnostics)
    model.capture = False
    return rows


def preflight():
    STATE.mkdir(parents=True, exist_ok=True)
    require(not any((folder / 'config.json').exists() for folder in RUNS.values()), 'Formal trajectories already exist')
    bridge.current.setup()
    fit = bridge.current.read_split(bridge.current.MANIFEST, 'train')
    dev, panel = bridge.panels()
    tests = read_csv(bridge.current.STATE / 'test_manifest.csv')
    audit = [row for row in read_csv(bridge.current.MANIFEST) if row['split'] == 'audit']
    require([len(fit), len(dev), len(audit), len(tests)] == [5600, 1200, 1200, 1000], 'Split counts differ')
    roles = [{row['image_id'] for row in rows} for rows in (fit, dev, audit, tests)]
    require(all(not left.intersection(right) for position, left in enumerate(roles) for right in roles[position + 1:]), 'ID leakage')
    groups = {}
    for row in fit + dev + audit:
        require(groups.setdefault(row['group_id'], row['split']) == row['split'], 'Group leakage')
    cache = bridge.load_json(bridge.current.STATE / 'rgb_cache.json')
    require(file_sha256(bridge.current.CACHE) == cache['cache_sha256'], 'RGB cache changed')
    require(shutil.disk_usage(ROOT).free > 8 * 1024 ** 3, 'Insufficient disk space')
    sampler = shared.PlannedSampler(fit, 'E0')
    baseline_records = {row['epoch']: row for row in bridge.read_metrics(shared.INCUMBENT / 'metrics.jsonl')}
    for epoch in range(40):
        sampler.epoch = epoch
        require(sampler.fingerprint() == baseline_records[epoch + 1]['sample_order_sha256'], 'Original order changed')
        for batch in sampler:
            for label in (0, 1):
                counts = Counter(bridge.effective_condition('J0', key[3]) for key in batch if int(fit[key[0]]['label']) == label)
                require(counts == {'raw': 6, 'JPEG95': 2, 'JPEG75': 8}, 'JPEG quota differs')
    sampler.epoch = 0
    keys = next(iter(sampler))
    base_dataset = TrainingImages(fit, 'T0')
    batch = collate([base_dataset[key] for key in keys])
    probe = normalized(batch['images'][:2].cuda())
    identities = batch['image_ids'][:2]
    bridge.current.setup()
    original = shared.PhaseNPR().cuda().eval()
    original_state = original.state_dict()
    checks, initial_hashes, update_count = [], {}, 0
    for variant in VARIANTS:
        bridge.current.setup()
        model = MethodDetector(variant).cuda()
        model.context(identities)
        require(all(torch.equal(model.state_dict()[name], value) for name, value in original_state.items()), 'Common initialization changed')
        initial_hashes[variant] = bridge.legacy.state_hash(model)
        model.eval()
        with bridge.inference_settings(), torch.no_grad():
            features = model.detail_map(probe)
            require(features.shape == (2, 512, 64, 64), 'Unexpected feature geometry')
            if variant.startswith('C'):
                require(torch.equal(model(probe), original(probe)), 'Zero content path is not identity')
            if variant.startswith('T'):
                regions = functional.adaptive_avg_pool2d(features, 4).flatten(2).transpose(1, 2)
                require(torch.allclose(regions.mean(1), model.avgpool(features).flatten(1), atol=2e-6, rtol=1e-6), 'Regional mean differs from GAP')
                scores = model.texture_scores(probe)
                low, high = model.groups(scores)
                require(all(len(set(row)) == 8 for row in torch.cat((low, high), 1).tolist()), 'Duplicate selected regions')
                if variant in ('T1', 'T2'):
                    model.capture = True
                    model(probe)
                    require(max(abs(value) for value in model.last_diagnostic['relation_logits']) == 0, 'Relation zero initialization failed')
                    model.capture = False
            if variant.startswith('W'):
                reference = transforms.Resize([512, 512])(model.wavelet(probe.float())[1][0][:, :, 2])
                actual = functional.interpolate(model.wavelet(probe.float())[1][0][:, :, 2], (512, 512), mode='bilinear', align_corners=False, antialias=True)
                require(torch.equal(reference, actual), 'SAFE Resize fidelity differs')
            before = model(probe).detach()
            again = model(probe).detach()
            require(torch.equal(before, again), 'Fixed-weight inference not deterministic')
        optimizer = shared.frozen.optimizer_for(model)
        first = train_step(model, optimizer, batch, 1e-5, 0)
        update_count += 1
        saved = {'model': bridge.state_cpu(model), 'optimizer': copy.deepcopy(optimizer.state_dict()), 'rng': bridge.legacy.rng_state()}
        second = train_step(model, optimizer, batch, 1e-5, 1)
        update_count += 1
        expected = bridge.legacy.state_hash(model)
        if variant.startswith('C'):
            require(all(parameter.grad is not None and bool(torch.isfinite(parameter.grad).all()) for parameter in model.content_encoder.parameters()), 'Content gradient missing')
            require(sum(float(parameter.grad.abs().sum()) for parameter in model.content_encoder.parameters()) > 0, 'Content gradient remains zero after projection update')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        bridge.legacy.restore_rng(saved['rng'])
        replay = train_step(model, optimizer, batch, 1e-5, 1)
        update_count += 1
        require(bridge.legacy.state_hash(model) == expected and second[:2] == replay[:2] and torch.equal(second[2], replay[2]), 'Next-update recovery differs')
        checks.append({'variant': variant, 'passed': True, 'parameters': sum(parameter.numel() for parameter in model.parameters()),
                       'first_loss': first[0], 'initial_weights_sha256': initial_hashes[variant]})
        save_json(STATE / 'preflight_progress.json', {'checked': checks, 'preflight_updates': update_count})
        del model, optimizer, saved
        gc.collect()
        torch.cuda.empty_cache()
    require(initial_hashes['W0'] == initial_hashes['W1'] and initial_hashes['T1'] == initial_hashes['T2'], 'Matched new initialization differs')
    require(len({initial_hashes[variant] for variant in ('C0', 'C1', 'C2', 'C3')}) == 1, 'Content initial states differ')
    augmented = TrainingImages(fit, 'W1')[keys[0]]
    repeated = TrainingImages(fit, 'W1')[keys[0]]
    require(torch.equal(augmented['images'], repeated['images']) and augmented['author_augmentation'] == repeated['author_augmentation'], 'W1 augmentation not replayable')
    del original, original_state, probe, batch
    gc.collect()
    torch.cuda.empty_cache()
    sources = dependencies()
    contract = {'version': 'methods_v5_execution_v1', 'authorized': True,
                'authorization': 'User: 实施（训练每20分钟监测一次）', 'at': bridge.timestamp(),
                'incumbent': {'model': 'GJ34', 'reported_accuracy': 0.759}, 'variants': list(VARIANTS),
                'seed': 17, 'epochs_each': 40, 'formal_updates_each': 7000, 'formal_updates_total': 63000,
                'preflight_updates': update_count, 'monitor_every_seconds': 1200, 'monitor_every_epochs': None,
                'threshold': 0.5, 'automatic_upload': False, 'test_training': False, 'source_hashes': sources,
                'data_manifest_sha256': file_sha256(bridge.current.MANIFEST),
                'sample_submission_sha256': file_sha256(DATA / 'sample_submission.csv'),
                'DWT': {'package': 'pytorch_wavelets1.3.0', 'wave': 'bior1.3', 'mode': 'symmetric',
                        'subband_index': 2, 'restore': {'size': 512, 'mode': 'bilinear', 'align_corners': False, 'antialias': True}}}
    save_json(STATE / 'contract.json', contract)
    save_json(STATE / 'preflight.json', {'passed': True, 'checks': checks, 'initial_hashes': initial_hashes,
                                        'preflight_updates': update_count, 'matched_order_epochs': 40,
                                        'ID_group_isolation': True, 'cache_hash_verified': True})
    event('preflight_passed', checked_variants=len(checks), preflight_updates=update_count)


def configuration(variant):
    contract = bridge.load_json(STATE / 'contract.json')
    current_sources = dependencies()
    repair_path = STATE / 'runtime_repair_20261128.json'
    expected_sources = bridge.load_json(repair_path)['repaired_source_hashes'] if repair_path.exists() else contract['source_hashes']
    require(expected_sources == current_sources, 'Frozen implementation/protocol changed')
    parent = bridge.load_json(shared.INCUMBENT / 'config.json')
    return {**parent, 'run_id': RUNS[variant].name, 'variant': variant, 'execution_stop_epoch': 40,
            'source_and_dataset_hashes': contract['source_hashes'], 'monitor_every_seconds': 1200,
            'monitor_every_epochs': None, 'initialization': 'random_seed17_no_checkpoint',
            'EMA': {'start_step': 875, 'beta': shared.BETA, 'half_life_updates': 175},
            'selection_rule': 'all_epoch_raw_EMA_nativeBCE_and_early_curve_role;panel_tradeoffs;fixed20_34_matched',
            'processing_evaluation_epochs': list(PANEL_EPOCHS),
            'checkpoint_retention': 'all40_raw_and_EMA_plus_one_full_last', 'pretrained': False,
            'method_definition': str((STATE / '完整实验方案.md').relative_to(ROOT))}


def monitor(stop):
    while not stop.wait(1200):
        snapshot = bridge.load_json(STATE / 'status.json') if (STATE / 'status.json').exists() else {}
        try:
            gpu = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits'],
                                 capture_output=True, text=True, timeout=10, creationflags=subprocess.CREATE_NO_WINDOW)
            snapshot['GPU'] = gpu.stdout.strip()
        except Exception as error:
            snapshot['GPU_probe_error'] = repr(error)
        snapshot.update(at=bridge.timestamp(), monitor_every_seconds=1200, pid=os.getpid())
        bridge.append_json(STATE / 'monitor_20min.jsonl', snapshot)
        save_json(STATE / 'monitor_latest.json', snapshot)
        event('monitor_20min', snapshot=snapshot)


def train(variant, resume=False):
    target = RUNS[variant]
    if (target / 'result.json').exists():
        return
    config = configuration(variant)
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    require(resume or not (target / 'config.json').exists(), 'Existing trajectory needs --resume')
    target.mkdir(parents=True, exist_ok=True)
    bridge.current.setup()
    model = MethodDetector(variant).cuda()
    require(bridge.legacy.state_hash(model) == bridge.load_json(STATE / 'preflight.json')['initial_hashes'][variant], 'Initialization changed')
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = shared.frozen.optimizer_for(model)
    fit = bridge.current.read_split(bridge.current.MANIFEST, 'train')
    development, panel = bridge.panels()
    panel_ids = {row['image_id'] for row in panel}
    sampler = shared.PlannedSampler(fit, 'E0')
    training_loader = shared.loader(TrainingImages(fit, variant), sampler=sampler)
    training_loader.collate_fn = collate
    dev_loader = shared.loader(shared.LabeledEvaluation([(row, 'raw') for row in development]))
    daily_loader = shared.loader(shared.LabeledEvaluation([(row, condition) for condition in shared.BOUNDARIES for row in panel]))
    test_loader = shared.loader(bridge.full.FullTest(read_csv(bridge.current.STATE / 'test_manifest.csv')))
    template = read_csv(DATA / 'sample_submission.csv')
    incumbent = shared.numeric(read_csv(ROOT / 'research/next_round_v3_20261126/delivery/GJ/all_epochs/epoch034/test_predictions.csv'))
    start_epoch, global_step, offset = 0, 0, 0.0
    history = bridge.read_metrics(target / 'metrics.jsonl') if (target / 'metrics.jsonl').exists() else []
    if resume and (target / 'last.pt').exists():
        saved = torch.load(target / 'last.pt', map_location='cpu', weights_only=False)
        require(saved['configuration_sha256'] == config_hash, 'Recovery configuration changed')
        model.load_state_dict(saved['model'])
        ema.load_state_dict(saved['ema'])
        optimizer.load_state_dict(saved['optimizer'])
        training_loader.generator.set_state(saved['loader_rng'])
        bridge.legacy.restore_rng(saved['rng'])
        start_epoch, global_step, offset = saved['epoch'], saved['global_step'], saved['wall_seconds']
        if len(history) == start_epoch - 1:
            bridge.append_json(target / 'metrics.jsonl', saved['record'])
            history.append(saved['record'])
        require([row['epoch'] for row in history] == list(range(1, start_epoch + 1)), 'Metrics/state mismatch')
        require(global_step == start_epoch * 175, 'Restored sampling differs')
        del saved
    else:
        require(not history, 'Metrics without recoverable state')
        save_json(target / 'config.json', config)
        save_json(target / 'environment.json', {'python': sys.executable, 'torch': torch.__version__,
                  'torchvision': __import__('torchvision').__version__, 'GPU': torch.cuda.get_device_name(0),
                  'initial_weights_sha256': bridge.legacy.state_hash(model), 'pretrained': False,
                  'configuration_sha256': config_hash})
    previous = {kind: shared.numeric(read_csv(target / f'test/{kind}/epoch{start_epoch:03d}.csv')) if start_epoch else None for kind in ('raw', 'ema')}
    summaries = read_csv(target / 'test_epoch_distribution.csv') if (target / 'test_epoch_distribution.csv').exists() else []
    summaries = [row for row in summaries if int(row['epoch']) <= start_epoch]
    baseline_records = {row['epoch']: row for row in bridge.read_metrics(shared.INCUMBENT / 'metrics.jsonl')}
    started = time.monotonic()
    event('training_started', variant=variant, start_epoch=start_epoch, formal_update_budget=7000)
    with run_lock(target):
        for epoch_index in range(start_epoch, 40):
            epoch, epoch_started = epoch_index + 1, time.monotonic()
            sampler.epoch = epoch_index
            total_loss, correct, count, maximum_gradient = 0.0, 0, 0, 0.0
            exposure = []
            torch.cuda.reset_peak_memory_stats()
            for batch_index, batch in enumerate(training_loader):
                rate = shared.rate_for(config, global_step)
                loss, gradient, logits = train_step(model, optimizer, batch, rate, global_step)
                global_step += 1
                shared.update_ema(ema, model, global_step)
                total_loss += loss * len(batch['labels'])
                correct += int(((logits >= 0) == (batch['labels'] >= 0.5)).sum())
                count += len(batch['labels'])
                maximum_gradient = max(maximum_gradient, gradient)
                rows = shared.expose_rows(batch, epoch, batch_index + 1)
                for row, augmentation in zip(rows, batch['author_augmentation']):
                    row['author_augmentation'] = json.dumps(augmentation, ensure_ascii=False, separators=(',', ':'))
                exposure.extend(rows)
                if batch_index % 10 == 0:
                    status('training', variant=variant, epoch=epoch, global_step=global_step, batch=batch_index + 1,
                           latest_loss=loss, latest_gradient=gradient, seconds_since_epoch_start=time.monotonic() - epoch_started)
                if epoch == 1 and batch_index == 0:
                    save_json(target / 'first_batch_review.json', {'passed': True, 'loss': loss, 'gradient': gradient,
                              'class_counts': dict(Counter(batch['labels'].tolist())), 'JPEG_counts': dict(Counter(batch['condition']))})
                    event('first_batch_checked', variant=variant, loss=loss, gradient=gradient)
            require(count == len({row['image_id'] for row in exposure}) == 5600 and global_step == epoch * 175, 'Exposure count differs')
            require(sampler.fingerprint() == baseline_records[epoch]['sample_order_sha256'], 'Original order changed')
            table(target / f'exposure/epoch{epoch:03d}.csv', exposure)
            record = {'variant': variant, 'epoch': epoch, 'global_step': global_step, 'at': bridge.timestamp(),
                      'train_images': count, 'train_bce': total_loss / count, 'train_accuracy': correct / count,
                      'learning_rate': rate, 'gradient_norm_max': maximum_gradient, 'EMA_active': epoch > 5,
                      'sample_order_sha256': sampler.fingerprint(), 'training_seconds': time.monotonic() - epoch_started, 'weights': {}}
            raw_test = None
            for kind, evaluated in (('raw', model), ('ema', ema)):
                payload = {'model': bridge.state_cpu(evaluated), 'kind': kind, 'epoch': epoch, 'global_step': global_step,
                           'config': config, 'configuration_sha256': config_hash, 'EMA_active': kind == 'ema' and epoch > 5}
                require(all(bool(torch.isfinite(value).all()) for value in payload['model'].values()), 'Nonfinite checkpoint')
                source = target / f'checkpoints/{kind}/epoch{epoch:03d}.pt'
                shared.checkpoint(source, payload)
                checkpoint_hash, model_hash = file_sha256(source), bridge.digest(payload['model'])
                status('development_evaluation', variant=variant, epoch=epoch, global_step=global_step, kind=kind)
                if kind == 'ema' and epoch <= 5:
                    raw = shared.numeric(read_csv(target / f'dev/raw/epoch{epoch:03d}.csv'))
                    diagnostics = shared.numeric(read_csv(target / f'diagnostics/raw/epoch{epoch:03d}.csv'))
                    tests = raw_test
                else:
                    raw = predict(evaluated, dev_loader)
                    processed = predict(evaluated, daily_loader) if epoch in PANEL_EPOCHS else []
                    diagnostics = [row for row in raw if row['image_id'] in panel_ids] + processed
                    status('test_inference', variant=variant, epoch=epoch, global_step=global_step, kind=kind)
                    tests = predict(evaluated, test_loader)
                require([row['image_id'] for row in raw] == [row['image_id'] for row in development], 'Dev order changed')
                shared.check_test(tests, template)
                for name, values in (('dev', raw), ('diagnostics', diagnostics), ('test', tests)):
                    table(target / f'{name}/{kind}/epoch{epoch:03d}.csv', values)
                if kind == 'raw':
                    raw_test = tests
                conditions = {condition: shared.independent_metrics([row for row in diagnostics if row['condition'] == condition])
                              for condition in dict.fromkeys(row['condition'] for row in diagnostics)}
                native = shared.independent_metrics(raw)
                boundary = float(np.mean([conditions[condition]['bce'] for condition in shared.BOUNDARIES])) if epoch in PANEL_EPOCHS else None
                record['weights'][kind] = {'dev': native, 'conditions': conditions, 'boundary_bce': boundary,
                                           'model_state_sha256': model_hash, 'checkpoint_sha256': checkpoint_hash}
                summary = shared.test_summary(variant, kind, epoch, tests, previous[kind], raw_test, incumbent)
                summary.update(dev_accuracy=native['accuracy'], dev_bce=native['bce'], dev_auc=native['auc'],
                               boundary_bce=boundary, train_accuracy=record['train_accuracy'], train_bce=record['train_bce'])
                summaries.append(summary)
                previous[kind] = tests
                save_json(target / f'verification/{kind}/epoch{epoch:03d}.json',
                          {'passed': True, 'variant': variant, 'kind': kind, 'epoch': epoch, 'checkpoint_sha256': checkpoint_hash,
                           'model_state_sha256': model_hash, 'configuration_sha256': config_hash,
                           'test_predictions_sha256': file_sha256(target / f'test/{kind}/epoch{epoch:03d}.csv'),
                           'test_labels_available': False, 'threshold': 0.5})
            record.update(epoch_seconds=time.monotonic() - epoch_started, wall_seconds=offset + time.monotonic() - started,
                          peak_gpu_GiB=torch.cuda.max_memory_allocated() / 1024 ** 3)
            full_state = {'model': bridge.state_cpu(model), 'ema': bridge.state_cpu(ema), 'optimizer': optimizer.state_dict(),
                          'rng': bridge.legacy.rng_state(), 'loader_rng': training_loader.generator.get_state(),
                          'epoch': epoch, 'global_step': global_step, 'sampler_global_batch': global_step,
                          'configuration_sha256': config_hash, 'wall_seconds': record['wall_seconds'], 'record': record}
            shared.checkpoint(target / 'last.pt', full_state)
            bridge.append_json(target / 'metrics.jsonl', record)
            history.append(record)
            table(target / 'test_epoch_distribution.csv', summaries)
            shared.metrics_table(target, history)
            save_json(target / 'status.json', {'phase': 'epoch_complete', 'epoch': epoch, 'global_step': global_step,
                                              'raw': record['weights']['raw'], 'EMA': record['weights']['ema']})
            status('epoch_complete', variant=variant, epoch=epoch, global_step=global_step,
                   raw_dev=record['weights']['raw']['dev'], EMA_dev=record['weights']['ema']['dev'],
                   raw_predicted_AI=summaries[-2]['predicted_AI'], EMA_predicted_AI=summaries[-1]['predicted_AI'])
            if epoch == 1:
                save_json(target / 'first_epoch_review.json', {'passed': True, 'epoch_seconds': record['epoch_seconds'],
                          'train_originals': count, 'updates': global_step, 'dev_rows': 1200, 'test_rows': 1000})
            event('epoch_complete', variant=variant, epoch=epoch, raw_dev_accuracy=record['weights']['raw']['dev']['accuracy'],
                  EMA_dev_accuracy=record['weights']['ema']['dev']['accuracy'], raw_AI=summaries[-2]['predicted_AI'],
                  EMA_AI=summaries[-1]['predicted_AI'], seconds=record['epoch_seconds'])
    save_json(target / 'result.json', {'completed': True, 'epochs': 40, 'global_step': global_step,
                                       'wall_seconds': offset + time.monotonic() - started, 'competition_accuracy': None})
    del training_loader, dev_loader, daily_loader, test_loader, model, ema, optimizer
    gc.collect()
    torch.cuda.empty_cache()


def select_candidates(variant):
    records = bridge.read_metrics(RUNS[variant] / 'metrics.jsonl')
    require([row['epoch'] for row in records] == list(range(1, 41)), 'Incomplete trajectory')
    raw = min(records, key=lambda row: (row['weights']['raw']['dev']['bce'], row['epoch']))
    ema = min(records[5:], key=lambda row: (row['weights']['ema']['dev']['bce'], row['epoch']))
    early = min(records[4:20], key=lambda row: (row['weights']['raw']['dev']['bce'], row['epoch']))
    boundary = min([row for row in records if row['weights']['ema']['boundary_bce'] is not None and row['epoch'] >= 6],
                   key=lambda row: (row['weights']['ema']['boundary_bce'], row['weights']['ema']['dev']['bce'], row['epoch']))
    roles = [('raw_native_BCE_best', 'raw', raw), ('EMA_native_BCE_best', 'ema', ema),
             ('earlier_available_5_20_raw', 'raw', early), ('EMA_processing_tradeoff', 'ema', boundary)]
    selected = {}
    for role, kind, record in roles:
        key = kind, record['epoch']
        if key in selected:
            selected[key]['roles'].append(role)
        else:
            selected[key] = {'variant': variant, 'kind': kind, 'epoch': record['epoch'], 'roles': [role],
                             'development': record['weights'][kind],
                             'checkpoint': str((RUNS[variant] / f'checkpoints/{kind}/epoch{record["epoch"]:03d}.pt').relative_to(ROOT))}
    freeze = {'threshold': 0.5, 'test_statistics_used_for_selection': False, 'competition_feedback_used': False,
              'candidates': list(selected.values()), 'fixed_matched_epochs': [10, 20, 34, 40],
              'early_role_is_not_proven_optimal': True}
    destination = STATE / f'delivery/{variant}/selection_freeze.json'
    require(not destination.exists() or bridge.load_json(destination) == freeze, 'Candidate freeze changed')
    save_json(destination, freeze)
    return freeze['candidates']


def finalize(variant):
    target = RUNS[variant]
    completed = STATE / f'delivery/{variant}/verification.json'
    if completed.exists():
        return
    require(bridge.load_json(target / 'result.json')['global_step'] == 7000, 'Training incomplete')
    candidates = select_candidates(variant)
    development, panel = bridge.panels()
    tests = read_csv(bridge.current.STATE / 'test_manifest.csv')
    template = read_csv(DATA / 'sample_submission.csv')
    conditions = ('raw', 'JPEG75', 'JPEG85', 'resize_half_restore', shared.BOUNDARIES[1],
                  'JPEG70', 'JPEG80', 'resize0625_JPEG80_restore', 'JPEG80_resize0625_restore')
    diagnostics_loader = shared.loader(shared.LabeledEvaluation([(row, condition) for condition in conditions for row in panel]))
    probe_loader = shared.loader(shared.LabeledEvaluation([(row, 'raw') for row in development[:8]]), batch_size=8)
    test_probe_loader = shared.loader(bridge.full.FullTest(tests[:8]), batch_size=8)
    receipts = []
    for candidate in candidates:
        kind, epoch = candidate['kind'], candidate['epoch']
        folder = STATE / f'delivery/{variant}/{kind}_epoch{epoch:03d}'
        checkpoint_path = ROOT / candidate['checkpoint']
        saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        require(saved['epoch'] == epoch and saved['kind'] == kind, 'Checkpoint identity differs')
        model = MethodDetector(variant).cuda()
        model.load_state_dict(saved['model'])
        dev_rows = shared.numeric(read_csv(target / f'dev/{kind}/epoch{epoch:03d}.csv'))
        tests_rows = shared.numeric(read_csv(target / f'test/{kind}/epoch{epoch:03d}.csv'))
        shared.check_test(tests_rows, template)
        dev_index, test_index = {row['image_id']: row for row in dev_rows}, {row['image_id']: row for row in tests_rows}
        dev_probe, test_probe = predict(model, probe_loader, 4), predict(model, test_probe_loader, 4)
        dev_error = max(abs(row['logit'] - dev_index[row['image_id']]['logit']) for row in dev_probe)
        test_error = max(abs(row['logit'] - test_index[row['image_id']]['logit']) for row in test_probe)
        require(max(dev_error, test_error) <= 1e-4, 'Independent small-batch replay differs')
        model.last_captured_batches = []
        diagnostics = predict(model, diagnostics_loader, capture=variant.startswith(('T', 'C')))
        table(folder / 'development_diagnostics.csv', diagnostics)
        save_json(folder / 'mechanism_trace.json', model.last_captured_batches)
        submission = folder / f'submission_MV5_{variant}_{kind}_epoch{epoch:03d}_s17.csv'
        table(submission, [{'image_id': row['image_id'], 'label': row['prediction']} for row in tests_rows])
        require([row['image_id'] for row in read_csv(submission)] == [row['image_id'] for row in template], 'Export order differs')
        metrics = {condition: shared.independent_metrics([row for row in diagnostics if row['condition'] == condition]) for condition in conditions}
        receipt = {**candidate, 'passed': True, 'checkpoint_sha256': file_sha256(checkpoint_path),
                   'submission': str(submission.relative_to(ROOT)), 'submission_sha256': file_sha256(submission),
                   'dev_replay_max_difference': dev_error, 'test_replay_max_difference': test_error,
                   'independently_recomputed_dev': shared.independent_metrics(dev_rows), 'processing_conditions': metrics,
                   'predicted_AI': sum(row['prediction'] for row in tests_rows),
                   'predicted_real': 1000 - sum(row['prediction'] for row in tests_rows), 'competition_accuracy': None}
        save_json(folder / 'verification.json', receipt)
        receipts.append(receipt)
        del model, saved
        torch.cuda.empty_cache()
    last = torch.load(target / 'last.pt', map_location='cpu', weights_only=False)
    for kind, key in (('raw', 'model'), ('ema', 'ema')):
        saved = torch.load(target / f'checkpoints/{kind}/epoch040.pt', map_location='cpu', weights_only=False)
        require(bridge.digest(saved['model']) == bridge.digest(last[key]), 'Final snapshot differs from last')
        model = MethodDetector(variant).cuda()
        model.load_state_dict(saved['model'])
        probe = predict(model, probe_loader, 4)
        index = {row['image_id']: row for row in shared.numeric(read_csv(target / f'dev/{kind}/epoch040.csv'))}
        require(max(abs(row['logit'] - index[row['image_id']]['logit']) for row in probe) <= 1e-4, 'Final snapshot replay failed')
        del model, saved
    del last, diagnostics_loader, probe_loader, test_probe_loader
    gc.collect()
    torch.cuda.empty_cache()
    save_json(completed, {'passed': True, 'candidates': receipts, 'final_raw_EMA_replayed': True, 'automatic_upload': False})
    event('delivery_completed', variant=variant, candidate_count=len(receipts))


def queue(resume=False):
    stop = threading.Event()
    monitor_thread = threading.Thread(target=monitor, args=(stop,), daemon=True)
    monitor_thread.start()
    try:
        with run_lock(STATE / 'queue'):
            if not (STATE / 'preflight.json').exists():
                status('preflight')
                preflight()
            for variant in VARIANTS:
                train(variant, resume)
                status('finalizing', variant=variant, epoch=40, global_step=7000)
                finalize(variant)
                from methods_v5_report import report
                report()
            status('completed', completed_variants=list(VARIANTS), formal_updates=63000)
            event('queue_completed', completed_variants=list(VARIANTS), competition_improvement='unknown_until_feedback')
    finally:
        stop.set()
        monitor_thread.join(timeout=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('prepare', 'queue', 'train', 'finalize', 'report'))
    parser.add_argument('--variant', choices=VARIANTS, default='W0')
    parser.add_argument('--resume', action='store_true')
    arguments = parser.parse_args()
    STATE.mkdir(parents=True, exist_ok=True)
    try:
        if arguments.command == 'prepare':
            preflight()
        elif arguments.command == 'queue':
            queue(arguments.resume)
        elif arguments.command == 'train':
            train(arguments.variant, arguments.resume)
        elif arguments.command == 'finalize':
            finalize(arguments.variant)
        else:
            from methods_v5_report import report
            report()
    except BaseException as error:
        failure = {'at': bridge.timestamp(), 'command': arguments.command, 'variant': arguments.variant,
                   'error': repr(error), 'traceback': traceback.format_exc()}
        bridge.append_json(STATE / 'failures.jsonl', failure)
        save_json(STATE / 'failure_latest.json', failure)
        status('failed', error=repr(error))
        raise


if __name__ == '__main__':
    main()

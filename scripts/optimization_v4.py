import argparse
from collections import Counter, defaultdict
import copy
import csv
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import numpy as np
from PIL import Image
from scipy.stats import spearmanr
import torch
from torch import nn
from torch.utils.data import DataLoader

import next_round_v3 as frozen
import processing_bridge_v2 as bridge
from processing_bridge_v2_review import independent_metrics
from audit_competition_update import DATA, read_csv, require
from canonical95 import run_lock
from src.data import collate_images, file_sha256, sample_rng, to_tensor
from src.models.npr import NPR

STATE = ROOT / 'research/optimization_v4_20261127'
RUNS = {name: ROOT / 'runs' / f'OPT4_{name}_nprGN32_native512_s17' for name in ('E0', 'E1', 'P1')}
INCUMBENT = ROOT / 'runs/NX3R1_GJ_nprGN32_native512_J0_micro8_s17'
BOUNDARIES = tuple(bridge.history.BOUNDARIES)
BETA = 2 ** (-1 / 175)
PHASES = ((0, 0), (0, 1), (1, 0), (1, 1))


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.writing')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def table(path, rows):
    require(bool(rows), f'No rows for {path}')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(field for row in rows for field in row))
    temporary = path.with_suffix(path.suffix + '.writing')
    with temporary.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def event(name, **values):
    record = {'event': name, 'at': bridge.timestamp(), **values}
    bridge.append_json(STATE / 'events.jsonl', record)
    print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)


def status(phase, **values):
    save_json(STATE / 'status.json', {'phase': phase, 'at': bridge.timestamp(), 'pid': os.getpid(), **values})


def numeric(rows):
    return [{**row, 'label': int(row['label']), 'prediction': int(row['prediction']),
             'logit': float(row['logit']), 'probability': float(row['probability'])} for row in rows]


def checkpoint(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    bridge.legacy.atomic_checkpoint(path, payload)


def jpeg(image, quality):
    with io.BytesIO() as buffer:
        image.save(buffer, format='JPEG', quality=quality, subsampling=2, optimize=False, progressive=False)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert('RGB')


def processing(image, condition):
    if condition in (*bridge.history.CONDITIONS, *BOUNDARIES):
        return bridge.history.history(image, condition)
    if condition in ('JPEG70', 'JPEG80'):
        return jpeg(image, int(condition[4:]))
    if condition == 'resize0625_JPEG80_restore':
        return jpeg(image.resize((320, 320), Image.Resampling.BILINEAR), 80).resize((512, 512), Image.Resampling.BILINEAR)
    if condition == 'JPEG80_resize0625_restore':
        return jpeg(image, 80).resize((320, 320), Image.Resampling.BILINEAR).resize((512, 512), Image.Resampling.BILINEAR)
    raise ValueError(f'Unknown processing condition: {condition}')


class PhaseNPR(NPR):
    def __init__(self):
        super().__init__()
        require(frozen.replace_bn(self) == 24, 'Expected 24 GroupNorm replacements')

    @staticmethod
    def residual(images, reference=None):
        require(images.ndim == 4 and images.shape[1] == 3 and images.shape[-1] % 2 == images.shape[-2] % 2 == 0,
                'Expected even RGB geometry')
        if reference is None:
            values = images[:, :, 0::2, 0::2]
        elif isinstance(reference, int):
            row, column = PHASES[reference]
            values = images[:, :, row::2, column::2]
        else:
            require(reference.shape == (len(images),), 'Reference vector size differs')
            require(bool(((reference >= 0) & (reference < 4)).all()), 'Invalid reference index')
            choices = torch.stack([images[:, :, row::2, column::2] for row, column in PHASES], dim=1)
            values = choices[torch.arange(len(images), device=images.device), reference]
        restored = values.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)
        return images - restored

    def forward(self, images, reference=None):
        features = self.conv1(self.residual(images, reference) * 2.0 / 3.0)
        features = self.maxpool(self.relu(self.bn1(features)))
        features = self.layer2(self.layer1(features))
        return self.fc1(self.avgpool(features).flatten(1))


class PlannedSampler(bridge.history.HistorySampler):
    def __init__(self, rows, variant):
        super().__init__(rows, 32, 17)
        self.rows = rows
        self.variant = variant

    def __iter__(self):
        for batch_index, batch in enumerate(super().__iter__()):
            global_batch = self.epoch * 175 + batch_index
            scales, references = [512] * 32, [0] * 32
            for label in (0, 1):
                positions = [position for position, key in enumerate(batch) if int(self.rows[key[0]]['label']) == label]
                require(len(positions) == 16, 'Batch class quota differs')
                random = sample_rng(17, global_batch, label, 41004)
                groups = {}
                for condition in ('raw', 'JPEG95', 'JPEG75'):
                    selected = [position for position in positions if bridge.effective_condition('J0', batch[position][3]) == condition]
                    groups[condition] = list(random.permutation(selected))
                if self.variant == 'E1':
                    pattern = [('raw', 'JPEG75'), ('JPEG95', 'JPEG75'), ('raw', 'JPEG75'), ('raw', 'JPEG75'),
                               ('raw', 'JPEG75'), ('JPEG95', 'JPEG75'), ('raw', 'JPEG75'), ('raw', 'JPEG75')]
                    for scale, offset in ((448, 0), (384, 2)):
                        for condition in pattern[(global_batch + offset) % 8]:
                            scales[groups[condition].pop()] = scale
                if self.variant == 'P1':
                    special = {global_batch % 4, (global_batch + 1) % 4}
                    for phase in range(4):
                        for unused in range(2):
                            references[groups['JPEG75'].pop()] = phase
                        if phase in special:
                            references[groups['JPEG95'].pop()] = phase
                        for unused in range(1 if phase in special else 2):
                            references[groups['raw'].pop()] = phase
            yield [(*key, scales[position], references[position]) for position, key in enumerate(batch)]


class TrainingImages(bridge.current.VersionedImages):
    def __init__(self, rows):
        super().__init__(DATA, rows, 'native', 512, 17, True)

    def __getitem__(self, key):
        index, epoch, batch_index, original, scale, reference = key
        image = self._image(index)
        require(image.size == (512, 512) and image.mode == 'RGB', 'Training geometry differs')
        if scale != 512:
            image = image.resize((scale, scale), Image.Resampling.BILINEAR).resize((512, 512), Image.Resampling.BILINEAR)
        condition = bridge.effective_condition('J0', original)
        image = bridge.history.history(image, condition)
        flipped = sample_rng(17, epoch, index, 11).random() < 0.5
        if flipped:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        row = self.rows[index]
        return {'images': to_tensor(image).unsqueeze(0), 'label': int(row['label']), 'image_id': row['image_id'],
                'group_id': row['group_id'], 'small_image': False, 'input_upsampled': False,
                'condition': condition, 'original': original, 'scale': scale, 'reference': reference,
                'resize_count': 2 if scale != 512 else 0, 'jpeg_count': int(condition != 'raw'), 'flipped': flipped}


def training_collate(items):
    batch = collate_images(items)
    for name in ('condition', 'original', 'scale', 'reference', 'resize_count', 'jpeg_count', 'flipped'):
        batch[name] = [item[name] for item in items]
    return batch


class LabeledEvaluation(bridge.full.FullEvaluation):
    def __init__(self, requests):
        require(requests and all(row['split'] in ('dev', 'audit') for row, condition in requests), 'Only dev/audit evaluation allowed')
        self.requests = requests
        records = bridge.load_json(bridge.current.STATE / 'train_metadata.json')['records']
        self.indices = {row['image_id']: index for index, row in enumerate(records)}
        self.array = None

    def __getitem__(self, index):
        row, condition = self.requests[index]
        if self.array is None:
            self.array = np.load(bridge.current.CACHE, mmap_mode='r')
        image = processing(Image.fromarray(np.array(self.array[self.indices[row['image_id']]], copy=True)), condition)
        return {'images': to_tensor(image).unsqueeze(0), 'label': int(row['label']), 'image_id': row['image_id'],
                'group_id': row['group_id'], 'condition': condition, 'small_image': False, 'input_upsampled': False}


def loader(dataset, sampler=None, batch_size=16):
    options = {'num_workers': 1, 'persistent_workers': True, 'prefetch_factor': 1, 'pin_memory': True,
               'generator': torch.Generator().manual_seed(10017)}
    if sampler is None:
        return DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=bridge.history.collate, **options)
    return DataLoader(dataset, batch_sampler=sampler, collate_fn=training_collate, **options)


def predict(model, batches, reference=None, flip=None, forward_batch=16):
    if reference is None and flip is None:
        return bridge.predict(model, batches, forward_batch=forward_batch)
    records = []
    model.eval()
    mean, std = bridge.normalization()
    with bridge.inference_settings(), torch.inference_mode():
        for batch in batches:
            images = batch['images'].cuda(non_blocking=True)
            if flip:
                images = torch.flip(images, flip)
            logits = torch.cat([model((images[start:start + forward_batch] - mean) / std, reference=reference).flatten().float()
                                for start in range(0, len(images), forward_batch)]).cpu().tolist()
            require(all(math.isfinite(value) for value in logits), 'Nonfinite inference')
            for index, logit in enumerate(logits):
                records.append({'image_id': batch['image_ids'][index], 'label': int(batch['labels'][index]),
                                'condition': batch['conditions'][index], 'logit': logit,
                                'probability': float(torch.sigmoid(torch.tensor(logit, dtype=torch.float64))),
                                'prediction': int(logit >= 0), 'view_count': 1})
    return records


def update_ema(ema, model, step):
    with torch.no_grad():
        if step <= 875:
            ema.load_state_dict(model.state_dict())
        else:
            for target, source in zip(ema.parameters(), model.parameters()):
                target.mul_(BETA).add_(source.detach().float(), alpha=1 - BETA)


def train_step(model, optimizer, batch, rate, variant):
    if variant != 'P1':
        return frozen.train_step(model, optimizer, batch, rate, 'GJ')
    model.train()
    for group in optimizer.param_groups:
        group['lr'] = rate
    optimizer.zero_grad(set_to_none=True)
    mean, std = bridge.normalization()
    images = batch['images'].cuda(non_blocking=True)
    labels = batch['labels'].cuda(non_blocking=True)
    references = torch.tensor(batch['reference'], device='cuda')
    total_loss, outputs = 0.0, []
    for start in range(0, len(labels), 8):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model((images[start:start + 8] - mean) / std, references[start:start + 8]).flatten()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), labels[start:start + 8], reduction='sum') / len(labels)
        require(bool(torch.isfinite(loss)), 'Nonfinite training loss')
        loss.backward()
        total_loss += float(loss.detach())
        outputs.append(logits.detach().float().cpu())
    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
    optimizer.step()
    logits = torch.cat(outputs)
    losses = torch.nn.functional.binary_cross_entropy_with_logits(logits, batch['labels'], reduction='none')
    return total_loss, float(gradient), logits, losses


def rate_for(config, step):
    return bridge.legacy.learning_rate(config, step, 26250, 875) * (0.25 if step >= 5250 else 1.0)


def delta(before, after):
    require([row['image_id'] for row in before] == [row['image_id'] for row in after], 'Prediction IDs/order differ')
    first = np.array([float(row['logit']) for row in before])
    second = np.array([float(row['logit']) for row in after])
    first_probability = np.array([float(row['probability']) for row in before])
    second_probability = np.array([float(row['probability']) for row in after])
    forward = int(np.sum((first < 0) & (second >= 0)))
    backward = int(np.sum((first >= 0) & (second < 0)))
    require(forward + backward == int(np.sum((first >= 0) != (second >= 0))), 'Flip count identity failed')
    correlation = float(spearmanr(first, second).statistic) if len(set(first)) > 1 and len(set(second)) > 1 else None
    return {'flips': forward + backward, 'flip_fraction': (forward + backward) / len(after),
            'real_to_AI': forward, 'AI_to_real': backward, 'net_AI_change': forward - backward,
            'mean_logit_change': float((second - first).mean()), 'mean_abs_logit_change': float(np.abs(second - first).mean()),
            'mean_abs_probability_change': float(np.abs(second_probability - first_probability).mean()), 'spearman': correlation}


def check_test(rows, template):
    require(len(rows) == len({row['image_id'] for row in rows}) == 1000, 'Test row count differs')
    require([row['image_id'] for row in rows] == [row['image_id'] for row in template], 'Official test order differs')
    require(all(int(row['label']) == -1 and math.isfinite(float(row['logit'])) and
                int(row['prediction']) == int(float(row['logit']) >= 0) and 0 <= float(row['probability']) <= 1 for row in rows),
            'Invalid test prediction')


def test_summary(variant, kind, epoch, rows, previous, raw_rows, incumbent):
    logits = np.array([row['logit'] for row in rows])
    probabilities = np.array([row['probability'] for row in rows])
    result = {'variant': variant, 'kind': kind, 'epoch': epoch, 'ema_active': kind == 'ema' and epoch > 5,
              'images': len(rows), 'predicted_real': int(np.sum(logits < 0)), 'predicted_AI': int(np.sum(logits >= 0)),
              'mean_AI_probability': float(probabilities.mean()), 'median_AI_probability': float(np.median(probabilities)),
              'near_threshold_040_060': int(np.sum((probabilities >= 0.4) & (probabilities <= 0.6)))}
    comparisons = {'vs_raw': delta(raw_rows, rows), 'vs_GJ34': delta(incumbent, rows)}
    if previous is not None:
        comparisons['adjacent'] = delta(previous, rows)
        require(comparisons['adjacent']['net_AI_change'] == int(np.sum(logits >= 0)) - sum(row['prediction'] for row in previous),
                'Net prediction change differs')
    for prefix, values in comparisons.items():
        result.update({f'{prefix}_{name}': value for name, value in values.items()})
    return result


def dependencies():
    files = [Path(__file__), ROOT / 'scripts/next_round_v3.py', ROOT / 'scripts/processing_bridge_v2.py',
             ROOT / 'scripts/full_image_v1.py', ROOT / 'scripts/history_control_v1.py', ROOT / 'scripts/updated_competition.py',
             ROOT / 'scripts/processing_bridge_v2_review.py', bridge.current.MANIFEST, STATE / '完整实验方案.md']
    files += sorted((ROOT / 'src').rglob('*.py'))
    return {str(path.relative_to(ROOT)): file_sha256(path) for path in files}


def configuration(variant, sources):
    parent = bridge.load_json(INCUMBENT / 'config.json')
    return {**parent, 'run_id': RUNS[variant].name, 'variant': variant, 'execution_stop_epoch': 40,
            'source_and_dataset_hashes': sources, 'initialization': 'random_seed17_no_checkpoint',
            'EMA': {'start_step': 875, 'beta': BETA, 'half_life_updates': 175, 'precision': 'float32'},
            'warm_resampling_per_class': {'512': 12, '448': 2, '384': 2} if variant == 'E1' else {'512': 16},
            'random_reference_positions': variant == 'P1', 'test_inference': 'every_epoch_raw_and_EMA_FP32_native512',
            'checkpoint_retention': 'all40_raw_and_EMA_plus_one_full_last', 'monitor_every_epochs': 20,
            'selection_rule': 'raw_min_nativeBCE;EMA_min_nativeBCE;EMA_min_two_boundariesBCE;fixed20raw;dev_only'}


def assert_nested(first, second):
    if isinstance(first, torch.Tensor):
        require(torch.equal(first.cpu(), second.cpu()), 'Recovered tensor differs')
    elif isinstance(first, dict):
        require(set(first) == set(second), 'Recovered dictionary keys differ')
        for key in first:
            assert_nested(first[key], second[key])
    elif isinstance(first, (tuple, list)):
        require(len(first) == len(second), 'Recovered sequence differs')
        for left, right in zip(first, second):
            assert_nested(left, right)
    else:
        require(first == second, 'Recovered scalar differs')


def prepare():
    STATE.mkdir(parents=True, exist_ok=True)
    require(not any((folder / 'config.json').exists() for folder in RUNS.values()), 'A run already exists; do not reprepare')
    event('preflight_started', monitoring='each20epochs_after_first_checks')
    fit = bridge.current.read_split(bridge.current.MANIFEST, 'train')
    development, panel = bridge.panels()
    tests = read_csv(bridge.current.STATE / 'test_manifest.csv')
    template = read_csv(DATA / 'sample_submission.csv')
    require(len(fit) == 5600 and len(development) == 1200 and len(panel) == 256 and len(tests) == 1000, 'Dataset role counts differ')
    require(not ({row['image_id'] for row in fit} & {row['image_id'] for row in development + tests}), 'Training ID leakage')
    audit = bridge.load_json(bridge.current.STATE / 'dataset_audit.json')
    identity = bridge.load_json(bridge.current.STATE / 'content_identity.json')
    require(audit['new_train_test_exact_overlap'] == 0 and identity['test_near_overlap_counts']['new_test_vs_new_train'] == 0,
            'Unresolved train/test overlap')
    cache = bridge.load_json(bridge.current.STATE / 'rgb_cache.json')
    require(file_sha256(bridge.current.CACHE) == cache['cache_sha256'], 'RGB cache hash differs')
    require(shutil.disk_usage(ROOT).free > 5 * 1024 ** 3, 'Less than5GiB free')
    prior = {record['epoch']: record for record in bridge.read_metrics(INCUMBENT / 'metrics.jsonl')}
    quota_checks = []
    for variant in RUNS:
        sampler = PlannedSampler(fit, variant)
        cycle = defaultdict(Counter)
        for epoch in range(40):
            sampler.epoch = epoch
            require(sampler.fingerprint() == prior[epoch + 1]['sample_order_sha256'], 'Original image order changed')
            seen = []
            for batch_index, batch in enumerate(sampler):
                global_batch = epoch * 175 + batch_index
                seen.extend(key[0] for key in batch)
                for label in (0, 1):
                    selected = [key for key in batch if int(fit[key[0]]['label']) == label]
                    jpeg_quota = Counter(bridge.effective_condition('J0', key[3]) for key in selected)
                    require(jpeg_quota == {'raw': 6, 'JPEG95': 2, 'JPEG75': 8}, 'JPEG quotas changed')
                    expected_scale = {512: 12, 448: 2, 384: 2} if variant == 'E1' else {512: 16}
                    require(Counter(key[4] for key in selected) == expected_scale, 'Resize quota differs')
                    require(Counter(key[5] for key in selected) == ({phase: 4 for phase in range(4)} if variant == 'P1' else {0: 16}),
                            'Reference quota differs')
                    period = 8 if variant == 'E1' else 4
                    cycle[label].update((bridge.effective_condition('J0', key[3]), key[4] if variant == 'E1' else key[5]) for key in selected)
                    if (global_batch + 1) % period == 0:
                        if variant == 'E1':
                            expected = {(condition, scale): count for condition, counts in
                                        {'raw': {512: 36, 448: 6, 384: 6}, 'JPEG95': {512: 12, 448: 2, 384: 2},
                                         'JPEG75': {512: 48, 448: 8, 384: 8}}.items() for scale, count in counts.items()}
                        elif variant == 'P1':
                            expected = {(condition, phase): count for condition, count in [('raw', 6), ('JPEG95', 2), ('JPEG75', 8)]
                                        for phase in range(4)}
                        else:
                            expected = {(condition, 0): count * 4 for condition, count in [('raw', 6), ('JPEG95', 2), ('JPEG75', 8)]}
                        require(cycle[label] == expected, 'Joint exposure cycle differs')
                        cycle[label].clear()
            require(len(seen) == len(set(seen)) == 5600, 'Training epoch exposure differs')
        quota_checks.append({'variant': variant, 'checked_epochs': 40, 'batches': 7000, 'passed': True})
    bridge.current.setup()
    original = frozen.model_for('GJ').cuda()
    initial_hash = bridge.legacy.state_hash(original)
    bridge.current.setup()
    candidate = PhaseNPR().cuda()
    require(bridge.legacy.state_hash(candidate) == initial_hash == bridge.load_json(INCUMBENT / 'environment.json')['initial_weights_sha256'],
            'Common initialization differs')
    probe = TrainingImages(fit)[next(iter(PlannedSampler(fit, 'E0')))[0]]['images'].cuda()
    down = torch.nn.functional.interpolate(probe, scale_factor=0.5, mode='nearest', recompute_scale_factor=True)
    restored = torch.nn.functional.interpolate(down, scale_factor=2, mode='nearest', recompute_scale_factor=True)
    require(torch.equal(PhaseNPR.residual(probe), probe - restored), 'Canonical residual differs')
    original.eval()
    candidate.eval()
    with bridge.inference_settings(), torch.inference_mode():
        require(torch.equal(original(probe), candidate(probe)), 'Canonical model output differs')
        phases = torch.arange(4, device='cuda')
        repeated = probe.repeat(4, 1, 1, 1)
        require(torch.equal(PhaseNPR.residual(repeated, phases), torch.cat([PhaseNPR.residual(probe, phase) for phase in range(4)])),
                'Mixed per-image references differ')
    del original, candidate, probe
    gc.collect()
    torch.cuda.empty_cache()
    recovery_checks = []
    for variant in RUNS:
        bridge.current.setup()
        model = PhaseNPR().cuda()
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        require(all(first.data_ptr() != second.data_ptr() for first, second in zip(model.parameters(), ema.parameters())), 'EMA aliases training parameters')
        optimizer = frozen.optimizer_for(model)
        sampler = PlannedSampler(fit, variant)
        keys = list(sampler)[:2]
        dataset = TrainingImages(fit)
        batches = [training_collate([dataset[key] for key in batch]) for batch in keys]
        for key, image in zip(keys[0], batches[0]['images']):
            source = dataset._image(key[0])
            if key[4] != 512:
                source = source.resize((key[4], key[4]), Image.Resampling.BILINEAR).resize((512, 512), Image.Resampling.BILINEAR)
            source = bridge.history.history(source, bridge.effective_condition('J0', key[3]))
            if sample_rng(17, key[1], key[0], 11).random() < 0.5:
                source = source.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            require(torch.equal(image, to_tensor(source)), 'Training pixel chain differs')
        first = train_step(model, optimizer, batches[0], 1e-5, variant)
        before_ema = bridge.legacy.state_hash(model)
        update_ema(ema, model, 875)
        require(bridge.legacy.state_hash(ema) == before_ema, 'EMA initialization differs')
        saved = {'model': bridge.state_cpu(model), 'ema': bridge.state_cpu(ema), 'optimizer': copy.deepcopy(optimizer.state_dict()),
                 'rng': bridge.legacy.rng_state(), 'global_step': 875, 'sampler_global_batch': 875,
                 'loader_rng': torch.Generator().manual_seed(10017).get_state()}
        path = STATE / f'preflight/recovery_{variant}.pt'
        checkpoint(path, saved)
        second = train_step(model, optimizer, batches[1], 1e-5, variant)
        expected = next(ema.parameters()).detach().clone() * BETA + next(model.parameters()).detach().clone() * (1 - BETA)
        model_hash = bridge.legacy.state_hash(model)
        update_ema(ema, model, 876)
        require(torch.allclose(next(ema.parameters()), expected, rtol=1e-6, atol=1e-7), 'EMA formula differs')
        require(bridge.legacy.state_hash(model) == model_hash, 'EMA changed training parameters')
        expected_states = (bridge.state_cpu(model), bridge.state_cpu(ema), copy.deepcopy(optimizer.state_dict()))
        recovered = torch.load(path, map_location='cpu', weights_only=False)
        model.load_state_dict(recovered['model'])
        ema.load_state_dict(recovered['ema'])
        optimizer.load_state_dict(recovered['optimizer'])
        bridge.legacy.restore_rng(recovered['rng'])
        replay = train_step(model, optimizer, batches[1], 1e-5, variant)
        update_ema(ema, model, 876)
        assert_nested(expected_states, (bridge.state_cpu(model), bridge.state_cpu(ema), optimizer.state_dict()))
        require(second[0] == replay[0] and second[1] == replay[1], 'Recovered losses/gradients differ')
        test_loader = loader(LabeledEvaluation([(row, 'raw') for row in development[:8]]), batch_size=8)
        first_prediction = predict(model, test_loader, forward_batch=8)
        repeated_prediction = predict(model, test_loader, forward_batch=4)
        difference = max(abs(left['logit'] - right['logit']) for left, right in zip(first_prediction, repeated_prediction))
        require(difference <= 1e-4, 'FP32 batching replay differs')
        recovery_checks.append({'variant': variant, 'passed': True, 'first_loss': first[0], 'gradient': first[1],
                                'resume_exact': True, 'EMA_formula_and_no_alias': True, 'FP32_batch_max_difference': difference})
        del model, ema, optimizer, batches, dataset, test_loader, expected_states, saved, recovered
        gc.collect()
        torch.cuda.empty_cache()
    sources = dependencies()
    contract = {'version': 'optimization_v4', 'authorized': True, 'authorization': 'User requested implementation and monitoring each20epochs',
                'at': bridge.timestamp(), 'incumbent': {'model': 'GJ34', 'reported_accuracy': 0.759},
                'new_core_trainings': ['E0', 'E1'], 'conditional_training': 'P1_if_development_phase_effect_above_repeat_error',
                'seed': 17, 'core_updates': 14000, 'maximum_updates': 21000, 'epochs_each': 40,
                'preflight_updates': 9, 'monitor_every_epochs': 20, 'first_batch_epoch_EMA_checks': True,
                'automatic_upload': False, 'test_training_or_ratio_selection': False, 'threshold': 0.5,
                'source_hashes': sources, 'test_manifest_sha256': file_sha256(bridge.current.STATE / 'test_manifest.csv'),
                'template_sha256': file_sha256(DATA / 'sample_submission.csv')}
    save_json(STATE / 'contract.json', contract)
    for variant in RUNS:
        save_json(STATE / f'configuration_{variant}.json', configuration(variant, sources))
    source_snapshot = STATE / 'source/optimization_v4.py'
    source_snapshot.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(__file__, source_snapshot)
    save_json(STATE / 'preflight.json', {'passed': True, 'initial_weights_sha256': initial_hash,
              'parameters': 1437761, 'GN_count': 24, 'quota_checks': quota_checks, 'recovery_checks': recovery_checks,
              'training_updates': 0, 'preflight_updates': 9, 'dataset_leakage_checks': True,
              'disk_free_GiB': shutil.disk_usage(ROOT).free / 1024 ** 3, 'GPU': torch.cuda.get_device_name(0),
              'torch': torch.__version__, 'python': sys.executable})
    table(STATE / 'hypothesis_queue.csv', [{'experiment': name, 'status': 'planned', 'parent': 'GJ_recipe' if name != 'F0' else 'GJ34+FR18',
           'question': question} for name, question in [('D0', 'reference-position sensitivity'), ('E0', 'EMA test stability and discrimination'),
           ('E1', 'mild resampling robustness and native cost'), ('P1', 'random reference training'), ('F0', 'fixed equal-probability fusion')]])
    event('preflight_passed', initialization_sha256=initial_hash, checked_training_batches=21000, recovery_variants=3)


def frozen_config(variant):
    require(bridge.load_json(STATE / 'preflight.json')['passed'], 'Preflight not passed')
    contract = bridge.load_json(STATE / 'contract.json')
    require(contract['source_hashes'] == dependencies(), 'Frozen experiment source or data identity changed')
    config_path = STATE / f'configuration_{variant}.json'
    config = bridge.load_json(config_path)
    require(config == configuration(variant, contract['source_hashes']), 'Configuration changed')
    return config, file_sha256(config_path)


def phase_diagnostic():
    frozen_config('E0')
    if (STATE / 'D0/verification.json').exists():
        return bridge.load_json(STATE / 'D0/verification.json')
    status('D0_reference_diagnostic')
    bridge.current.setup()
    saved = torch.load(INCUMBENT / 'checkpoints/epoch034.pt', map_location='cpu', weights_only=False)
    model = PhaseNPR().cuda()
    model.load_state_dict(saved['model'])
    unused, panel = bridge.panels()
    batches = loader(LabeledEvaluation([(row, condition) for condition in ('raw', *BOUNDARIES) for row in panel]))
    phase_rows = [predict(model, batches, reference=phase) for phase in range(4)]
    repeated = predict(model, batches, reference=0)
    repeat_error = max(abs(left['logit'] - right['logit']) for left, right in zip(phase_rows[0], repeated))
    canonical = numeric(read_csv(INCUMBENT / 'dev/epoch034.csv'))
    by_id = {row['image_id']: row for row in canonical}
    raw = [row for row in phase_rows[0] if row['condition'] == 'raw']
    replay_error = max(abs(row['logit'] - by_id[row['image_id']]['logit']) for row in raw)
    require(replay_error <= 1e-4, 'GJ34 canonical replay differs')
    flip_rows = [phase_rows[0]] + [predict(model, batches, flip=axes) for axes in ((-1,), (-2,), (-2, -1))]
    summary, detailed = [], []
    for phase, rows in enumerate(phase_rows):
        table(STATE / f'D0/phase{phase}_predictions.csv', rows)
        for condition in ('raw', *BOUNDARIES):
            chosen = [row for row in rows if row['condition'] == condition]
            base = [row for row in phase_rows[0] if row['condition'] == condition]
            summary.append({'method': f'phase{phase}', 'condition': condition, **independent_metrics(chosen), **delta(base, chosen)})
    phase_effect = False
    for index, original in enumerate(phase_rows[0]):
        logits = [rows[index]['logit'] for rows in phase_rows]
        spread = max(logits) - min(logits)
        phase_effect |= spread > max(1e-6, 10 * repeat_error)
        detailed.append({'image_id': original['image_id'], 'label': original['label'], 'condition': original['condition'],
                         **{f'phase{phase}_logit': logit for phase, logit in enumerate(logits)}, 'logit_range': spread,
                         'decision_disagreement': len({logit >= 0 for logit in logits}) > 1})
    for name, groups in [('phase_average', phase_rows), ('flip_TTA', flip_rows)]:
        averaged = average_logits(groups)
        table(STATE / f'D0/{name}_predictions.csv', averaged)
        for condition in ('raw', *BOUNDARIES):
            chosen = [row for row in averaged if row['condition'] == condition]
            summary.append({'method': name, 'condition': condition, **independent_metrics(chosen)})
    table(STATE / 'phase_diagnostics.csv', summary)
    table(STATE / 'D0/per_image_phase_effects.csv', detailed)
    receipt = {'passed': True, 'new_training_updates': 0, 'test_used': False, 'examples_per_method': 768,
               'repeat_max_difference': repeat_error, 'canonical_GJ34_replay_max_difference': replay_error,
               'phase_disagreement_images': sum(row['decision_disagreement'] for row in detailed),
               'maximum_logit_range': max(row['logit_range'] for row in detailed), 'P1_enabled': bool(phase_effect),
               'threshold_for_phase_effect': max(1e-6, 10 * repeat_error),
               'checkpoint_sha256': file_sha256(INCUMBENT / 'checkpoints/epoch034.pt')}
    save_json(STATE / 'D0/verification.json', receipt)
    event('D0_completed', **receipt)
    del model, saved, batches
    gc.collect()
    torch.cuda.empty_cache()
    return receipt


def average_logits(groups):
    require(all([(row['image_id'], row['condition']) for row in group] ==
                [(row['image_id'], row['condition']) for row in groups[0]] for group in groups), 'Averaging IDs differ')
    output = []
    for index, row in enumerate(groups[0]):
        logit = float(np.mean([group[index]['logit'] for group in groups]))
        output.append({**row, 'logit': logit, 'probability': float(torch.sigmoid(torch.tensor(logit, dtype=torch.float64))),
                       'prediction': int(logit >= 0)})
    return output


def expose_rows(batch, epoch, batch_index):
    return [{'epoch': epoch, 'batch': batch_index, 'image_id': identity, 'label': int(batch['labels'][index]),
             **{name: batch[name][index] for name in ('condition', 'original', 'scale', 'reference', 'resize_count', 'jpeg_count', 'flipped')}}
            for index, identity in enumerate(batch['image_ids'])]


def train(variant, resume=False):
    config, config_hash = frozen_config(variant)
    if variant == 'P1':
        require(bridge.load_json(STATE / 'D0/verification.json')['P1_enabled'], 'P1 not enabled')
    target = RUNS[variant]
    if (target / 'result.json').exists():
        return
    require(resume or not (target / 'config.json').exists(), 'Existing trajectory requires --resume')
    target.mkdir(parents=True, exist_ok=True)
    bridge.current.setup()
    model = PhaseNPR().cuda()
    require(bridge.legacy.state_hash(model) == bridge.load_json(STATE / 'preflight.json')['initial_weights_sha256'], 'Initialization changed')
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = frozen.optimizer_for(model)
    fit = bridge.current.read_split(bridge.current.MANIFEST, 'train')
    development, panel = bridge.panels()
    panel_ids = {row['image_id'] for row in panel}
    sampler = PlannedSampler(fit, variant)
    training_loader = loader(TrainingImages(fit), sampler=sampler)
    dev_loader = loader(LabeledEvaluation([(row, 'raw') for row in development]))
    daily_loader = loader(LabeledEvaluation([(row, condition) for condition in BOUNDARIES for row in panel]))
    extra_loader = loader(LabeledEvaluation([(row, condition) for condition in ('JPEG75', 'resize_half_restore') for row in panel]))
    test_loader = loader(bridge.full.FullTest(read_csv(bridge.current.STATE / 'test_manifest.csv')))
    template = read_csv(DATA / 'sample_submission.csv')
    incumbent_rows = numeric(read_csv(ROOT / 'research/next_round_v3_20261126/delivery/GJ/all_epochs/epoch034/test_predictions.csv'))
    check_test(incumbent_rows, template)
    start_epoch, global_step, offset = 0, 0, 0.0
    history = bridge.read_metrics(target / 'metrics.jsonl') if (target / 'metrics.jsonl').exists() else []
    if resume and (target / 'last.pt').exists():
        saved = torch.load(target / 'last.pt', map_location='cpu', weights_only=False)
        require(saved['configuration_sha256'] == config_hash, 'Recovery configuration differs')
        model.load_state_dict(saved['model'])
        ema.load_state_dict(saved['ema'])
        optimizer.load_state_dict(saved['optimizer'])
        training_loader.generator.set_state(saved['loader_rng'])
        bridge.legacy.restore_rng(saved['rng'])
        start_epoch, global_step, offset = saved['epoch'], saved['global_step'], saved['wall_seconds']
        if len(history) == start_epoch - 1:
            bridge.append_json(target / 'metrics.jsonl', saved['record'])
            history.append(saved['record'])
        require([record['epoch'] for record in history] == list(range(1, start_epoch + 1)), 'Metrics not aligned with recoverable state')
        require(global_step == start_epoch * 175 == saved['sampler_global_batch'], 'Recovered update/sampling position differs')
        del saved
    else:
        require(not history, 'Metrics exist without recoverable last')
        save_json(target / 'config.json', config)
        save_json(target / 'environment.json', {'python': sys.executable, 'torch': torch.__version__, 'GPU': torch.cuda.get_device_name(0),
                  'initial_weights_sha256': bridge.legacy.state_hash(model), 'pretrained': False, 'configuration_sha256': config_hash})
    previous_test = {kind: numeric(read_csv(target / f'test/{kind}/epoch{start_epoch:03d}.csv')) if start_epoch else None for kind in ('raw', 'ema')}
    summaries = read_csv(target / 'test_epoch_distribution.csv') if (target / 'test_epoch_distribution.csv').exists() else []
    summaries = [row for row in summaries if int(row['epoch']) <= start_epoch]
    historical = {record['epoch']: record for record in bridge.read_metrics(INCUMBENT / 'metrics.jsonl')}
    started = time.monotonic()
    event('training_started', variant=variant, start_epoch=start_epoch, formal_update_budget=7000)
    with run_lock(target):
        for epoch_index in range(start_epoch, 40):
            epoch = epoch_index + 1
            epoch_started = time.monotonic()
            sampler.epoch = epoch_index
            loss_total, correct, count, max_gradient = 0.0, 0, 0, 0.0
            exposure = []
            status('training', variant=variant, epoch=epoch, global_step=global_step)
            torch.cuda.reset_peak_memory_stats()
            for batch_index, batch in enumerate(training_loader):
                rate = rate_for(config, global_step)
                loss, gradient, logits, losses = train_step(model, optimizer, batch, rate, variant)
                global_step += 1
                update_ema(ema, model, global_step)
                loss_total += loss * len(batch['labels'])
                correct += int(((logits >= 0) == (batch['labels'] >= 0.5)).sum())
                count += len(batch['labels'])
                max_gradient = max(max_gradient, gradient)
                exposure.extend(expose_rows(batch, epoch, batch_index + 1))
                if epoch == 1 and batch_index == 0:
                    save_json(target / 'first_batch_review.json', {'passed': True, 'loss': loss, 'gradient': gradient,
                              'class_counts': dict(Counter(batch['labels'].tolist())), 'processing': dict(Counter(batch['condition'])),
                              'scale': dict(Counter(batch['scale'])), 'reference': dict(Counter(batch['reference']))})
                    event('first_batch_checked', variant=variant, loss=loss, gradient=gradient)
            require(count == len({row['image_id'] for row in exposure}) == 5600 and global_step == epoch * 175, 'Exposure/update count differs')
            require(sampler.fingerprint() == historical[epoch]['sample_order_sha256'], 'Original image sequence changed')
            training_seconds = time.monotonic() - epoch_started
            table(target / f'exposure/epoch{epoch:03d}.csv', exposure)
            require(all(bool(torch.isfinite(value).all()) for value in model.state_dict().values()), 'Nonfinite checkpoint')
            record = {'variant': variant, 'epoch': epoch, 'global_step': global_step, 'at': bridge.timestamp(),
                      'train_images': count, 'train_bce': loss_total / count, 'train_accuracy': correct / count,
                      'learning_rate': rate, 'gradient_norm_max': max_gradient, 'EMA_active': epoch > 5,
                      'sample_order_sha256': sampler.fingerprint(), 'training_seconds': training_seconds, 'weights': {}}
            raw_test = None
            for kind, evaluated in (('raw', model), ('ema', ema)):
                evaluation_started = time.monotonic()
                payload = {'model': bridge.state_cpu(evaluated), 'kind': kind, 'epoch': epoch, 'global_step': global_step,
                           'config': config, 'configuration_sha256': config_hash, 'EMA_active': kind == 'ema' and epoch > 5}
                source = target / f'checkpoints/{kind}/epoch{epoch:03d}.pt'
                checkpoint(source, payload)
                model_hash = bridge.digest(payload['model'])
                checkpoint_hash = file_sha256(source)
                status('development_evaluation', variant=variant, epoch=epoch, kind=kind)
                if kind == 'ema' and epoch <= 5:
                    require(bridge.legacy.state_hash(ema) == bridge.legacy.state_hash(model), 'Inactive EMA differs')
                    raw = numeric(read_csv(target / f'dev/raw/epoch{epoch:03d}.csv'))
                    diagnostic = numeric(read_csv(target / f'diagnostics/raw/epoch{epoch:03d}.csv'))
                    tests = raw_test
                else:
                    raw = predict(evaluated, dev_loader)
                    processed = predict(evaluated, daily_loader)
                    if epoch in (5, 10, 20, 30, 40):
                        processed += predict(evaluated, extra_loader)
                    diagnostic = [row for row in raw if row['image_id'] in panel_ids] + processed
                    status('test_inference', variant=variant, epoch=epoch, kind=kind)
                    tests = predict(evaluated, test_loader)
                require([row['image_id'] for row in raw] == [row['image_id'] for row in development], 'Development order differs')
                check_test(tests, template)
                table(target / f'dev/{kind}/epoch{epoch:03d}.csv', raw)
                table(target / f'diagnostics/{kind}/epoch{epoch:03d}.csv', diagnostic)
                test_path = target / f'test/{kind}/epoch{epoch:03d}.csv'
                table(test_path, tests)
                if kind == 'raw':
                    raw_test = tests
                conditions = {condition: independent_metrics([row for row in diagnostic if row['condition'] == condition])
                              for condition in dict.fromkeys(row['condition'] for row in diagnostic)}
                native = independent_metrics(raw)
                summary = test_summary(variant, kind, epoch, tests, previous_test[kind], raw_test, incumbent_rows)
                summary.update({'dev_accuracy': native['accuracy'], 'dev_bce': native['bce'], 'dev_auc': native['auc'],
                                'train_accuracy': record['train_accuracy'], 'train_bce': record['train_bce']})
                summaries.append(summary)
                previous_test[kind] = tests
                receipt = {'passed': True, 'variant': variant, 'kind': kind, 'epoch': epoch, 'checkpoint_sha256': checkpoint_hash,
                           'model_state_sha256': model_hash, 'configuration_sha256': config_hash, 'test_rows': len(tests),
                           'test_predictions_sha256': file_sha256(test_path), 'test_labels_available': False, 'threshold': 0.5}
                save_json(target / f'verification/{kind}/epoch{epoch:03d}.json', receipt)
                record['weights'][kind] = {'dev': native, 'conditions': conditions,
                    'boundary_bce': float(np.mean([conditions[condition]['bce'] for condition in BOUNDARIES])),
                    'model_state_sha256': model_hash, 'checkpoint_sha256': checkpoint_hash,
                    'evaluation_seconds': time.monotonic() - evaluation_started}
            record['epoch_seconds'] = time.monotonic() - epoch_started
            record['wall_seconds'] = offset + time.monotonic() - started
            record['peak_gpu_GiB'] = torch.cuda.max_memory_allocated() / 1024 ** 3
            if variant == 'E0':
                original = historical[epoch]
                reference = numeric(read_csv(INCUMBENT / f'dev/epoch{epoch:03d}.csv'))
                current = numeric(read_csv(target / f'dev/raw/epoch{epoch:03d}.csv'))
                record['historical_replay'] = {'train_bce_difference': record['train_bce'] - original['train_bce'],
                    'dev_logit_max_difference': max(abs(left['logit'] - right['logit']) for left, right in zip(current, reference))}
                old_source = INCUMBENT / f'checkpoints/epoch{epoch:03d}.pt'
                if old_source.exists():
                    old = torch.load(old_source, map_location='cpu', weights_only=False)
                    record['historical_replay']['saved_model_tensors_identical'] = bridge.digest(old['model']) == record['weights']['raw']['model_state_sha256']
                    del old
            full_state = {'model': bridge.state_cpu(model), 'ema': bridge.state_cpu(ema), 'epoch': epoch, 'global_step': global_step,
                          'optimizer': optimizer.state_dict(), 'rng': bridge.legacy.rng_state(), 'loader_rng': training_loader.generator.get_state(),
                          'sampler_global_batch': global_step, 'EMA_active': epoch > 5, 'configuration_sha256': config_hash,
                          'record': record, 'wall_seconds': record['wall_seconds']}
            checkpoint(target / 'last.pt', full_state)
            bridge.append_json(target / 'metrics.jsonl', record)
            history.append(record)
            table(target / 'test_epoch_distribution.csv', summaries)
            metrics_table(target, history)
            save_json(target / 'status.json', {'phase': 'epoch_complete', 'epoch': epoch, 'global_step': global_step,
                      'wall_seconds': record['wall_seconds'], 'ordinary': record['weights']['raw'], 'EMA': record['weights']['ema']})
            if epoch in (1, 6) or epoch % 20 == 0:
                if epoch == 1:
                    save_json(target / 'first_epoch_review.json', {'passed': True, 'originals': count, 'updates': global_step,
                              'development_rows_per_weight': 1200, 'test_rows_per_weight': 1000,
                              'measured_epoch_seconds': record['epoch_seconds'], 'rough_40epoch_hours': record['epoch_seconds'] * 40 / 3600})
                snapshot = {'variant': variant, 'epoch': epoch, 'global_step': global_step, 'train_accuracy': record['train_accuracy'],
                            'raw_dev': record['weights']['raw']['dev'], 'EMA_dev': record['weights']['ema']['dev'],
                            'raw_predicted_AI': summaries[-2]['predicted_AI'], 'EMA_predicted_AI': summaries[-1]['predicted_AI'],
                            'raw_test_adjacent_flips': summaries[-2].get('adjacent_flips'), 'EMA_test_adjacent_flips': summaries[-1].get('adjacent_flips'),
                            'seconds': record['epoch_seconds'], 'wall_seconds': record['wall_seconds']}
                if epoch % 20 == 0:
                    bridge.append_json(STATE / 'monitor_20epochs.jsonl', {'at': bridge.timestamp(), **snapshot})
                event('epoch_checkpoint', **snapshot)
            status('epoch_complete', variant=variant, epoch=epoch, global_step=global_step)
    save_json(target / 'result.json', {'completed': True, 'epochs': 40, 'global_step': global_step,
              'wall_seconds': offset + time.monotonic() - started, 'competition_accuracy': None})
    event('training_completed', variant=variant, formal_updates=global_step)


def metrics_table(target, history):
    rows = []
    for record in history:
        for kind, values in record['weights'].items():
            rows.append({'epoch': record['epoch'], 'kind': kind, 'global_step': record['global_step'],
                         'train_accuracy': record['train_accuracy'], 'train_bce': record['train_bce'],
                         'learning_rate': record['learning_rate'], 'boundary_bce': values['boundary_bce'],
                         **values['dev'], 'epoch_seconds': record['epoch_seconds']})
    table(target / 'metrics.csv', rows)


def select_candidates(variant):
    target = RUNS[variant]
    records = bridge.read_metrics(target / 'metrics.jsonl')
    require([row['epoch'] for row in records] == list(range(1, 41)), 'Incomplete trajectory')
    roles = [('raw_native_best', 'raw', min(records, key=lambda row: (row['weights']['raw']['dev']['bce'], row['epoch']))),
             ('EMA_native_best', 'ema', min(records, key=lambda row: (row['weights']['ema']['dev']['bce'], row['epoch']))),
             ('EMA_boundary_best', 'ema', min(records, key=lambda row: (row['weights']['ema']['boundary_bce'], row['weights']['ema']['dev']['bce'], row['epoch']))),
             ('fixed20_raw', 'raw', records[19])]
    selected = {}
    for role, kind, record in roles:
        key = (kind, record['epoch'])
        if key in selected:
            selected[key]['roles'].append(role)
        else:
            selected[key] = {'variant': variant, 'kind': kind, 'epoch': record['epoch'], 'roles': [role],
                             'development': record['weights'][kind], 'checkpoint': str((target / f'checkpoints/{kind}/epoch{record["epoch"]:03d}.pt').relative_to(ROOT))}
    freeze = {'selection_uses_only_development_metrics': True, 'test_statistics_used_for_selection': False,
              'threshold': 0.5, 'candidates': list(selected.values())}
    path = STATE / f'delivery/{variant}/selection_freeze.json'
    require(not path.exists() or bridge.load_json(path) == freeze, 'Candidate freeze differs')
    save_json(path, freeze)
    return freeze['candidates']


def finalize(variant):
    frozen_config(variant)
    target = RUNS[variant]
    require(bridge.load_json(target / 'result.json')['global_step'] == 7000, 'Training incomplete')
    completed = STATE / f'delivery/{variant}/verification.json'
    if completed.exists():
        return
    status('final_verification', variant=variant)
    candidates = select_candidates(variant)
    bridge.current.setup()
    development, panel = bridge.panels()
    audit = [row for row in read_csv(bridge.current.MANIFEST) if row['split'] == 'audit']
    require(len(audit) == 1200, 'Historical audit count differs')
    conditions = ('raw', 'JPEG75', 'JPEG85', 'resize_half_restore', BOUNDARIES[1], 'JPEG70', 'JPEG80',
                  'resize0625_JPEG80_restore', 'JPEG80_resize0625_restore')
    requests = [(row, condition) for condition in conditions for row in panel]
    diagnostic_loader = loader(LabeledEvaluation(requests))
    audit_loader = loader(LabeledEvaluation([(row, 'raw') for row in audit]))
    probe_loader = loader(LabeledEvaluation([(row, 'raw') for row in development[:8]]), batch_size=8)
    tests_loader = loader(bridge.full.FullTest(read_csv(bridge.current.STATE / 'test_manifest.csv')))
    template = read_csv(DATA / 'sample_submission.csv')
    receipts, extra_metrics = [], []
    for candidate in candidates:
        kind, epoch = candidate['kind'], candidate['epoch']
        folder = STATE / f'delivery/{variant}/{kind}_epoch{epoch:03d}'
        source = ROOT / candidate['checkpoint']
        saved = torch.load(source, map_location='cpu', weights_only=False)
        require(saved['epoch'] == epoch and saved['kind'] == kind, 'Candidate identity differs')
        model = PhaseNPR().cuda()
        model.load_state_dict(saved['model'])
        recorded = {row['image_id']: row for row in numeric(read_csv(target / f'dev/{kind}/epoch{epoch:03d}.csv'))}
        probe = predict(model, probe_loader, forward_batch=4)
        difference = max(abs(row['logit'] - recorded[row['image_id']]['logit']) for row in probe)
        require(difference <= 1e-4, 'Candidate FP32 replay differs')
        tests = numeric(read_csv(target / f'test/{kind}/epoch{epoch:03d}.csv'))
        check_test(tests, template)
        test_probe = predict(model, loader(bridge.full.FullTest(read_csv(bridge.current.STATE / 'test_manifest.csv')[:8]), batch_size=8), forward_batch=4)
        test_map = {row['image_id']: row for row in tests}
        test_difference = max(abs(row['logit'] - test_map[row['image_id']]['logit']) for row in test_probe)
        require(test_difference <= 1e-4, 'Candidate test replay differs')
        submission = folder / f'submission_{variant}_{kind}_epoch{epoch:03d}_s17.csv'
        table(submission, [{'image_id': row['image_id'], 'label': row['prediction']} for row in tests])
        diagnostics = predict(model, diagnostic_loader)
        audit_rows = predict(model, audit_loader)
        table(folder / 'development_diagnostics.csv', diagnostics)
        table(folder / 'historical_audit.csv', audit_rows)
        groups = bridge.history.grouped_metrics(list(recorded.values()), development)
        save_json(folder / 'development_groups.json', groups)
        for condition in conditions:
            extra_metrics.append({'variant': variant, 'kind': kind, 'epoch': epoch, 'condition': condition,
                                  **independent_metrics([row for row in diagnostics if row['condition'] == condition])})
        receipt = {**candidate, 'passed': True, 'checkpoint_sha256': file_sha256(source),
                   'model_state_sha256': bridge.digest(saved['model']), 'submission': str(submission.relative_to(ROOT)),
                   'submission_sha256': file_sha256(submission), 'dev_probe_max_difference': difference,
                   'test_probe_max_difference': test_difference, 'historical_audit': independent_metrics(audit_rows),
                   'historical_audit_is_not_independent': True, 'competition_accuracy': None}
        save_json(folder / 'verification.json', receipt)
        receipts.append(receipt)
        del model, saved
        torch.cuda.empty_cache()
    last = torch.load(target / 'last.pt', map_location='cpu', weights_only=False)
    final_replay = []
    for kind, key in [('raw', 'model'), ('ema', 'ema')]:
        saved = torch.load(target / f'checkpoints/{kind}/epoch040.pt', map_location='cpu', weights_only=False)
        require(bridge.digest(saved['model']) == bridge.digest(last[key]), 'Last and epoch40 weights differ')
        model = PhaseNPR().cuda()
        model.load_state_dict(saved['model'])
        rows = predict(model, probe_loader, forward_batch=4)
        old = {row['image_id']: row for row in numeric(read_csv(target / f'dev/{kind}/epoch040.csv'))}
        difference = max(abs(row['logit'] - old[row['image_id']]['logit']) for row in rows)
        require(difference <= 1e-4, 'Final checkpoint replay differs')
        final_replay.append({'kind': kind, 'max_difference': difference, 'state_matches_last': True})
        del model, saved
        torch.cuda.empty_cache()
    del last
    inventory = []
    for epoch in range(1, 41):
        for kind in ('raw', 'ema'):
            source = target / f'checkpoints/{kind}/epoch{epoch:03d}.pt'
            saved = torch.load(source, map_location='cpu', weights_only=False)
            receipt = bridge.load_json(target / f'verification/{kind}/epoch{epoch:03d}.json')
            require(file_sha256(source) == receipt['checkpoint_sha256'] and bridge.digest(saved['model']) == receipt['model_state_sha256'],
                    'Checkpoint hash changed')
            raw = numeric(read_csv(target / f'dev/{kind}/epoch{epoch:03d}.csv'))
            require(len(raw) == 1200, 'Development row count differs')
            metrics = independent_metrics(raw)
            recorded = bridge.read_metrics(target / 'metrics.jsonl')[epoch - 1]['weights'][kind]['dev']
            require(all(abs(metrics[name] - recorded[name]) <= 1e-10 for name in metrics), 'Independent development metrics differ')
            tests = numeric(read_csv(target / f'test/{kind}/epoch{epoch:03d}.csv'))
            check_test(tests, template)
            require(file_sha256(target / f'test/{kind}/epoch{epoch:03d}.csv') == receipt['test_predictions_sha256'], 'Test prediction hash changed')
            inventory.append({'variant': variant, 'kind': kind, 'epoch': epoch, 'checkpoint': str(source.relative_to(ROOT)),
                              'sha256': receipt['checkpoint_sha256'], 'model_state_sha256': receipt['model_state_sha256']})
    table(STATE / f'checkpoint_manifest_{variant}.csv', inventory)
    table(STATE / f'final_conditions_{variant}.csv', extra_metrics)
    save_json(completed, {'passed': True, 'candidates': receipts, 'all80_checkpoint_and_prediction_hashes_verified': True,
              'final_epoch_replay': final_replay, 'test_statistics_used_for_selection': False, 'automatic_submission': False})
    event('delivery_completed', variant=variant, candidate_count=len(receipts), all80_verified=True)


def fuse_rows(left, right):
    lookup = {(row['image_id'], row['condition']): row for row in right}
    result = []
    for row in left:
        other = lookup.get((row['image_id'], row['condition']))
        if other is None:
            continue
        require(int(row['label']) == int(other['label']), 'Fusion label mismatch')
        probability = min(1 - 1e-15, max(1e-15, (float(row['probability']) + float(other['probability'])) / 2))
        logit = math.log(probability) - math.log1p(-probability)
        result.append({**row, 'probability': probability, 'logit': logit, 'prediction': int(probability >= 0.5)})
    return result


def fusion():
    output = STATE / 'F0'
    if (output / 'verification.json').exists():
        return
    first_raw = numeric(read_csv(INCUMBENT / 'dev/epoch034.csv'))
    second_root = ROOT / 'runs/AM1R1_FR_ferretnet_S_median3_native512_J0_s17'
    second_raw = numeric(read_csv(second_root / 'dev/epoch018.csv'))
    first_panel = numeric(read_csv(INCUMBENT / 'diagnostics/epoch034.csv'))
    second_panel = numeric(read_csv(ROOT / 'research/checkpoint_reselection_20261127/FR/epoch018/development_diagnostics.csv'))
    first_test = numeric(read_csv(ROOT / 'research/next_round_v3_20261126/delivery/GJ/all_epochs/epoch034/test_predictions.csv'))
    second_test = numeric(read_csv(ROOT / 'research/architecture_methods_v1_20261126/test_distribution_all_epochs/FR/epoch018/test_predictions.csv'))
    raw = fuse_rows(first_raw, second_raw)
    panel = fuse_rows(first_panel, second_panel)
    tests = fuse_rows(first_test, second_test)
    require(len(raw) == 1200 and len(tests) == 1000, 'Fusion coverage differs')
    check_test(tests, read_csv(DATA / 'sample_submission.csv'))
    table(output / 'development_predictions.csv', raw)
    table(output / 'development_panel.csv', panel)
    table(output / 'test_predictions.csv', tests)
    submission = output / 'submission_F0_GJ34_FR18_equal_probability.csv'
    table(submission, [{'image_id': row['image_id'], 'label': row['prediction']} for row in tests])
    metrics = []
    for name, rows in [('GJ34', first_raw), ('FR18', second_raw), ('F0', raw)]:
        metrics.append({'method': name, 'condition': 'native_dev1200', **independent_metrics(rows)})
    for condition in dict.fromkeys(row['condition'] for row in panel):
        for name, rows in [('GJ34', first_panel), ('FR18', second_panel), ('F0', panel)]:
            identities = {row['image_id'] for row in panel if row['condition'] == condition}
            chosen = [row for row in rows if row['condition'] == condition and row['image_id'] in identities]
            metrics.append({'method': name, 'condition': condition, **independent_metrics(chosen)})
    table(output / 'comparison.csv', metrics)
    save_json(output / 'verification.json', {'passed': True, 'weights': [0.5, 0.5], 'threshold': 0.5, 'new_training_updates': 0,
              'new_test_forward_passes': 0, 'raw_dev': independent_metrics(raw), 'predicted_AI': sum(row['prediction'] for row in tests),
              'submission': str(submission.relative_to(ROOT)), 'submission_sha256': file_sha256(submission),
              'competition_accuracy': None, 'test_statistics_used_for_weight_search': False})
    event('fixed_fusion_completed', raw_dev=independent_metrics(raw), competition_accuracy=None)


def queue(resume=False):
    with run_lock(STATE / 'queue'):
        if not (STATE / 'preflight.json').exists():
            prepare()
        diagnostic = phase_diagnostic()
        fusion()
        for variant in ('E0', 'E1', 'P1'):
            if variant == 'P1' and not diagnostic['P1_enabled']:
                event('P1_not_started', reason='No_phase_effect_above_repeat_error')
                continue
            train(variant, resume=resume)
            finalize(variant)
        status('completed', formal_updates=sum(bridge.load_json(folder / 'result.json')['global_step'] for folder in RUNS.values() if (folder / 'result.json').exists()))
        event('queue_completed', competition_improvement='UNKNOWN_until_manual_feedback')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('prepare', 'phase', 'fusion', 'train', 'finalize', 'queue'))
    parser.add_argument('--variant', choices=tuple(RUNS), default='E0')
    parser.add_argument('--resume', action='store_true')
    arguments = parser.parse_args()
    STATE.mkdir(parents=True, exist_ok=True)
    try:
        if arguments.command == 'prepare':
            prepare()
        elif arguments.command == 'phase':
            phase_diagnostic()
        elif arguments.command == 'fusion':
            fusion()
        elif arguments.command == 'train':
            train(arguments.variant, arguments.resume)
        elif arguments.command == 'finalize':
            finalize(arguments.variant)
        else:
            queue(arguments.resume)
    except BaseException as error:
        failure = {'at': bridge.timestamp(), 'command': arguments.command, 'variant': arguments.variant,
                   'error': repr(error), 'traceback': traceback.format_exc()}
        bridge.append_json(STATE / 'failures.jsonl', failure)
        save_json(STATE / 'failure_latest.json', failure)
        status('failed', error=repr(error))
        raise


if __name__ == '__main__':
    main()

import argparse
from collections import Counter, defaultdict
import copy
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
from PIL import Image
from scipy.optimize import minimize_scalar
from scipy.special import expit
import torch
from torch.nn import functional
from torch.utils.data import DataLoader, Dataset, Sampler

import robust_v3 as core
from robust_v3_data import jpeg, normalize, resize_restore, collate_evaluation, collate_training
from src.data import sample_rng, to_tensor


ROOT = core.ROOT
STATE = ROOT / 'research/diagnosis_v1'
REFERENCE = 'V3_npr_q75_scale_group32_js_s17'
VARIANTS = {'D1': ('mixed', 'A'), 'D2': ('exclude512', 'A'), 'D3': ('mixed', 'B'), 'D4': ('exclude512', 'B')}
PRED_FIELDS = ['image_id', 'group_id', 'label', 'width', 'height', 'condition', 'view_count', 'logit', 'prediction']
SIZE_QUOTAS = {128: 218, 256: 654, 512: 658, 1024: 215}


def require(condition, message):
    core.require(condition, message)


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def write_csv(path, fields, rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    core.atomic_bytes(path, stream.getvalue().encode('utf-8'))


def id_hash(image_id):
    return hashlib.sha256(('DG1/17/' + image_id).encode()).hexdigest()


def ordered(rows):
    return sorted(rows, key=lambda row: (id_hash(row['image_id']), row['image_id']))


def size_band(row):
    longest = max(int(row['width']), int(row['height']))
    return next((index for index, limit in enumerate((384, 512, 768)) if longest <= limit), 3)


def stratified_take(rows, count):
    groups = defaultdict(list)
    for row in rows:
        groups[size_band(row)].append(row)
    quotas = {key: count * len(group) // len(rows) for key, group in groups.items()}
    ranking = sorted(groups, key=lambda key: (-(count * len(groups[key]) % len(rows)), key))
    for key in ranking[:count - sum(quotas.values())]:
        quotas[key] += 1
    return sorted([row for key in sorted(groups) for row in ordered(groups[key])[:quotas[key]]], key=lambda row: row['image_id'])


def eligible(row):
    return min(int(row['width']), int(row['height'])) >= 128


def split_rows(coverage):
    require(coverage in {'mixed', 'exclude512', 'dev'}, 'Unknown split')
    return read_csv(STATE / 'splits' / f'{coverage}.csv')


def dependencies():
    paths = [Path(__file__), ROOT / 'scripts/diagnosis_v1_checks.py', ROOT / 'scripts/robust_v3.py',
             ROOT / 'scripts/robust_v3_data.py', ROOT / 'scripts/canonical95.py', ROOT / 'splits/manifest.csv',
             ROOT / 'research/debias_v5/content/annotations.csv', STATE / 'protocol.json']
    paths += sorted((ROOT / 'src').rglob('*.py'))
    paths += sorted((STATE / 'splits').glob('*.csv'))
    return {str(path.relative_to(ROOT)): core.file_sha256(path) for path in paths}


def validate_sources(expected=None):
    expected = expected or core.load_json(STATE / 'dependencies.json')
    require(dependencies() == expected, 'Frozen diagnosis sources, splits or protocol changed')


def protocol_value():
    return {'id': 'PJ3_DG1_20261124', 'objective': 'Distinguish image-group coverage and JPEG/crop processing dependence before choosing a baseline',
            'seed': 17, 'initial_runs': ['D1', 'D2'], 'conditional_runs': ['D3', 'D4'], 'maximum_full_runs': 4,
            'variants': VARIANTS, 'train_originals_each_class': 1745, 'mixed_fake_size_quotas': SIZE_QUOTAS,
            'dev_images': 1200, 'primary_dev_images': 1184, 'primary_real': 584, 'primary_fake512': 218, 'primary_fake_other': 382,
            'original_train_only': True, 'audit_used': False, 'test_fit': False, 'pretrained': False, 'external_images': False,
            'model': 'NPR, GN32, seed17 random initialization', 'blocks': 150, 'steps_per_block': 175,
            'batch_originals': 32, 'views': 2, 'exposures_per_class_per_block': 2800, 'evaluation_interval_steps': 875,
            'primary_step': 26250, 'direction_check_step': 17500, 'optimizer': 'AdamW', 'learning_rate': 3e-4,
            'minimum_learning_rate': 1e-6, 'weight_decay': 1e-4, 'warmup_steps': 875, 'gradient_clip': 10,
            'loss': 'original v3 dual-view BCE plus original JS schedule', 'scales_per_class_per_batch': {'1': 8, '0.75': 4, '0.5': 4},
            'geometry': 'native128; coordinates from stable ID/block/occurrence; identical across views and entries; flip after encoding',
            'entry_A': 'whole image JPEG75 420 then crop; flip after crop', 'entry_B': 'same raw region then JPEG75 420; flip after encoding',
            'small_dev_policy': '16 real images separately reported; enlarge once before either entry, excluded from primary analysis',
            'training_precision': 'BF16, deterministic cuDNN; original matmul TF32 setting', 'evaluation_precision': 'FP32, TF32 disabled',
            'coverage_support': {'fake512_recall_gain': 0.10, 'fake512_auc_gain': 0.05, 'specificity_recall_gain_over_other': 0.05,
                                 'same_positive_direction_at_17500': True},
            'append_trigger': 'coverage support OR one core model has A-to-B AUC drop >=.05 AND BAcc drop >=.10 on primary_all',
            'interaction_support': {'coverage_gap_reduction_recall': 0.05, 'D4_minus_D2_fake512_bacc': 0.05,
                                    'D4_minus_D2_fake512_auc': 0.03, 'D3_minus_D1_all_bacc_floor': -0.03,
                                    'D3_minus_D1_all_auc_floor': -0.02},
            'bootstrap': {'repetitions': 2000, 'seed': 17, 'paired': True, 'strata': 'real long-edge bands; fake original dimension',
                          'scope': 'image sampling conditional on fixed models, not training-seed uncertainty'},
            'crossfit_calibration': 'dev-only 2fold class/group hash stratification; one bounded logit offset [-20,20] fitted by BCE on opposite fold; never test',
            'submission_pairs': {'two_runs': ['D1', 'D2'], 'four_runs': ['D1', 'D3']},
            'submission_policy': 'fixed26250; respective native entry; mean patch logits; FP32; threshold0.5; manual upload; no performance gate',
            'monitor_minutes': 20, 'timeout_hours_per_run': 12, 'historical_best_ensemble': 0.611,
            'score_reference_single': 0.589, 'score_previous_content_candidate': 0.599,
            'limits': '512 is an observed export/size group, not a verified generator; all dev historically explored; group composition is not fully content-controlled'}


def image_path(row, purpose='train'):
    path = (ROOT / 'data' / row['image_path']).resolve()
    allowed = (ROOT / 'data/dataset' / ('test' if purpose == 'test' else 'train')).resolve()
    require(path.is_relative_to(allowed) and path.is_file(), 'Image outside declared purpose')
    return path


def geometry(image, row, block=None, occurrence=0):
    upsampled = min(image.size) < 128
    if upsampled:
        factor = 128 / min(image.size)
        image = image.resize((max(128, math.ceil(image.width * factor)), max(128, math.ceil(image.height * factor))), Image.Resampling.BILINEAR)
    remaining_x, remaining_y = image.width - 128, image.height - 128
    if block is None:
        coordinates = list(dict.fromkeys([(remaining_x // 2, remaining_y // 2), (0, 0), (remaining_x, 0), (0, remaining_y), (remaining_x, remaining_y)]))
        return image, coordinates, False, upsampled
    random = sample_rng(17, block, int(id_hash(row['image_id'])[:8], 16), occurrence + 7000)
    flipped = bool(random.random() < 0.5)
    coordinates = [(int(random.integers(remaining_x + 1)), int(random.integers(remaining_y + 1)))]
    return image, coordinates, flipped, upsampled


def encode_views(image, coordinates, entry, flipped=False):
    require(entry in {'A', 'B'}, 'Unknown entry')
    working = jpeg(image, 75) if entry == 'A' else image
    patches = []
    for left, top in coordinates:
        patch = working.crop((left, top, left + 128, top + 128))
        if entry == 'B':
            patch = jpeg(patch, 75)
        if flipped:
            patch = patch.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        patches.append(torch.from_numpy(np.asarray(patch, dtype=np.uint8).copy()).permute(2, 0, 1))
    return torch.stack(patches)


class ExposureSampler(Sampler):
    def __init__(self, rows, block=0):
        self.rows, self.block = rows, block
        self.classes = [[index for index, row in enumerate(rows) if int(row['label']) == label] for label in (0, 1)]
        require(all(len(indices) == 1745 for indices in self.classes), 'Expected1745 per class')

    def __len__(self):
        return 175

    def batches(self):
        sequences = []
        for label, indices in enumerate(self.classes):
            random = sample_rng(17, self.block, label, 6100)
            sequence = []
            while len(sequence) < 2800:
                sequence.extend(random.permutation(indices).tolist())
            sequences.append(sequence[:2800])
        occurrences = Counter()
        result = []
        for batch_index in range(175):
            batch = []
            for label in (0, 1):
                scales = np.array([1.0] * 8 + [0.75] * 4 + [0.5] * 4)
                scales = scales[sample_rng(17, self.block, batch_index, 4300 + label).permutation(16)]
                for position, index in enumerate(sequences[label][batch_index * 16:(batch_index + 1) * 16]):
                    occurrence = occurrences[index]
                    occurrences[index] += 1
                    batch.append((index, self.block, occurrence, float(scales[position])))
            result.append(batch)
        return result

    def __iter__(self):
        yield from self.batches()

    def fingerprints(self):
        batches = self.batches()
        real_ids = [[self.rows[key[0]]['image_id'] for key in batch[:16]] for batch in batches]
        ids = [[self.rows[key[0]]['image_id'] for key in batch] for batch in batches]
        treatments = [[(key[1], key[2], key[3]) for key in batch] for batch in batches]
        counts = Counter(self.rows[key[0]]['image_id'] for batch in batches for key in batch)
        return {'order_sha256': core.digest(ids), 'real_order_sha256': core.digest(real_ids),
                'scale_quota_sha256': core.digest([[key[3] for key in batch] for batch in batches]),
                'treatment_sha256': core.digest(treatments), 'unique_images': len(counts),
                'exposure_histogram': dict(Counter(counts.values())), 'exposure_counts_sha256': core.digest(dict(sorted(counts.items())))}


class TrainingDataset(Dataset):
    def __init__(self, rows, entry):
        require(all(row['split'] == 'train' and eligible(row) for row in rows), 'Invalid fit data')
        self.rows, self.entry = rows, entry

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        index, block, occurrence, scale = key
        row = self.rows[index]
        with Image.open(image_path(row)) as source:
            original = source.convert('RGB')
        image, coordinates, flipped, upsampled = geometry(original, row, block, occurrence)
        require(not upsampled, 'Fit unexpectedly needs interpolation')
        anchor = encode_views(image, coordinates, self.entry, flipped)[0].float().div_(255)
        if scale == 1:
            strong = anchor.clone()
        else:
            strong = encode_views(resize_restore(image, scale), coordinates, self.entry, flipped)[0].float().div_(255)
        return {'images': torch.stack([anchor, strong]), 'label': int(row['label']), 'image_id': row['image_id']}


class EvaluationDataset(Dataset):
    def __init__(self, rows, entry, purpose='dev'):
        self.rows, self.entry, self.purpose = rows, entry, purpose
        require(entry in {'A', 'B'}, 'Invalid entry')
        require(all(row['split'] == purpose for row in rows), 'Evaluation split mismatch')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(image_path(row, self.purpose)) as source:
            image, positions, _, _ = geometry(source.convert('RGB'), row)
        tensors = encode_views(image, positions, self.entry).float().div_(255)
        return {'images': tensors, 'label': int(row.get('label', -1)), 'image_id': row['image_id'],
                'group_id': row['group_id'], 'condition': self.entry}


class CachedEvaluation(Dataset):
    def __init__(self, entry):
        self.directory = STATE / 'cache' / entry
        self.rows = core.load_json(self.directory / 'items.json')
        self.pixels = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if self.pixels is None:
            self.pixels = np.load(self.directory / 'pixels.npy', mmap_mode='r')
        row = self.rows[index]
        return {'images': torch.from_numpy(self.pixels[index, :row['view_count']].copy()).float().div_(255),
                'label': int(row['label']), 'image_id': row['image_id'], 'group_id': row['group_id'], 'condition': row['condition']}


def setup(evaluation=False):
    core.setup(17)
    torch.backends.cuda.matmul.allow_tf32 = not evaluation
    torch.backends.cudnn.allow_tf32 = not evaluation


def evaluation_loader(dataset, workers=4):
    return DataLoader(dataset, batch_size=16, shuffle=False, num_workers=workers, persistent_workers=workers > 0,
                      pin_memory=True, collate_fn=collate_evaluation, generator=torch.Generator().manual_seed(20017))


def evaluate(model, loader, rows):
    model.eval()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    metadata = {row['image_id']: row for row in rows}
    predictions = []
    before = core.legacy.state_hash(model)
    with torch.inference_mode():
        for batch in loader:
            images = normalize(batch['images'].cuda(non_blocking=True))
            outputs = torch.cat([model(images[start:start + 64]).float().flatten() for start in range(0, len(images), 64)])
            logits = torch.zeros(len(batch['image_ids']), device='cuda')
            logits.index_add_(0, batch['owners'].cuda(), outputs)
            logits /= batch['counts'].cuda()
            for index, logit in enumerate(logits.cpu().tolist()):
                require(math.isfinite(logit), 'Nonfinite evaluation')
                row = metadata[batch['image_ids'][index]]
                predictions.append({'image_id': row['image_id'], 'group_id': row['group_id'], 'label': int(row.get('label', -1)),
                                    'width': int(row['width']), 'height': int(row['height']), 'condition': batch['conditions'][index],
                                    'view_count': int(batch['counts'][index]), 'logit': logit, 'prediction': int(logit >= 0)})
    require(before == core.legacy.state_hash(model), 'Evaluation mutated model')
    require(len(predictions) == len(metadata) and {row['image_id'] for row in predictions} == set(metadata), 'Evaluation coverage mismatch')
    return predictions


def metric_values(rows):
    require(rows, 'Empty metric subset')
    labels = np.array([int(row['label']) for row in rows])
    logits = np.array([float(row['logit']) for row in rows])
    require(np.isfinite(logits).all(), 'Nonfinite metric input')
    if len(set(labels.tolist())) == 1:
        return {'images': len(rows), 'label': int(labels[0]), 'recall': float(np.mean((logits >= 0) == labels))}
    result = core.legacy.metric_values(labels, logits)
    result['balanced_accuracy'] = (result['real_recall'] + result['fake_recall']) / 2
    return result


def subsets(rows):
    primary = [row for row in rows if eligible(row)]
    real = [row for row in primary if int(row['label']) == 0]
    fake = [row for row in primary if int(row['label']) == 1]
    result = {'all1200': rows, 'primary_all': primary,
              'primary_512': real + [row for row in fake if int(row['width']) == 512],
              'primary_other': real + [row for row in fake if int(row['width']) != 512],
              'small_real_supplement': [row for row in rows if not eligible(row)]}
    result.update({f'fake_{dimension}': [row for row in fake if int(row['width']) == dimension] for dimension in SIZE_QUOTAS})
    return {name: group for name, group in result.items() if group}


def summarize(rows):
    return {name: metric_values(group) for name, group in subsets(rows).items()}


def make_cache():
    rows = split_rows('dev')
    for entry in ('A', 'B'):
        directory = STATE / 'cache' / entry
        directory.mkdir(parents=True, exist_ok=True)
        if (directory / 'receipt.json').exists():
            receipt = core.load_json(directory / 'receipt.json')
            require(receipt['pixels_sha256'] == core.file_sha256(directory / 'pixels.npy'), 'Evaluation cache changed')
            require(receipt['items_sha256'] == core.file_sha256(directory / 'items.json'), 'Cache metadata changed')
            continue
        pixels = np.lib.format.open_memmap(directory / 'pixels.npy', mode='w+', dtype=np.uint8, shape=(len(rows), 5, 3, 128, 128))
        metadata = []
        for index, row in enumerate(rows):
            with Image.open(image_path(row)) as source:
                image, positions, _, upsampled = geometry(source.convert('RGB'), row)
            values = encode_views(image, positions, entry)
            pixels[index, :len(values)] = values.numpy()
            if len(values) < 5:
                pixels[index, len(values):] = values[:1].numpy()
            metadata.append({**row, 'condition': entry, 'view_count': len(values), 'coordinates': positions, 'upsampled': upsampled,
                             'view_pixels_sha256': hashlib.sha256(values.numpy().tobytes()).hexdigest()})
        pixels.flush()
        del pixels
        core.atomic_json(directory / 'items.json', metadata)
        core.immutable_json(directory / 'receipt.json', {'pixels_sha256': core.file_sha256(directory / 'pixels.npy'),
                            'items_sha256': core.file_sha256(directory / 'items.json'), 'split_sha256': core.file_sha256(STATE / 'splits/dev.csv')})


def crossfit_offset(rows):
    primary = [row for row in rows if eligible(row)]
    strata = defaultdict(list)
    for row in primary:
        key = ('real', size_band(row)) if int(row['label']) == 0 else ('fake', int(row['width']))
        strata[key].append(row)
    folds = {}
    for group in strata.values():
        for index, row in enumerate(ordered(group)):
            folds[row['image_id']] = index % 2
    predictions, offsets = [], []
    for fold in (0, 1):
        fit = [row for row in primary if folds[row['image_id']] != fold]
        held = [row for row in primary if folds[row['image_id']] == fold]
        labels = np.array([int(row['label']) for row in fit])
        logits = np.array([float(row['logit']) for row in fit])
        optimized = minimize_scalar(lambda offset: np.mean(np.logaddexp(0, logits + offset) - labels * (logits + offset)),
                                    bounds=(-20, 20), method='bounded', options={'xatol': 1e-9})
        require(optimized.success and math.isfinite(optimized.x), 'Offset diagnosis failed')
        offsets.append({'held_fold': fold, 'offset_fitted_on_opposite_fold': float(optimized.x), 'fit_images': len(fit), 'held_images': len(held)})
        predictions += [{**row, 'logit': float(row['logit']) + float(optimized.x), 'prediction': int(float(row['logit']) + optimized.x >= 0)} for row in held]
    return {'raw': metric_values(primary), 'crossfit_offset': metric_values(predictions), 'fold_offsets': offsets,
            'dev_only_diagnostic_not_test_threshold': True}


def stage_zero():
    target = STATE / 'stage0'
    if (target / 'summary.json').exists():
        return
    path = ROOT / 'runs' / REFERENCE / 'best.pt'
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    setup(True)
    model = core.build(checkpoint['config']).cuda()
    model.load_state_dict(checkpoint['model'], strict=True)
    all_rows = split_rows('dev')
    entries = {}
    for entry in ('A', 'B'):
        predictions = evaluate(model, evaluation_loader(CachedEvaluation(entry)), all_rows)
        write_csv(target / f'reference_{entry}.csv', PRED_FIELDS, predictions)
        entries[entry] = {'metrics': summarize(predictions), 'dev_only_crossfit_offset': crossfit_offset(predictions)}
    old_fp32 = read_csv(ROOT / 'research/content_condition_v1/final/reference_dev_fp32.csv')
    expected = {row['image_id']: row for row in old_fp32 if row['condition'] == 'identity'}
    actual = read_csv(target / 'reference_A.csv')
    differences = [abs(float(row['logit']) - float(expected[row['image_id']]['logit'])) for row in actual if eligible(row)]
    require(max(differences) < 1e-4, 'Stage0 original pipeline replay mismatch')
    legacy_paths = ['analysis/root_cause_audit_20261123/grid_control.json', 'analysis/root_cause_audit_20261123/shortcut_probes.json',
                    'analysis/root_cause_audit_20261123/architecture_and_phase.json', 'research/debias_v5/cross_entry/summary.json',
                    'research/debias_v6/summary.json', 'analysis/test_distribution_20261123/statistics_summary.json',
                    'research/content_condition_v1/feedback_20261124/feedback_analysis.json']
    core.immutable_json(target / 'summary.json', {'reference': REFERENCE, 'checkpoint_sha256': core.file_sha256(path),
                         'entries': entries, 'primary_A_replay_max_difference': max(differences),
                         'existing_evidence': {name: core.file_sha256(ROOT / name) for name in legacy_paths},
                         'scope': 'dev only; fixed weights; old complementary treatment experiments reused with their original cohorts',
                         'entry_limits': 'Identical native regions and encoding count; JPEG block phase AND edge coding context differ',
                         'new_training': False, 'test_images_used': False})
    del model
    torch.cuda.empty_cache()


def prepare():
    require(not STATE.exists(), 'Diagnosis preparation already exists')
    train = core.split_rows('train')
    dev = core.split_rows('dev')
    require(len(train) == 5600 and len(dev) == 1200, 'Original split differs')
    real = stratified_take([row for row in train if row['label'] == '0' and eligible(row)], 1745)
    fake = [row for row in train if row['label'] == '1']
    mixed = real + [row for dimension, count in SIZE_QUOTAS.items() for row in ordered([item for item in fake if int(item['width']) == dimension])[:count]]
    excluded = real + [row for row in fake if int(row['width']) != 512]
    require(len(mixed) == len(excluded) == 3490, 'Wrong fit sizes')
    originals = {row['image_id']: row for row in core.load_json(ROOT / 'analysis/data_audit/training_image_metadata.json')['records']}
    checked = {}
    for row in train + dev:
        original = originals[row['image_id']]
        require(int(row['label']) == int(original['label']), 'Original label mapping changed')
        require(int(row['width']) == original['width'] and int(row['height']) == original['height'], 'Original dimensions changed')
        require(core.file_sha256(image_path(row)) == original['file_sha256'], 'Original file identity changed')
        checked[row['image_id']] = original['file_sha256']
    dev_ids = {row['image_id'] for row in dev}
    require(not dev_ids & {row['image_id'] for row in mixed + excluded}, 'Fit/dev overlap')
    train_groups = {row['group_id'] for row in train}
    require(not train_groups & {row['group_id'] for row in dev}, 'Duplicate group overlap')
    require(len([row for row in dev if eligible(row)]) == 1184, 'Primary dev definition differs')
    STATE.mkdir(parents=True)
    fields = list(train[0])
    for name, rows in (('mixed', mixed), ('exclude512', excluded), ('dev', dev)):
        write_csv(STATE / 'splits' / f'{name}.csv', fields, sorted(rows, key=lambda row: row['image_id']))
    core.immutable_json(STATE / 'protocol.json', protocol_value())
    core.immutable_json(STATE / 'dependencies.json', dependencies())
    core.immutable_json(STATE / 'raw_identity.json', {'train_dev_files_checked': len(checked), 'files': checked})
    core.atomic_json(STATE / 'handoff.json', {'state': 'prepared', 'next': 'preflight then stage0 then D1/D2', 'full_runs_used': 0})
    print(json.dumps({'event': 'prepared', 'fit_each': 3490, 'dev': len(dev), 'primary_dev': 1184}), flush=True)


def configuration(variant):
    coverage, entry = VARIANTS[variant]
    return {'run_id': f'DG1_{variant}_s17', 'variant': variant, 'coverage': coverage, 'entry': entry,
            'seed': 17, 'model': 'npr', 'norm': 'group32', 'learning_rate': 3e-4, 'minimum_learning_rate': 1e-6,
            'weight_decay': 1e-4, 'total_steps': 26250, 'warmup_steps': 875, 'dependencies': core.load_json(STATE / 'dependencies.json'),
            'runtime': core.runtime(), 'initialization': 'random; no checkpoint initialization'}


def snapshot_sources(directory, config):
    for name, checksum in config['dependencies'].items():
        require(core.file_sha256(ROOT / name) == checksum, 'Snapshot dependency changed')
        core.atomic_bytes(directory / 'source_snapshot' / name, (ROOT / name).read_bytes())


def status(phase, **values):
    value = {'phase': phase, 'time': core.now(), 'pid': os.getpid(), **values}
    core.atomic_json(STATE / 'status.json', value)
    return value


def train(variant):
    validate_sources()
    config = configuration(variant)
    directory = ROOT / 'runs' / config['run_id']
    if (directory / 'result.json').exists():
        require(core.load_json(directory / 'result.json')['config'] == config, 'Completed run config differs')
        return
    setup()
    rows = split_rows(config['coverage'])
    model = core.build(config).cuda()
    initial_hash = core.legacy.state_hash(model)
    reference_environment = core.load_json(ROOT / 'runs' / REFERENCE / 'environment.json')
    require(initial_hash == reference_environment['initial_weights_sha256'], 'Original seed17 initialization differs')
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sampler = ExposureSampler(rows)
    generator = torch.Generator().manual_seed(10017)
    loader = DataLoader(TrainingDataset(rows, config['entry']), batch_sampler=sampler, num_workers=4,
                        persistent_workers=True, pin_memory=True, collate_fn=collate_training, generator=generator)
    eval_loaders = {entry: evaluation_loader(CachedEvaluation(entry)) for entry in ('A', 'B')}
    start_block, wall_offset = 0, 0.0
    last = directory / 'last.pt'
    if last.exists():
        saved = torch.load(last, map_location='cpu', weights_only=False)
        require(saved['config'] == config and saved['initial_hash'] == initial_hash, 'Resume identity mismatch')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        core.legacy.restore_rng(saved['rng'])
        generator.set_state(saved['generator'])
        start_block, wall_offset = saved['block'], saved['wall_seconds']
        metrics_path = directory / 'metrics.jsonl'
        history = {record['block']: record for record in [json.loads(line) for line in metrics_path.read_text(encoding='utf-8').splitlines()] if record['block'] <= start_block}
        history[start_block] = saved['record']
        core.atomic_bytes(metrics_path, ('\n'.join(json.dumps(history[key], ensure_ascii=False) for key in sorted(history)) + '\n').encode('utf-8'))
    else:
        require(not directory.exists(), 'Run directory exists without resumable checkpoint')
        core.immutable_json(directory / 'config.json', config)
        core.immutable_json(directory / 'environment.json', {'initial_hash': initial_hash, 'parameters': sum(value.numel() for value in model.parameters()),
                              'train_images': len(rows), 'gpu': torch.cuda.get_device_name(0), 'pretrained': None, 'time': core.now()})
        snapshot_sources(directory, config)
    started, last_monitor = time.monotonic(), time.monotonic()
    status('train', variant=variant, block=start_block, step=start_block * 175)
    print(json.dumps({'event': 'start', 'variant': variant, 'resume_block': start_block}), flush=True)
    for block in range(start_block, 150):
        require(wall_offset + time.monotonic() - started < 12 * 3600, 'Run exceeded frozen time limit')
        block_started = time.monotonic()
        sampler.block = block
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        model.train()
        totals = {'loss': 0.0, 'bce': 0.0, 'js': 0.0, 'correct': 0, 'images': 0}
        for batch_index, batch in enumerate(loader):
            step = block * 175 + batch_index
            rate = core.legacy.learning_rate(config, step, 26250, 875)
            for group in optimizer.param_groups:
                group['lr'] = rate
            optimizer.zero_grad(set_to_none=True)
            images = normalize(batch['images'].flatten(0, 1).cuda(non_blocking=True))
            labels = batch['labels'].cuda(non_blocking=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(images).reshape(32, 2).float()
            bce = functional.binary_cross_entropy_with_logits(logits, labels[:, None].expand_as(logits))
            js = core.js_divergence(logits)
            loss = bce + core.js_weight(block + 1) * js
            require(torch.isfinite(loss).item(), 'Nonfinite training loss')
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
            optimizer.step()
            for name, value in (('loss', loss), ('bce', bce), ('js', js)):
                totals[name] += float(value.detach()) * 32
            totals['correct'] += int(((logits.detach().mean(1) >= 0) == labels.bool()).sum())
            totals['images'] += 32
            if block == 0 and batch_index == 0:
                core.immutable_json(directory / 'first_batch.json', {'loss': float(loss.detach()), 'gradient_norm': float(gradient),
                                    'labels': batch['labels'].tolist(), 'image_ids': batch['image_ids'], 'finite': True})
                print(json.dumps({'event': 'first_batch_passed', 'variant': variant, 'loss': float(loss.detach()), 'gradient_norm': float(gradient)}), flush=True)
            if time.monotonic() - last_monitor >= 1200:
                value = status('train', variant=variant, block=block + 1, step=step + 1, loss=float(loss.detach()), gradient_norm=float(gradient))
                core.append_json(STATE / 'monitor_20min.jsonl', value)
                print(json.dumps({'event': 'monitor_20min', **value}), flush=True)
                last_monitor = time.monotonic()
        require(totals['images'] == 5600, 'Block exposure count differs')
        completed_block, completed_step = block + 1, (block + 1) * 175
        evaluation = None
        if completed_block % 5 == 0:
            status('evaluation', variant=variant, block=completed_block, step=completed_step)
            evaluation = {}
            for entry, eval_loader in eval_loaders.items():
                predictions = evaluate(model, eval_loader, split_rows('dev'))
                evaluation[entry] = summarize(predictions)
                write_csv(directory / 'evaluations' / f'step_{completed_step:06d}_{entry}.csv', PRED_FIELDS, predictions)
            print(json.dumps({'event': 'evaluation', 'variant': variant, 'step': completed_step, 'primary': {key: value['primary_all'] for key, value in evaluation.items()}}), flush=True)
        record = {'block': completed_block, 'step': completed_step, 'time': core.now(), 'images': totals['images'], 'views': totals['images'] * 2,
                  'training': {key: totals[key] / totals['images'] for key in ('loss', 'bce', 'js')},
                  'train_accuracy': totals['correct'] / totals['images'], 'js_weight': core.js_weight(completed_block), 'learning_rate': rate,
                  'sampling': sampler.fingerprints(), 'evaluation': evaluation, 'block_seconds': time.monotonic() - block_started,
                  'wall_seconds': wall_offset + time.monotonic() - started}
        saved = {'config': config, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'rng': core.legacy.rng_state(),
                 'generator': generator.get_state(), 'block': completed_block, 'initial_hash': initial_hash,
                 'wall_seconds': record['wall_seconds'], 'record': record}
        core.legacy.atomic_checkpoint(last, saved)
        if completed_step in (17500, 26250):
            core.legacy.atomic_checkpoint(directory / f'step_{completed_step:06d}.pt', {'config': config, 'model': model.state_dict(),
                                         'initial_hash': initial_hash, 'step': completed_step, 'evaluation': evaluation})
        core.append_json(directory / 'metrics.jsonl', record)
        status('train', variant=variant, block=completed_block, step=completed_step)
    validate_sources()
    core.immutable_json(directory / 'result.json', {'state': 'completed', 'config': config, 'steps': 26250,
                         'initial_hash': initial_hash, 'wall_seconds': wall_offset + time.monotonic() - started, 'time': core.now(),
                         'fixed_steps_only': True, 'test_used': False})
    core.append_json(STATE / 'attempt_ledger.jsonl', {'variant': variant, 'run_id': config['run_id'], 'coverage': config['coverage'],
                     'entry': config['entry'], 'wall_seconds': core.load_json(directory / 'result.json')['wall_seconds'], 'state': 'completed'})
    print(json.dumps({'event': 'completed', 'variant': variant}), flush=True)
    del loader, eval_loaders, model, optimizer
    torch.cuda.empty_cache()


def predictions_for(variant, entry, step=26250):
    rows = read_csv(ROOT / 'runs' / configuration(variant)['run_id'] / 'evaluations' / f'step_{step:06d}_{entry}.csv')
    for row in rows:
        for field in ('label', 'width', 'height', 'prediction', 'view_count'):
            row[field] = int(row[field])
        row['logit'] = float(row['logit'])
    return rows


def coverage_effect(entry, first='D1', second='D2', step=26250):
    included = summarize(predictions_for(first, entry, step))
    excluded = summarize(predictions_for(second, entry, step))
    gain512 = included['primary_512']['fake_recall'] - excluded['primary_512']['fake_recall']
    gain_other = included['primary_other']['fake_recall'] - excluded['primary_other']['fake_recall']
    auc_gain = included['primary_512']['auc'] - excluded['primary_512']['auc']
    return {'fake512_recall_gain': gain512, 'other_fake_recall_gain': gain_other, 'specificity_gain': gain512 - gain_other,
            'fake512_auc_gain': auc_gain, 'criteria_met': gain512 >= 0.10 and auc_gain >= 0.05 and gain512 - gain_other >= 0.05}


def decide():
    if (STATE / 'conditional_decision.json').exists():
        return core.load_json(STATE / 'conditional_decision.json')
    effect = coverage_effect('A')
    direction = coverage_effect('A', step=17500)
    coverage_supported = effect['criteria_met'] and direction['fake512_recall_gain'] > 0 and direction['fake512_auc_gain'] > 0 and direction['specificity_gain'] > 0
    entry_drops = {}
    for variant in ('D1', 'D2'):
        entry_a = summarize(predictions_for(variant, 'A'))['primary_all']
        entry_b = summarize(predictions_for(variant, 'B'))['primary_all']
        entry_drops[variant] = {'auc_drop': entry_a['auc'] - entry_b['auc'],
                               'bacc_drop': entry_a['balanced_accuracy'] - entry_b['balanced_accuracy']}
    processing_trigger = any(value['auc_drop'] >= 0.05 and value['bacc_drop'] >= 0.10 for value in entry_drops.values())
    result = {'coverage_effect': effect, 'direction_17500': direction, 'coverage_supported': coverage_supported,
              'A_to_B_entry_drops': entry_drops, 'processing_trigger': processing_trigger,
              'append_D3_D4': coverage_supported or processing_trigger, 'rules_changed_after_results': False, 'time': core.now()}
    core.immutable_json(STATE / 'conditional_decision.json', result)
    print(json.dumps({'event': 'conditional_decision', **result}), flush=True)
    return result


def bootstrap_pair(first, second, subset_name):
    first_map = {row['image_id']: row for row in subsets(first)[subset_name]}
    second_map = {row['image_id']: row for row in subsets(second)[subset_name]}
    require(set(first_map) == set(second_map), 'Bootstrap pair IDs differ')
    ids = sorted(first_map)
    labels = np.array([int(first_map[key]['label']) for key in ids])
    first_logits = np.array([float(first_map[key]['logit']) for key in ids])
    second_logits = np.array([float(second_map[key]['logit']) for key in ids])
    strata = defaultdict(list)
    for index, key in enumerate(ids):
        row = first_map[key]
        group = ('real', size_band(row)) if int(row['label']) == 0 else ('fake', int(row['width']))
        strata[group].append(index)
    random = np.random.default_rng(17)
    differences = []
    def values(logits, current_labels):
        real = np.sort(logits[current_labels == 0])
        fake = logits[current_labels == 1]
        lower = np.searchsorted(real, fake, side='left')
        upper = np.searchsorted(real, fake, side='right')
        auc = np.sum(lower + 0.5 * (upper - lower)) / (len(real) * len(fake))
        real_recall, fake_recall = np.mean(real < 0), np.mean(fake >= 0)
        return np.array([auc, (real_recall + fake_recall) / 2, real_recall, fake_recall])
    for iteration in range(2000):
        indices = np.concatenate([random.choice(group, size=len(group), replace=True) for group in strata.values()])
        differences.append(values(first_logits[indices], labels[indices]) - values(second_logits[indices], labels[indices]))
    estimates = values(first_logits, labels) - values(second_logits, labels)
    limits = np.quantile(np.stack(differences), [0.025, 0.975], axis=0)
    return {name: {'difference': float(estimates[index]), 'percentile95': limits[:, index].tolist()}
            for index, name in enumerate(('auc', 'balanced_accuracy', 'real_recall', 'fake_recall'))}


def export_submissions(variants):
    target = STATE / 'submissions'
    if (target / 'receipt.json').exists():
        receipt = core.load_json(target / 'receipt.json')
        require(set(receipt['models']) == set(variants), 'Existing submission variants differ')
        for variant in variants:
            require(core.file_sha256(target / f'submission_{variant}_s17_step26250.csv') == receipt['models'][variant]['submission_sha256'], 'Existing submission changed')
        return
    template = ROOT / 'data/sample_submission.csv'
    ids = [row['image_id'] for row in read_csv(template)]
    require(len(ids) == len(set(ids)) == 1000 and all(Path(name).name == name for name in ids), 'Invalid template IDs')
    frozen = {variant: core.file_sha256(ROOT / 'runs' / configuration(variant)['run_id'] / 'step_026250.pt') for variant in variants}
    freeze_path = target / 'freeze_before_test.json'
    if freeze_path.exists():
        freeze = core.load_json(freeze_path)
        require(freeze['checkpoint_hashes'] == frozen and freeze['variants'] == variants and freeze['template_sha256'] == core.file_sha256(template), 'Prior test freeze differs')
    else:
        core.immutable_json(freeze_path, {'variants': variants, 'checkpoint_hashes': frozen, 'step': 26250,
                             'threshold': 0.5, 'template_sha256': core.file_sha256(template), 'time': core.now(), 'selection_from_local_scores': False})
    rows = []
    for image_id in ids:
        row = {'image_id': image_id, 'group_id': image_id, 'image_path': 'dataset/test/' + image_id, 'split': 'test', 'label': -1}
        with Image.open(image_path(row, 'test')) as source:
            source.load()
            row.update({'width': source.width, 'height': source.height})
        rows.append(row)
    receipts = {}
    for variant in variants:
        config = configuration(variant)
        checkpoint_path = ROOT / 'runs' / config['run_id'] / 'step_026250.pt'
        saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        require(saved['config'] == config and saved['step'] == 26250, 'Submission checkpoint identity differs')
        model = core.build(config).cuda()
        model.load_state_dict(saved['model'], strict=True)
        loader = evaluation_loader(EvaluationDataset(rows, config['entry'], 'test'))
        predictions = evaluate(model, loader, rows)
        replay = evaluate(model, loader, rows)
        require(all(first['prediction'] == second['prediction'] and abs(first['logit'] - second['logit']) <= 1e-5
                    for first, second in zip(predictions, replay)), 'Submission replay mismatch')
        require([row['image_id'] for row in predictions] == ids, 'Submission order mismatch')
        write_csv(target / f'{variant}_logits.csv', PRED_FIELDS, predictions)
        path = target / f'submission_{variant}_s17_step26250.csv'
        write_csv(path, ['image_id', 'label'], [{'image_id': row['image_id'], 'label': row['prediction']} for row in predictions])
        require([row['image_id'] for row in read_csv(path)] == ids, 'Written template order differs')
        require(all(int(row['label']) == int(prediction['logit'] >= 0) for row, prediction in zip(read_csv(path), predictions)), 'Written submission threshold differs')
        require(core.file_sha256(checkpoint_path) == frozen[variant], 'Submission checkpoint changed')
        receipts[variant] = {'entry': config['entry'], 'step': 26250, 'checkpoint_sha256': frozen[variant],
                             'submission_sha256': core.file_sha256(path), 'logits_sha256': core.file_sha256(target / f'{variant}_logits.csv'),
                             'images': 1000, 'replay_passed': True, 'uploaded': False, 'competition_score': None}
        del loader, model
    core.immutable_json(target / 'receipt.json', {'models': receipts, 'time': core.now(), 'test_fit': False, 'test_labels_used': False})


def finalize(variants):
    validate_sources()
    if (STATE / 'diagnosis_results.json').exists():
        result = core.load_json(STATE / 'diagnosis_results.json')
        require(result['variants'] == variants and result['verification']['passed'], 'Prior final result differs')
        export_submissions(['D1', 'D3'] if len(variants) == 4 else ['D1', 'D2'])
        make_report(result)
        core.immutable_json(STATE / 'completion.json', {'state': 'completed', 'variants': variants, 'full_runs_used': len(variants),
                             'new_baseline_declared': False, 'competition_scores': 'awaiting manual upload', 'time': core.now(),
                             'files': {str(path.relative_to(STATE)): core.file_sha256(path) for path in STATE.rglob('*') if path.is_file() and 'cache' not in path.parts}})
        return
    from diagnosis_v1_checks import verify_runs
    verification = verify_runs(variants)
    comparisons = {}
    pairs = [('D1', 'A', 'D2', 'A')]
    if len(variants) == 4:
        pairs += [('D3', 'B', 'D4', 'B'), ('D3', 'B', 'D1', 'A'), ('D4', 'B', 'D2', 'A'),
                  ('D3', 'B', 'D1', 'B'), ('D4', 'B', 'D2', 'B')]
    for first, first_entry, second, second_entry in pairs:
        comparisons[f'{first}_{first_entry}_minus_{second}_{second_entry}'] = {
            name: bootstrap_pair(predictions_for(first, first_entry), predictions_for(second, second_entry), name)
            for name in ('primary_all', 'primary_512', 'primary_other')}
    summaries = {variant: {str(step): {entry: summarize(predictions_for(variant, entry, step)) for entry in ('A', 'B')}
                           for step in (17500, 26250)} for variant in variants}
    interaction = None
    if len(variants) == 4:
        old_effect = coverage_effect('A')
        new_effect = coverage_effect('B', 'D3', 'D4')
        d1, d2 = summaries['D1']['26250']['A'], summaries['D2']['26250']['A']
        d3, d4 = summaries['D3']['26250']['B'], summaries['D4']['26250']['B']
        interaction = {'coverage_recall_gap_reduction': old_effect['fake512_recall_gain'] - new_effect['fake512_recall_gain'],
                       'D4_minus_D2_512_bacc': d4['primary_512']['balanced_accuracy'] - d2['primary_512']['balanced_accuracy'],
                       'D4_minus_D2_512_auc': d4['primary_512']['auc'] - d2['primary_512']['auc'],
                       'D3_minus_D1_all_bacc': d3['primary_all']['balanced_accuracy'] - d1['primary_all']['balanced_accuracy'],
                       'D3_minus_D1_all_auc': d3['primary_all']['auc'] - d1['primary_all']['auc'],
                       'B_coverage_effect': new_effect, 'B_direction17500': coverage_effect('B', 'D3', 'D4', 17500)}
        interaction['processing_coverage_interaction_supported'] = (interaction['coverage_recall_gap_reduction'] >= 0.05 and
            interaction['D4_minus_D2_512_bacc'] >= 0.05 and interaction['D4_minus_D2_512_auc'] >= 0.03 and
            interaction['D3_minus_D1_all_bacc'] >= -0.03 and interaction['D3_minus_D1_all_auc'] >= -0.02)
    content = {row['image_id']: row['category'] for row in read_csv(ROOT / 'research/debias_v5/content/annotations.csv')}
    stratified_rows = []
    for variant in variants:
        for entry in ('A', 'B'):
            groups = defaultdict(list)
            for row in predictions_for(variant, entry):
                if row['image_id'] in content:
                    groups[(content[row['image_id']], row['label'])].append(row)
            for (category, label), group in sorted(groups.items()):
                stratified_rows.append({'variant': variant, 'entry': entry, 'category': category, 'label': label, 'images': len(group),
                                        'recall': sum(row['prediction'] == label for row in group) / len(group), 'descriptive_only': True})
    write_csv(STATE / 'content_strata.csv', ['variant', 'entry', 'category', 'label', 'images', 'recall', 'descriptive_only'], stratified_rows)
    calibration = {variant: {entry: crossfit_offset(predictions_for(variant, entry)) for entry in ('A', 'B')} for variant in variants}
    result = {'variants': variants, 'fixed_step_results': summaries, 'coverage_decision': core.load_json(STATE / 'conditional_decision.json'),
              'interaction': interaction, 'paired_bootstrap': comparisons, 'dev_only_calibration': calibration, 'verification': verification,
              'total_training_minutes': sum(core.load_json(ROOT / 'runs' / configuration(variant)['run_id'] / 'result.json')['wall_seconds'] for variant in variants) / 60,
              'test_accuracy_estimated_from_dev': False, 'new_baseline_declared': False, 'time': core.now()}
    core.immutable_json(STATE / 'diagnosis_results.json', result)
    export_submissions(['D1', 'D3'] if len(variants) == 4 else ['D1', 'D2'])
    make_report(result)
    core.immutable_json(STATE / 'completion.json', {'state': 'completed', 'variants': variants, 'full_runs_used': len(variants),
                         'new_baseline_declared': False, 'competition_scores': 'awaiting manual upload', 'time': core.now(),
                         'files': {str(path.relative_to(STATE)): core.file_sha256(path) for path in STATE.rglob('*') if path.is_file() and 'cache' not in path.parts}})


def make_report(result):
    variants = result['variants']
    decision = result['coverage_decision']
    lines = ['# PJ3失效机制诊断结果', '', '本轮为诊断实验，不以开发分数选点，不宣布新基线。历史比赛最好0.611；本轮比赛结果尚待手动上传。', '',
             f"完成{len(variants)}次seed17随机初始化训练；每次固定26,250更新，正式训练合计{result['total_training_minutes']:.1f}分钟，不含准备、缓存、核验和导出。", '',
             '## 固定末步原生入口结果', '', '| 实验 | 入口 | 全部主评价BAcc | 512组AI召回 | 512对真实AUC | 其他组AI召回 |', '|---|---|---:|---:|---:|---:|']
    for variant in variants:
        entry = VARIANTS[variant][1]
        values = result['fixed_step_results'][variant]['26250'][entry]
        lines.append(f"| {variant} | {entry} | {values['primary_all']['balanced_accuracy']:.2%} | {values['primary_512']['fake_recall']:.2%} | {values['primary_512']['auc']:.4f} | {values['primary_other']['fake_recall']:.2%} |")
    lines += ['', '主评价固定584真实+600AI；512组为218张AI与同584真实，其他组为382张AI与同584真实。16张小真实图另报，不参与判定。', '',
              '## 预注册判定', '', f"- 覆盖效应满足预定条件：{decision['coverage_supported']}。完整效应与17,500步方向见conditional_decision.json。",
              f"- A→B入口处理触发条件：{decision['processing_trigger']}；是否执行追加：{decision['append_D3_D4']}。"]
    if result['interaction'] is not None:
        interaction = result['interaction']
        lines += [f"- 处理×覆盖交互满足全部预定条件：{interaction['processing_coverage_interaction_supported']}。",
                  f"- 改为B入口后覆盖召回差缩小{100 * interaction['coverage_recall_gap_reduction']:.2f}点；D4相对D2的512组BAcc变化{100 * interaction['D4_minus_D2_512_bacc']:+.2f}点、AUC变化{interaction['D4_minus_D2_512_auc']:+.4f}。"]
    lines += ['', '判定False表示未满足这次代理实验的完整证据标准，不代表该机制被普遍排除。A/B同时影响编码网格原点和边界上下文；512是尺寸/导出代理，含潜在内容、来源与生成方式变化，不能称已知生成器。', '',
              '## 交叉入口与偏移诊断', '', '| 模型 | A入口 BAcc / AUC | B入口 BAcc / AUC | A交叉拟合偏移BAcc | B交叉拟合偏移BAcc |', '|---|---:|---:|---:|---:|']
    for variant in variants:
        entries = result['fixed_step_results'][variant]['26250']
        offset = result['dev_only_calibration'][variant]
        lines.append(f"| {variant} | {entries['A']['primary_all']['balanced_accuracy']:.2%} / {entries['A']['primary_all']['auc']:.4f} | {entries['B']['primary_all']['balanced_accuracy']:.2%} / {entries['B']['primary_all']['auc']:.4f} | {offset['A']['crossfit_offset']['balanced_accuracy']:.2%} | {offset['B']['crossfit_offset']['balanced_accuracy']:.2%} |")
    lines += ['', '偏移仅在开发集两折交叉拟合，用来区分偏移和排序损失；不用于测试阈值。AUC与BAcc均下降时，不能仅归因于0.5阈值。完整逐图配对bootstrap见diagnosis_results.json，只估计图片抽样不确定性。', '',
              '## 假设与边界', '', '| 假设 | 证据状态 | 尚未解决 |', '|---|---|---|',
              '| 标签/ID/权重/聚合工程错误 | 旧审计与本轮独立重放核验 | 检查通过不能证明学习目标合理 |',
              f"| 512代理组覆盖依赖 | 本轮预定标准：{decision['coverage_supported']} | 组内生成器、内容与尺寸没有完全分离 |",
              '| 编码/裁块依赖 | 见完整交叉入口矩阵与追加判定 | 修正一个环节不等于还原测试历史 |',
              '| 只有概率偏移 | 对照AUC与交叉拟合偏移结果 | 测试AUC未知，不能估算测试可修复份额 |',
              '| 模型表示不足 | 本轮保持NPR不变，未直接验证 | 不因负结果自动指定新架构 |', '',
              '## 交付', '', '两份固定末步CSV位于submissions/，使用各自训练入口、中心四角去重、FP32、平均块logit、阈值0.5。文件已重放并核对1000行模板顺序，未自动上传。', '',
              '原始数据、旧代码与权重未修改；所有新实验只从原train5600选3490图，dev/audit/test没有进入训练或参数估计。dev已历次观察，本轮不是新的独立外部验证。', '',
              '证据不足时停止新增结构和种子；本轮未定位的来源、内容与表示因素应在下一份诊断协议中明确分离，不能把微小分数改进当成基线成立。']
    core.atomic_bytes(STATE / '诊断结果与提交说明.md', ('\n'.join(lines) + '\n').encode('utf-8'))
    effect_map = ['# 机制证据表', '', '| 因素 | 本轮操作 | 结论 |', '|---|---|---|',
                  f"| 图像组覆盖 | 等量混合/移除512 | 预定支持标准={decision['coverage_supported']} |",
                  f"| 处理入口 | A/B同区域交叉；条件追加重训 | 追加触发={decision['append_D3_D4']} |",
                  '| 类别偏移 | dev内交叉拟合单一偏移 | 仅诊断，不改测试阈值 |',
                  '| 结构容量 | 固定NPR | 未检验，不主张为主因 |']
    core.atomic_bytes(STATE / 'parameter_effect_map.md', ('\n'.join(effect_map) + '\n').encode('utf-8'))
    core.atomic_json(STATE / 'handoff.json', {'state': 'completed', 'incumbent_competition_best': 0.611, 'new_baseline': None,
                     'full_runs_used': len(variants), 'next': 'Read diagnosis report and manually upload the frozen pair; no threshold or checkpoint search', 'time': core.now()})


def run():
    validate_sources()
    core.reject_other_gpu_jobs()
    with core.run_lock(STATE / 'queue'), core.run_lock(ROOT / 'research/gpu_operation'):
        require(not (STATE / 'completion.json').exists(), 'Completed diagnosis is immutable')
        try:
            make_cache()
            from diagnosis_v1_checks import preflight
            if not (STATE / 'preflight.json').exists():
                preflight()
            stage_zero()
            for variant in ('D1', 'D2'):
                train(variant)
            decision = decide()
            variants = ['D1', 'D2']
            if decision['append_D3_D4']:
                for variant in ('D3', 'D4'):
                    train(variant)
                variants += ['D3', 'D4']
            status('independent_verification', variants=variants)
            finalize(variants)
            value = status('completed', variants=variants)
            core.append_json(STATE / 'monitor_20min.jsonl', value)
            print(json.dumps({'event': 'diagnosis_completed', 'variants': variants}), flush=True)
        except BaseException as error:
            core.atomic_json(STATE / 'error.json', {'error': repr(error), 'traceback': traceback.format_exc(), 'time': core.now()})
            status('failed', error=repr(error))
            raise


def main():
    parser = argparse.ArgumentParser(description='Frozen single-seed coverage and JPEG/crop diagnostic experiments')
    parser.add_argument('command', choices=('prepare', 'run'))
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare()
    else:
        run()


if __name__ == '__main__':
    main()

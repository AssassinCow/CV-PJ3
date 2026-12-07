import argparse
from collections import Counter, defaultdict
import copy
from datetime import datetime, timezone
import gzip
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
from scipy.stats import rankdata
import torch
from torch.nn import functional
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import robust_v3 as common
import debias_v6 as reference
from baseline_v4_engine import setup
from canonical95 import run_lock
from debias_v6_data import Blocks, Training, collate, external, input_views
from robust_v3_data import normalize
from src import train as legacy
from src.data import file_sha256

STATE = ROOT / 'research/cross_group_v1'
DEADLINE = '2026-11-24T23:34:00+00:00'
RESERVE = 75 * 60
PRIMARY_STEP = 22750
FINAL_STEP = 26250
KINDS = {'E0': 'bce', 'E1': 'cross', 'E2': 'standard', 'E3': 'shuffled', 'F1': 'cross', 'F2': 'standard'}
CONDITIONS = ('identity', 'jpeg75', 'down075_jpeg75', 'jpeg75_down075')
FIELDS = ('image_id', 'group_id', 'label', 'width', 'height', 'condition', 'cohort_id', 'logit', 'prediction', 'view_count', 'view_logits', 'supplemented', 'coordinates')
require = common.require


def read_csv(path):
    import csv
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields=None):
    import csv
    require(rows or fields, 'CSV schema required for empty output')
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(fields or rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    common.atomic_bytes(path, stream.getvalue().encode('utf-8'))


def utc_seconds():
    return datetime.now(timezone.utc).timestamp()


def deadline_seconds():
    return datetime.fromisoformat(DEADLINE).timestamp()


def persist(path, value):
    if Path(path).exists():
        require(common.load_json(path) == value, f'Immutable record differs: {path}')
    else:
        common.immutable_json(path, value)


def metadata():
    return {row['image_id']: row for row in common.load_json(ROOT / 'analysis/data_audit/training_image_metadata.json')['records']}


def real_band(row):
    longest = max(int(row['width']), int(row['height']))
    return next((index for index, limit in enumerate((384, 512, 768)) if longest <= limit), 3)


def proxy_group(row):
    if int(row['label']) == 1:
        return f"AI:{row['width']}x{row['height']}:{row['mode']}"
    return f'real:longedge:{real_band(row)}'


def cohort(variant):
    return 'V6' if variant in {'C0', 'F1', 'F2'} else 'DG'


def split_rows(name):
    require(name in {'DG_fit', 'DG_dev', 'V6_fit', 'V6_select'}, 'Unknown cohort split')
    return read_csv(STATE / 'splits' / f'{name}.csv')


def assert_isolation(fitting, evaluated):
    require(not ({row['image_id'] for row in fitting} & {row['image_id'] for row in evaluated}), 'Training/evaluation image-ID overlap')
    require(not ({row['group_id'] for row in fitting} & {row['group_id'] for row in evaluated}), 'Training/evaluation duplicate-group overlap')


def dependencies():
    paths = {ROOT / path for path in reference.dependencies()}
    paths.update([Path(__file__), ROOT / 'scripts/cross_group_v1_checks.py', STATE / 'protocol.json', ROOT / 'analysis/data_audit/training_image_metadata.json'])
    paths.update((STATE / 'splits').glob('*.csv'))
    return {str(path.relative_to(ROOT)): file_sha256(path) for path in sorted(paths)}


def validate_sources():
    require(common.load_json(STATE / 'dependencies.json') == dependencies(), 'Frozen source, split or protocol changed')


def prepare():
    STATE.mkdir(parents=True, exist_ok=True)
    records = metadata()
    diagnostic_fit = read_csv(ROOT / 'research/diagnosis_v1/splits/exclude512.csv')
    diagnostic_dev = read_csv(ROOT / 'research/diagnosis_v1/splits/dev.csv')
    main = read_csv(ROOT / 'research/debias_v6/splits/main.csv')
    main_fit = [row for row in main if row['role'] == 'fit']
    main_select = [row for row in main if row['role'] == 'select']
    pools = {'DG_fit': diagnostic_fit, 'DG_dev': diagnostic_dev, 'V6_fit': main_fit, 'V6_select': main_select}
    for name, rows in pools.items():
        enriched = []
        for row in rows:
            item = dict(row)
            item['mode'] = records[row['image_id']]['mode']
            item['role'] = 'fit' if name.endswith('_fit') else 'evaluation'
            item['cohort_id'] = name.split('_')[0]
            enriched.append(item)
        path = STATE / 'splits' / f'{name}.csv'
        if path.exists():
            require(read_csv(path) == enriched, 'Existing study split changed')
        else:
            write_csv(path, enriched)
    require(len(diagnostic_fit) == 3490 and Counter(row['label'] for row in diagnostic_fit) == {'0': 1745, '1': 1745}, 'DG fit counts changed')
    require(all(int(row['width']) != 512 for row in diagnostic_fit if row['label'] == '1'), '512 group entered diagnostic fit')
    require(all(min(int(row['width']), int(row['height'])) >= 128 for row in diagnostic_fit), 'Unexpected DG interpolation')
    require(len(diagnostic_dev) == 1200 and len(main_fit) == 5600 and len(main_select) == 800, 'Cohort sizes differ')
    assert_isolation(diagnostic_fit, diagnostic_dev)
    assert_isolation(main_fit, main_select)
    overlap = len({row['image_id'] for row in diagnostic_dev} & {row['image_id'] for row in main_fit})
    require(overlap == 829, 'Documented cross-cohort overlap differs')
    protocol = {
        'schema': 'PJ3_CG1_9h_v1', 'seed': 17, 'deadline_utc': DEADLINE, 'final_reserve_seconds': RESERVE,
        'maximum_formal_runs': 6, 'queue': ['E0', 'E1', 'E2', 'F1', 'F2', 'E3'], 'kinds': KINDS,
        'cohorts': {'DG': {'fit': 3490, 'dev': 1200, 'primary_real': 584, 'fake512': 218, 'other_fake': 382}, 'V6': {'fit': 5600, 'select': 800}},
        'original_dev_in_V6_fit': 829, 'model': 'random RGB ResNet18 GroupNorm32, unchanged C0 parameterization',
        'input': 'C0 rawRGB native128 random crop and horizontal flip; duplicate second view; common one-time aspect-preserving supplement',
        'steps': FINAL_STEP, 'primary_step': PRIMARY_STEP, 'block_steps': 175, 'evaluation_steps': 875,
        'batch_originals': 32, 'views': 2, 'learning_rate': .0003, 'minimum_learning_rate': .000001, 'weight_decay': .0001,
        'warmup_steps': 875, 'gradient_clip': 10, 'precision': 'BF16 training, FP32 evaluation and contrastive arithmetic; TF32 disabled',
        'contrastive_weight': .1, 'temperature': .1, 'feature': 'first view of each original; normalized pooled512 before existing classifier; no projection head',
        'cross_positives': 'same label, different original size/mode proxy for AI or longedge band for real, different image_id',
        'cross_denominator': 'cross positives plus opposite-class different IDs; same-class same-proxy pairs neutral',
        'zero_positive': 'zero contribution; average over all32 originals', 'standard': 'all same-class different-ID positives; all different-ID denominator',
        'shuffled': 'independent deterministic per-step within-class permutation of actual proxy IDs; counts retained',
        'conditions': CONDITIONS, 'E3_gate': {'E1_minus_E0_auc512': .03, 'E1_minus_E0_recall512': .05, 'recall_regression_limit': .03, 'E1_auc512_above_E2': True},
        'F1_F2_local_score_gate': False, 'export_step': PRIMARY_STEP, 'threshold': .5, 'manual_upload_only': True,
        'historical_best': .611, 'D1_user_reported': .604, 'D3_score': None, 'run_timeout_seconds': 5400,
        'admission': 'before deadline minus75min; 1.3 times max(30min, observed training duration) must fit before reserve',
        'external_images': False, 'pretrained': False, 'test_fit': False, 'pseudo_labels': False, 'multiseed': False,
        'limitation': 'Previously explored development data and export/size proxies; not known-generator or independent external validation; shared class/format confounding remains'
    }
    persist(STATE / 'protocol.json', protocol)
    persist(STATE / 'dependencies.json', dependencies())
    if not (STATE / 'raw_identity.json').exists():
        hashes = {}
        for identifier, row in records.items():
            path = (ROOT / 'data' / row['image_path']).resolve()
            require(path.is_relative_to((ROOT / 'data/dataset/train').resolve()), 'Unexpected labelled source')
            checksum = file_sha256(path)
            require(checksum == row['file_sha256'], 'Original labelled image changed')
            hashes[identifier] = checksum
        persist(STATE / 'raw_identity.json', {'images': len(hashes), 'hashes': hashes, 'test_used': False})
    common.atomic_json(STATE / 'status.json', {'phase': 'prepared', 'time': common.now(), 'deadline': DEADLINE})
    print(json.dumps({'event': 'prepared', 'cohorts_isolated': True, 'cross_cohort_overlap': overlap}), flush=True)


def configuration(variant):
    require(variant in KINDS, 'Unknown training variant')
    return {'schema': 'PJ3_CG1_9h_v1', 'variant': variant, 'run_id': f'CG1_{variant}_s17', 'kind': KINDS[variant], 'cohort': cohort(variant),
            'seed': 17, 'steps': FINAL_STEP, 'primary_step': PRIMARY_STEP, 'block_steps': 175, 'eval_steps': 875,
            'entry': 'raw', 'augmentation': 'none', 'workers': 4, 'dependencies': common.load_json(STATE / 'dependencies.json')}


def masks(labels, identifiers, groups, kind, step):
    labels = np.asarray(labels, dtype=int)
    groups = np.asarray(groups, dtype=object).copy()
    if kind == 'shuffled':
        random = np.random.default_rng(np.random.SeedSequence([17, step, 9137]))
        for label in (0, 1):
            positions = np.flatnonzero(labels == label)
            groups[positions] = groups[random.permutation(positions)]
    different = np.asarray(identifiers, dtype=object)[:, None] != np.asarray(identifiers, dtype=object)[None, :]
    same = labels[:, None] == labels[None, :]
    positive = different & same
    if kind in {'cross', 'shuffled', 'bce'}:
        positive &= groups[:, None] != groups[None, :]
        denominator = positive | (different & ~same)
    else:
        require(kind == 'standard', 'Unknown contrastive objective')
        denominator = different
    return positive, denominator, groups


def contrastive(features, positive, denominator):
    normalized = functional.normalize(features.float(), dim=1, eps=1e-12)
    scores = normalized @ normalized.T / .1
    positive = torch.as_tensor(positive, dtype=torch.bool, device=features.device)
    denominator = torch.as_tensor(denominator, dtype=torch.bool, device=features.device).clone()
    empty = ~denominator.any(1)
    denominator[empty, empty] = True
    normalizer = torch.logsumexp(scores.masked_fill(~denominator, -torch.inf), dim=1)
    selected = (scores - normalizer[:, None]).masked_fill(~positive, 0)
    counts = positive.sum(1)
    per_original = -selected.sum(1) / counts.clamp_min(1)
    return per_original.mean(), per_original


def forward_features(model, images):
    features = model.maxpool(model.relu(model.bn1(model.conv1(images))))
    for stage in (model.layer1, model.layer2, model.layer3, model.layer4):
        features = stage(features)
    features = model.avgpool(features).flatten(1)
    return model.fc(features), features


def forward_pairs(model, batch, amp=True):
    require(set(batch['buckets']) == {128}, 'Unexpected non-native training bucket')
    bucket = batch['buckets'][128]
    require(torch.equal(bucket['slots'], torch.arange(len(batch['labels']) * 2)), 'Training slots reordered')
    images = normalize(bucket['images'].cuda(non_blocking=True))
    logits, features = [], []
    with torch.autocast('cuda', enabled=amp, dtype=torch.bfloat16):
        for chunk in images.split(32):
            output, pooled = forward_features(model, chunk)
            logits.append(output)
            features.append(pooled)
    count = len(batch['labels'])
    return torch.cat(logits).reshape(count, 2).float(), torch.cat(features).reshape(count, 2, 512)[:, 0].float()


class PixelCache(Dataset):
    def __init__(self, path):
        self.path = Path(path)
        self.items = common.load_json(self.path / 'items.json')
        self.pixels = np.load(self.path / 'pixels.npy', mmap_mode='r')

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return torch.from_numpy(self.pixels[index].copy()), index


def prepare_cache(rows, cohort_id, conditions=('identity',)):
    require(cohort_id in {'DG', 'V6', 'TEST'}, 'Unknown evaluation cohort')
    if cohort_id == 'TEST':
        require(all(int(row['label']) == -1 for row in rows), 'Test labels must be unknown')
        require(any((STATE / 'submissions').glob('*/freeze.json')), 'Independent test freeze required')
    else:
        assert_isolation(split_rows(f'{cohort_id}_fit'), rows)
    identity = {'cohort_id': cohort_id, 'rows': [[row['image_id'], int(row['label']), row.get('group_id', row['image_id'])] for row in rows], 'conditions': list(conditions), 'dependencies': common.digest(dependencies())}
    target = STATE / 'cache' / common.digest(identity)[:16]
    if (target / 'receipt.json').exists():
        saved = common.load_json(target / 'receipt.json')
        require(saved['identity'] == identity, 'Cache identity changed')
        require(saved['items_sha256'] == file_sha256(target / 'items.json') and saved['pixels_sha256'] == file_sha256(target / 'pixels.npy'), 'Cache bytes changed')
        return target
    target.mkdir(parents=True, exist_ok=True)
    items = [(row, condition) for condition in conditions for row in rows]
    pixels = np.lib.format.open_memmap(target / 'pixels.npy', mode='w+', dtype=np.uint8, shape=(len(items), 5, 3, 128, 128))
    records = []
    for index, (row, condition) in enumerate(items):
        source = (ROOT / 'data' / row['image_path']).resolve()
        allowed = (ROOT / 'data/dataset' / ('test' if cohort_id == 'TEST' else 'train')).resolve()
        require(source.is_relative_to(allowed), 'Wrong evaluation image source')
        with Image.open(source) as handle:
            image = handle.convert('RGB')
        tensors, coordinates, trace = input_views(external(image, condition), 'raw')
        valid = len(tensors)
        require(1 <= valid <= 5, 'Invalid valid-patch count')
        if valid < 5:
            tensors = torch.cat((tensors, tensors[:1].repeat(5 - valid, 1, 1, 1)))
        pixels[index] = tensors.mul(255).round().to(torch.uint8).numpy()
        records.append({'image_id': row['image_id'], 'group_id': row.get('group_id', row['image_id']), 'label': int(row['label']), 'width': image.width, 'height': image.height,
                        'condition': condition, 'cohort_id': cohort_id, 'valid': valid, 'coordinates': coordinates, 'supplemented': bool(trace['supplemented'])})
    pixels.flush()
    del pixels
    common.atomic_json(target / 'items.json', records)
    common.immutable_json(target / 'receipt.json', {'identity': identity, 'items_sha256': file_sha256(target / 'items.json'), 'pixels_sha256': file_sha256(target / 'pixels.npy')})
    return target


def evaluate(model, cache):
    dataset = PixelCache(cache)
    loader = DataLoader(dataset, batch_size=8, num_workers=0, shuffle=False, generator=torch.Generator().manual_seed(10017))
    model.eval()
    before = legacy.state_hash(model)
    result = []
    with torch.inference_mode():
        for pixels, indices in loader:
            batch, views = pixels.shape[:2]
            images = normalize(pixels.flatten(0, 1).float().div_(255).cuda())
            logits = torch.cat([model(chunk).float().reshape(-1) for chunk in images.split(32)]).reshape(batch, views).cpu().numpy()
            require(np.isfinite(logits).all(), 'Nonfinite inference')
            for index, values in zip(indices.tolist(), logits):
                item = dataset.items[index]
                valid = values[:item['valid']].astype(float)
                mean = float(valid.mean())
                result.append({**{key: item[key] for key in ('image_id', 'group_id', 'label', 'width', 'height', 'condition', 'cohort_id', 'supplemented')},
                               'logit': mean, 'prediction': int(mean >= 0), 'view_count': item['valid'], 'view_logits': json.dumps(valid.tolist()), 'coordinates': json.dumps(item['coordinates'])})
    require(legacy.state_hash(model) == before, 'Inference changed model state')
    return result


def predictions(path):
    rows = read_csv(path)
    for row in rows:
        for key in ('label', 'width', 'height', 'prediction', 'view_count'):
            row[key] = int(row[key])
        row['logit'] = float(row['logit'])
        row['supplemented'] = str(row['supplemented']).lower() in {'true', '1'}
    return rows


def metric(rows):
    require(rows, 'Empty metric cohort')
    labels = np.asarray([int(row['label']) for row in rows])
    if len(set(labels)) == 1:
        require(labels[0] in {0, 1}, 'No metrics for unlabelled test')
        return {'images': len(rows), 'label': int(labels[0]), 'recall': float(np.mean([int(row['prediction']) == labels[0] for row in rows]))}
    result = legacy.metric_values(labels.tolist(), [float(row['logit']) for row in rows])
    result['balanced_accuracy'] = (result['real_recall'] + result['fake_recall']) / 2
    return result


def summarize(rows):
    result = {}
    for condition in sorted({row['condition'] for row in rows}):
        selected = [row for row in rows if row['condition'] == condition]
        require(len(selected) == len({row['image_id'] for row in selected}), 'Duplicate image-level predictions')
        primary = [row for row in selected if min(row['width'], row['height']) >= 128]
        group512 = [row for row in primary if row['label'] == 0 or row['width'] == row['height'] == 512]
        others = [row for row in primary if row['label'] == 0 or not row['width'] == row['height'] == 512]
        values = {'all': metric(selected), 'primary_all': metric(primary)}
        for name, group in [('primary_512', group512), ('primary_other', others), ('no_supplement', [row for row in primary if not row['supplemented']])]:
            if group and {row['label'] for row in group} == {0, 1}:
                values[name] = metric(group)
        for side in (128, 256, 512, 1024):
            group = [row for row in selected if row['label'] == 1 and row['width'] == row['height'] == side]
            if group:
                values[f'fake_{side}'] = metric(group)
        small = [row for row in selected if min(row['width'], row['height']) < 128]
        if small:
            values['small_supplement'] = metric(small)
        result[condition] = values
    return result


def checkpoint_path(variant, step=PRIMARY_STEP):
    if variant == 'C0':
        return ROOT / 'runs/V6_main_C0_s17/checkpoints' / f'step_{step:06d}.pt'
    return ROOT / 'runs' / configuration(variant)['run_id'] / 'checkpoints' / f'step_{step:06d}.pt'


def load_model(variant, step=PRIMARY_STEP):
    setup(17)
    model = reference.build().cuda()
    saved = torch.load(checkpoint_path(variant, step), map_location='cpu', weights_only=False)
    require(saved['step'] == step, 'Wrong checkpoint step')
    if variant == 'C0':
        result = common.load_json(ROOT / 'runs/V6_main_C0_s17/result.json')
        require(step == result['selected_step'] == PRIMARY_STEP and file_sha256(checkpoint_path(variant, step)) == result['checkpoint_sha256'], 'C0 frozen identity changed')
    else:
        require(saved['config'] == configuration(variant), 'Training configuration differs')
    model.load_state_dict(saved['model'], strict=True)
    return model


def status(phase, **values):
    record = {'phase': phase, 'time': common.now(), 'pid': os.getpid(), **values}
    common.atomic_json(STATE / 'status.json', record)
    return record


def train(variant):
    validate_sources()
    config = configuration(variant)
    target = ROOT / 'runs' / config['run_id']
    if (target / 'result.json').exists():
        require(common.load_json(target / 'result.json')['config_sha256'] == common.digest(config), 'Completed training identity differs')
        return
    fitting = split_rows(f"{config['cohort']}_fit")
    evaluated = split_rows('DG_dev' if config['cohort'] == 'DG' else 'V6_select')
    assert_isolation(fitting, evaluated)
    cache = prepare_cache(evaluated, config['cohort'])
    setup(17)
    model = reference.build().cuda()
    initial = legacy.state_hash(model)
    require(initial == common.load_json(ROOT / 'runs/V6_main_C0_s17/result.json')['initial_weights_sha256'], 'C0 initialization not reproduced')
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.0001)
    generator = torch.Generator().manual_seed(10017)
    block_start, step, offset, records = 0, 0, 0., []
    if (target / 'last.pt').exists():
        saved = torch.load(target / 'last.pt', map_location='cpu', weights_only=False)
        require(saved['config'] == config and saved['initial_weights_sha256'] == initial, 'Resume identity differs')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        legacy.restore_rng(saved['rng'])
        generator.set_state(saved['loader_rng'])
        block_start, step, offset, records = saved['block'], saved['step'], saved['wall_seconds'], saved['records']
        del saved
    else:
        require(not (target / 'config.json').exists(), 'Interrupted run without checkpoint; do not silently restart')
        common.immutable_json(target / 'config.json', config)
        common.immutable_json(target / 'environment.json', {'initial_weights_sha256': initial, 'parameters': sum(parameter.numel() for parameter in model.parameters()), 'fit': len(fitting), 'evaluation': len(evaluated), 'runtime': common.runtime(), 'pretrained': False})
        for name, checksum in config['dependencies'].items():
            require(file_sha256(ROOT / name) == checksum, 'Snapshot source changed')
            if name.endswith('.py'):
                common.atomic_bytes(target / 'source_snapshot' / name, (ROOT / name).read_bytes())
        common.append_json(STATE / 'attempt_ledger.jsonl', {'event': 'formal_run_started', 'variant': variant, 'time': common.now(), 'run_id': config['run_id']})
    sampler = Blocks(fitting, 0, 'none', 175)
    loader = DataLoader(Training(fitting, config), batch_sampler=sampler, num_workers=4, persistent_workers=True, pin_memory=True, collate_fn=collate, generator=generator)
    groups_by_id = {row['image_id']: proxy_group(row) for row in fitting}
    started = time.monotonic()
    last_monitor = started
    print(json.dumps({'event': 'training_started', 'variant': variant, 'recovery_step': step}), flush=True)
    for block in range(block_start, 150):
        sampler.block = block
        model.train()
        totals = Counter()
        traces, pair_trace = [], []
        block_started = time.monotonic()
        for batch_index, batch in enumerate(loader):
            rate = .0003 * (step + 1) / 875 if step < 875 else .000001 + .5 * (.0003 - .000001) * (1 + math.cos(math.pi * (step - 875) / (FINAL_STEP - 875)))
            for group in optimizer.param_groups:
                group['lr'] = rate
            optimizer.zero_grad(set_to_none=True)
            logits, features = forward_pairs(model, batch)
            labels = batch['labels'].cuda(non_blocking=True)
            positive, denominator, actual_groups = masks(batch['labels'].numpy(), batch['image_ids'], [groups_by_id[identifier] for identifier in batch['image_ids']], config['kind'], step)
            auxiliary, per_original = contrastive(features, positive, denominator)
            bce = functional.binary_cross_entropy_with_logits(logits, labels[:, None].expand_as(logits))
            weight = 0. if config['kind'] == 'bce' else .1
            objective = bce + weight * auxiliary
            require(torch.isfinite(objective).item(), 'Nonfinite training loss')
            objective.backward()
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            count = len(labels)
            totals['loss'] += float(objective.detach()) * count
            totals['bce'] += float(bce.detach()) * count
            totals['contrastive'] += float(auxiliary.detach()) * count
            totals['correct'] += int(((logits.detach().mean(1) >= 0) == labels.bool()).sum())
            totals['originals'] += count
            counts = positive.sum(1)
            totals['valid_anchors'] += int((counts > 0).sum())
            for label in (0, 1):
                positions = batch['labels'].numpy() == label
                totals[f'valid_label{label}'] += int((counts[positions] > 0).sum())
                totals[f'auxiliary_label{label}'] += float(per_original.detach().cpu().numpy()[positions].sum())
            traces.extend(batch['trace'])
            pair_trace.append({'step': step, 'positive_edges': int(positive.sum()), 'valid_anchors': int((counts > 0).sum()), 'positive_count_histogram': dict(Counter(counts.tolist())), 'mask_sha256': hashlib.sha256(positive.tobytes() + denominator.tobytes()).hexdigest(), 'groups': actual_groups.tolist()})
            if step == 1:
                status('first_update_passed', variant=variant, step=step, loss=float(objective.detach()), gradient=float(gradient))
            if time.monotonic() - last_monitor >= 1200:
                common.append_json(STATE / 'monitor_20min.jsonl', status('training', variant=variant, block=block + 1, step=step, loss=float(objective.detach()), gradient=float(gradient)))
                last_monitor = time.monotonic()
        summary = None
        if step % 875 == 0:
            status('validation', variant=variant, step=step)
            rows = evaluate(model, cache)
            summary = summarize(rows)
            write_csv(target / 'predictions' / f'step_{step:06d}.csv', rows, FIELDS)
            if step in {17500, PRIMARY_STEP, FINAL_STEP}:
                legacy.atomic_checkpoint(checkpoint_path(variant, step), {'config': config, 'step': step, 'model': model.state_dict(), 'metrics': summary})
            print(json.dumps({'event': 'evaluation', 'variant': variant, 'step': step, 'identity': summary['identity']}), flush=True)
        trace_path = target / 'processing_traces' / f'block_{block + 1:03d}.jsonl.gz'
        payload = ''.join(json.dumps(row, separators=(',', ':')) + '\n' for row in traces)
        common.atomic_bytes(trace_path, gzip.compress(payload.encode(), mtime=0))
        pair_path = target / 'pair_traces' / f'block_{block + 1:03d}.jsonl.gz'
        common.atomic_bytes(pair_path, gzip.compress((''.join(json.dumps(row, separators=(',', ':')) + '\n' for row in pair_trace)).encode(), mtime=0))
        wall = offset + time.monotonic() - started
        record = {'block': block + 1, 'step': step, 'time': common.now(), 'train_loss': totals['loss'] / totals['originals'], 'train_bce': totals['bce'] / totals['originals'],
                  'train_contrastive': totals['contrastive'] / totals['originals'], 'train_accuracy': totals['correct'] / totals['originals'], 'originals': int(totals['originals']),
                  'valid_anchor_fraction': totals['valid_anchors'] / totals['originals'], 'valid_real_fraction': totals['valid_label0'] / (totals['originals'] / 2),
                  'valid_fake_fraction': totals['valid_label1'] / (totals['originals'] / 2), 'auxiliary_real_mean': totals['auxiliary_label0'] / (totals['originals'] / 2), 'auxiliary_fake_mean': totals['auxiliary_label1'] / (totals['originals'] / 2),
                  'learning_rate': rate, 'metrics': summary, 'wall_seconds': wall, 'block_seconds': time.monotonic() - block_started,
                  'processing_sha256': file_sha256(trace_path), 'pair_sha256': file_sha256(pair_path), **sampler.fingerprints()}
        records.append(record)
        legacy.atomic_checkpoint(target / 'last.pt', {'config': config, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'records': records, 'block': block + 1, 'step': step,
                                 'rng': legacy.rng_state(), 'loader_rng': generator.get_state(), 'initial_weights_sha256': initial, 'wall_seconds': wall})
        common.atomic_bytes(target / 'metrics.jsonl', ''.join(json.dumps(record) + '\n' for record in records).encode())
        status('block_complete', variant=variant, block=block + 1, step=step, train_bce=record['train_bce'], train_accuracy=record['train_accuracy'], wall_seconds=wall)
        if wall > 5400 or utc_seconds() >= deadline_seconds() - RESERVE:
            common.atomic_json(target / 'incomplete.json', {'reason': 'runtime_or_global_reserve_limit', 'step': step, 'time': common.now(), 'wall_seconds': wall})
            raise TimeoutError('Training stopped at a saved block boundary to preserve final verification budget')
    validate_sources()
    result = {'state': 'completed', 'variant': variant, 'run_id': config['run_id'], 'cohort': config['cohort'], 'config_sha256': common.digest(config), 'primary_step': PRIMARY_STEP,
              'primary_checkpoint_sha256': file_sha256(checkpoint_path(variant)), 'last_checkpoint_sha256': file_sha256(checkpoint_path(variant, FINAL_STEP)), 'wall_seconds': wall,
              'metrics': {str(record['step']): record['metrics'] for record in records if record['step'] in {17500, PRIMARY_STEP, FINAL_STEP}}, 'initial_weights_sha256': initial, 'test_fit': False, 'time': common.now()}
    common.immutable_json(target / 'result.json', result)
    common.append_json(STATE / 'attempt_ledger.jsonl', {'event': 'formal_run_completed', 'variant': variant, 'wall_seconds': wall, 'time': common.now()})
    print(json.dumps({'event': 'training_completed', 'variant': variant, 'minutes': wall / 60}), flush=True)
    del loader, model, optimizer
    torch.cuda.empty_cache()


def verify_prediction_rows(rows, expected):
    require([row['image_id'] for row in rows] == [row['image_id'] for row in expected], 'Prediction IDs or ordering differ')
    for row in rows:
        values = np.asarray(json.loads(row['view_logits']), dtype=float)
        require(np.isfinite(values).all() and len(values) == int(row['view_count']), 'Invalid patch logits')
        require(abs(float(values.mean()) - float(row['logit'])) <= 1e-12 and int(row['prediction']) == int(float(row['logit']) >= 0), 'Aggregation or threshold mismatch')


def verify_variant(variant):
    validate_sources()
    evaluated = split_rows('DG_dev' if cohort(variant) == 'DG' else 'V6_select')
    cache = prepare_cache(evaluated, cohort(variant))
    replays = {}
    for step in ((PRIMARY_STEP,) if variant == 'C0' else (PRIMARY_STEP, FINAL_STEP)):
        model = load_model(variant, step)
        replay = evaluate(model, cache)
        verify_prediction_rows(replay, evaluated)
        metrics = summarize(replay)
        if variant == 'C0':
            saved_metrics = common.load_json(ROOT / 'runs/V6_main_C0_s17/result.json')['metrics']['identity']
            require(abs(metrics['identity']['all']['accuracy'] - .85625) < 1e-12, 'C0 accuracy did not replay')
            require(all(abs(metrics['identity']['all'][key] - saved_metrics[key]) < 1e-10 for key in ('accuracy', 'auc', 'bce', 'real_recall', 'fake_recall')), 'C0 metric replay differs')
            write_csv(STATE / 'verification' / 'C0_select.csv', replay, FIELDS)
            replays[str(step)] = {'metrics_match': True, 'images': len(replay)}
        else:
            directory = ROOT / 'runs' / configuration(variant)['run_id']
            stored = predictions(directory / 'predictions' / f'step_{step:06d}.csv')
            require([row['image_id'] for row in stored] == [row['image_id'] for row in replay], 'Replay ID mismatch')
            difference = max(abs(first['logit'] - second['logit']) for first, second in zip(replay, stored))
            require(difference <= 1e-5 and all(first['prediction'] == second['prediction'] for first, second in zip(replay, stored)), 'Replay logits or decisions differ')
            expected = common.load_json(directory / 'result.json')['metrics'][str(step)]
            require(common.digest(metrics) == common.digest(expected), 'Independent metric replay differs')
            replays[str(step)] = {'maximum_logit_difference': difference, 'decisions_match': True, 'images': len(replay)}
            write_csv(STATE / 'verification' / f'{variant}_{step}_replay.csv', replay, FIELDS)
        del model
    torch.cuda.empty_cache()
    persist(STATE / 'verification' / f'{variant}.json', {'passed': True, 'variant': variant, 'cohort': cohort(variant), 'replays': replays, 'test_fit': False})
    return replays


def export(variant):
    require(variant in {'C0', 'F1', 'F2'}, 'Only predeclared full-coverage models may be submitted')
    validate_sources()
    target = STATE / 'submissions' / variant
    if (target / 'receipt.json').exists():
        receipt = common.load_json(target / 'receipt.json')
        require(all(file_sha256(target / name) == checksum for name, checksum in receipt['files'].items()), 'Existing submission changed')
        return
    verify_variant(variant)
    template = ROOT / 'data/sample_submission.csv'
    identifiers = [row['image_id'] for row in read_csv(template)]
    require(len(identifiers) == len(set(identifiers)) == 1000 and all(Path(identifier).name == identifier for identifier in identifiers), 'Invalid official template')
    hashes = {identifier: file_sha256(ROOT / 'data/dataset/test' / identifier) for identifier in identifiers}
    freeze = {'variant': variant, 'cohort': 'V6', 'step': PRIMARY_STEP, 'checkpoint_sha256': file_sha256(checkpoint_path(variant)), 'template_sha256': file_sha256(template),
              'source_manifest_sha256': common.digest(hashes), 'threshold': .5, 'input': 'raw native128 center/corners deduplicated; FP32 mean valid logits', 'dependencies': common.load_json(STATE / 'dependencies.json'), 'test_fit': False}
    persist(target / 'freeze.json', freeze)
    rows = [{'image_id': identifier, 'image_path': f'dataset/test/{identifier}', 'group_id': identifier, 'label': -1} for identifier in identifiers]
    cache = prepare_cache(rows, 'TEST')
    model = load_model(variant)
    first = evaluate(model, cache)
    second = evaluate(model, cache)
    verify_prediction_rows(first, rows)
    require(all(first_row['prediction'] == second_row['prediction'] and abs(first_row['logit'] - second_row['logit']) <= 1e-5 for first_row, second_row in zip(first, second)), 'Test replay differs')
    require(file_sha256(checkpoint_path(variant)) == freeze['checkpoint_sha256'], 'Checkpoint changed during export')
    require(all(file_sha256(ROOT / 'data/dataset/test' / identifier) == checksum for identifier, checksum in hashes.items()), 'Test bytes changed')
    write_csv(target / 'predictions.csv', first, FIELDS)
    submission = f'submission_CG1_{variant}_s17_step22750.csv'
    write_csv(target / submission, [{'image_id': row['image_id'], 'label': row['prediction']} for row in first], ['image_id', 'label'])
    saved = read_csv(target / submission)
    require([row['image_id'] for row in saved] == identifiers and all(row['label'] in {'0', '1'} and int(row['label']) == prediction['prediction'] for row, prediction in zip(saved, first)), 'CSV schema, ordering or labels differ')
    common.immutable_json(target / 'receipt.json', {'variant': variant, 'step': PRIMARY_STEP, 'images': 1000, 'replay_passed': True, 'checkpoint_sha256': freeze['checkpoint_sha256'],
                          'files': {name: file_sha256(target / name) for name in (submission, 'predictions.csv', 'freeze.json')}, 'uploaded': False, 'competition_score': None, 'time': common.now()})
    print(json.dumps({'event': 'submission_ready', 'variant': variant, 'file': str(target / submission), 'score': None}), flush=True)
    del model
    torch.cuda.empty_cache()


def evaluate_treatments(variant):
    path = STATE / 'treatments' / f'{variant}.json'
    if path.exists():
        return common.load_json(path)
    evaluated = split_rows('DG_dev' if cohort(variant) == 'DG' else 'V6_select')
    cache = prepare_cache(evaluated, cohort(variant), CONDITIONS)
    outputs = {}
    for step in (PRIMARY_STEP, FINAL_STEP):
        model = load_model(variant, step)
        rows = evaluate(model, cache)
        outputs[str(step)] = summarize(rows)
        write_csv(STATE / 'treatments' / f'{variant}_{step}.csv', rows, FIELDS)
        del model
    persist(path, outputs)
    torch.cuda.empty_cache()
    return outputs


def gate_E3():
    values = {}
    for variant in ('E0', 'E1', 'E2'):
        path = ROOT / 'runs' / configuration(variant)['run_id'] / 'result.json'
        if not path.exists():
            return {'run': False, 'reason': 'missing_core_diagnostic'}
        values[variant] = common.load_json(path)['metrics'][str(PRIMARY_STEP)]['identity']
    parent, candidate, standard = values['E0'], values['E1'], values['E2']
    effect = {'auc512_gain': candidate['primary_512']['auc'] - parent['primary_512']['auc'],
              'fake512_recall_gain': candidate['primary_512']['fake_recall'] - parent['primary_512']['fake_recall'],
              'real_recall_gain': candidate['primary_all']['real_recall'] - parent['primary_all']['real_recall'],
              'other_fake_recall_gain': candidate['primary_other']['fake_recall'] - parent['primary_other']['fake_recall'],
              'auc512_above_standard': candidate['primary_512']['auc'] > standard['primary_512']['auc']}
    effect['run'] = effect['auc512_gain'] >= .03 and effect['fake512_recall_gain'] >= .05 and effect['real_recall_gain'] >= -.03 and effect['other_fake_recall_gain'] >= -.03 and effect['auc512_above_standard']
    effect['rules_changed_after_results'] = False
    return effect


def metric_vector(labels, logits):
    labels = np.asarray(labels, dtype=int)
    logits = np.asarray(logits, dtype=float)
    positive = labels == 1
    ranks = rankdata(logits)
    count = int(positive.sum())
    auc = (ranks[positive].sum() - count * (count + 1) / 2) / (count * int((~positive).sum()))
    recall_real = float((logits[~positive] < 0).mean())
    recall_fake = float((logits[positive] >= 0).mean())
    return np.asarray([auc, (recall_real + recall_fake) / 2, recall_real, recall_fake])


def bootstrap(first_variant, second_variant, step=PRIMARY_STEP):
    pairs = []
    for variant in (first_variant, second_variant):
        path = ROOT / 'runs' / configuration(variant)['run_id'] / 'predictions' / f'step_{step:06d}.csv'
        rows = predictions(path)
        pairs.append([row for row in rows if min(row['width'], row['height']) >= 128 and (row['label'] == 0 or row['width'] == row['height'] == 512)])
    first, second = pairs
    require([(row['image_id'], row['label']) for row in first] == [(row['image_id'], row['label']) for row in second], 'Bootstrap pairs differ')
    labels = np.asarray([row['label'] for row in first])
    logits_first = np.asarray([row['logit'] for row in first])
    logits_second = np.asarray([row['logit'] for row in second])
    strata = defaultdict(list)
    for index, row in enumerate(first):
        strata[('real', real_band(row)) if row['label'] == 0 else ('AI', 512)].append(index)
    random = np.random.default_rng(17)
    draws = []
    for repetition in range(2000):
        indices = np.concatenate([random.choice(group, len(group), replace=True) for group in strata.values()])
        draws.append(metric_vector(labels[indices], logits_first[indices]) - metric_vector(labels[indices], logits_second[indices]))
    difference = metric_vector(labels, logits_first) - metric_vector(labels, logits_second)
    interval = np.percentile(np.asarray(draws), [2.5, 97.5], axis=0)
    return {'images': len(first), 'repetitions': 2000, 'seed': 17, 'step': step, 'scope': 'paired image sampling conditional on fixed models; not training-seed uncertainty',
            'metrics': {name: {'difference': float(difference[index]), 'lower95': float(interval[0, index]), 'upper95': float(interval[1, index])} for index, name in enumerate(('auc', 'balanced_accuracy', 'real_recall', 'fake_recall'))}}


def analyze():
    available = [variant for variant in KINDS if (ROOT / 'runs' / configuration(variant)['run_id'] / 'result.json').exists()]
    results = {variant: common.load_json(ROOT / 'runs' / configuration(variant)['run_id'] / 'result.json') for variant in available}
    comparisons = {}
    for first, second in (('E1', 'E0'), ('E2', 'E0'), ('E1', 'E2'), ('E1', 'E3')):
        if first in available and second in available:
            comparisons[f'{first}_minus_{second}'] = bootstrap(first, second)
    value = {'completed': available, 'results': results, 'DG_paired_bootstrap512': comparisons, 'E3_gate': gate_E3(),
             'historical_competition_best': .611, 'D1_user_reported': .604, 'new_competition_scores': 'awaiting manual upload', 'test_accuracy_estimated': False}
    common.atomic_json(STATE / 'summary.json', value)
    return value


def admitted():
    finished = []
    for variant in KINDS:
        path = ROOT / 'runs' / configuration(variant)['run_id'] / 'result.json'
        if path.exists():
            finished.append(common.load_json(path)['wall_seconds'])
    estimate = 1.3 * max([1800, *finished])
    return utc_seconds() + estimate < deadline_seconds() - RESERVE, estimate


def report():
    value = analyze()
    lines = ['# PJ3九小时跨组监督实验', '', '全部开发指标属于已历次观察的数据；比赛成绩只有实际手动上传反馈才成立。历史最好0.611，DG1 D1用户反馈0.604。', '',
             '| 模型 | 训练/评价划分 | 原图Acc | 512组AUC | 512组AI召回 | 真图召回 | 其他AI召回 | 分钟 |', '|---|---|---:|---:|---:|---:|---:|---:|']
    for variant in value['completed']:
        result = value['results'][variant]
        metrics = result['metrics'][str(PRIMARY_STEP)]['identity']
        lines.append(f"| {variant} | {result['cohort']} | {metrics['all']['accuracy']:.2%} | {metrics['primary_512']['auc']:.4f} | {metrics['primary_512']['fake_recall']:.2%} | {metrics['primary_all']['real_recall']:.2%} | {metrics['primary_other']['fake_recall']:.2%} | {result['wall_seconds'] / 60:.1f} |")
    lines += ['', 'DG主评价584真实+600AI；512组218AI对同584真实。V6 select800与DG dev1200不是同一划分，不能混用。原DG dev1200有829张在V6 fit5600中，所有相应评价入口执行训练ID/近重复组隔离。', '',
              '各模型主权重固定22750步，末步26250只作核验；没有按开发指标重新选点。跨组正对使用导出/尺寸代理，原始PNG/JPEG来源混杂仍可能存在。', '',
              '## 机制对照', '', f"E3触发判定：`{json.dumps(value['E3_gate'], ensure_ascii=False)}`。", '',
              'E1对E0为跨组监督完整配方比较；E2对E0为普通监督对比；E1对E2仍可能含配对预算/正则强度差异。若执行E3，可检验真实代理分组是否比随机组更有用，但不能据此证明去除了所有来源混杂或识别了未知生成器。', '',
              '逐图配对bootstrap仅反映固定权重下图片抽样不确定性，不能替代多种子或外部来源验证。负结果、组别召回、处理代价和未完成项均保留。', '', '## 提交文件', '']
    for variant in ('C0', 'F1', 'F2'):
        path = STATE / 'submissions' / variant / 'receipt.json'
        if path.exists():
            receipt = common.load_json(path)
            filename = next(name for name in receipt['files'] if name.startswith('submission'))
            lines.append(f"- {variant}：`submissions/{variant}/{filename}`，1000行，阈值0.5，比赛成绩尚未取得。")
    lines += ['', '已有D3仍等待每日提交额度，未重新生成、未自动上传。本轮不依据预测比例调整阈值，不推断逐图测试标签。', '',
              '训练配置、逐块损失、采样/处理指纹、对比配对记录、恢复检查、独立回放、处理诊断和原始错误记录均保留。完成清单只包括不可变产物，不哈希锁文件或实时状态。']
    common.atomic_bytes(STATE / '实验结果与提交说明.md', ('\n'.join(lines) + '\n').encode('utf-8'))
    common.atomic_json(STATE / 'handoff.json', {'state': 'completed_local_work', 'completed': value['completed'], 'competition_status': 'manual feedback pending', 'next': 'Upload the pre-frozen files as quota permits; do not tune thresholds/checkpoints using feedback', 'time': common.now()})
    return value


def finalize():
    validate_sources()
    available = [variant for variant in KINDS if (ROOT / 'runs' / configuration(variant)['run_id'] / 'result.json').exists()]
    for variant in available:
        verify_variant(variant)
        evaluate_treatments(variant)
        if variant in {'F1', 'F2'}:
            export(variant)
    from cross_group_v1_checks import verify_runs
    verification = verify_runs(available)
    require(verification['passed'], 'Final independent checks failed')
    value = report()
    immutable = [STATE / 'protocol.json', STATE / 'dependencies.json', STATE / 'raw_identity.json', STATE / 'verification/final.json', STATE / 'summary.json', STATE / '实验结果与提交说明.md']
    immutable += sorted((STATE / 'submissions').rglob('*.csv')) + sorted((STATE / 'submissions').rglob('freeze.json')) + sorted((STATE / 'submissions').rglob('receipt.json'))
    common.atomic_json(STATE / 'completion.json', {'state': 'completed_local_work', 'completed': value['completed'], 'formal_run_limit': 6, 'time': common.now(), 'files': {str(path.relative_to(STATE)): file_sha256(path) for path in immutable if path.exists()}})
    common.append_json(STATE / 'monitor_20min.jsonl', status('completed_local_work', variants=value['completed']))
    print(json.dumps({'event': 'study_completed', 'variants': value['completed'], 'competition_scores': 'pending'}), flush=True)


def run():
    validate_sources()
    require(not (STATE / 'completion.json').exists(), 'Completed study is immutable')
    common.reject_other_gpu_jobs()
    with run_lock(STATE / 'queue'), run_lock(ROOT / 'research/gpu_operation'):
        try:
            from cross_group_v1_checks import check
            if not (STATE / 'checks/receipt.json').exists():
                check()
            export('C0')
            for variant in ('E0', 'E1', 'E2', 'F1', 'F2', 'E3'):
                if variant == 'E3':
                    decision = gate_E3()
                    persist(STATE / 'conditional_decision.json', decision)
                    if not decision['run']:
                        common.append_json(STATE / 'attempt_ledger.jsonl', {'event': 'skipped_condition', 'variant': variant, 'decision': decision, 'time': common.now()})
                        continue
                allowed, estimate = admitted()
                if not allowed:
                    common.append_json(STATE / 'attempt_ledger.jsonl', {'event': 'skipped_time_budget', 'variant': variant, 'estimate_seconds': estimate, 'time': common.now()})
                    break
                train(variant)
                verify_variant(variant)
                if variant in {'F1', 'F2'}:
                    export(variant)
                if variant == 'E2':
                    analyze()
                common.append_json(STATE / 'monitor_20min.jsonl', status('stage_completed', variant=variant))
            finalize()
        except BaseException as error:
            common.atomic_json(STATE / 'error.json', {'error': repr(error), 'traceback': traceback.format_exc(), 'time': common.now()})
            status('failed', error=repr(error))
            raise


def main():
    parser = argparse.ArgumentParser(description='Frozen nine-hour single-seed cross-group supervision experiments')
    parser.add_argument('command', choices=('prepare', 'check', 'run', 'export-c0', 'analyze', 'finalize', 'report'))
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare()
    elif args.command == 'check':
        from cross_group_v1_checks import check
        check()
    elif args.command == 'run':
        run()
    elif args.command == 'export-c0':
        with run_lock(ROOT / 'research/gpu_operation'):
            export('C0')
    elif args.command == 'finalize':
        with run_lock(ROOT / 'research/gpu_operation'):
            finalize()
    elif args.command == 'report':
        report()
    else:
        analyze()


if __name__ == '__main__':
    main()

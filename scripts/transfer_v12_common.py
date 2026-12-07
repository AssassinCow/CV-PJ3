from collections import Counter
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import threading
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, roc_curve
import torch
from torch.utils.data import Dataset

import training_pool_v7 as parent
from evidence_v9_common import append, digest, freeze, load, read_rows, require, save, source_hashes, table
from exploration_v6_models import normalized
from src.data import to_tensor


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/transfer_v12_20261130'
SPLITS = ROOT / 'splits/transfer_v12_20261130'
PLAN = ROOT / '实验规划/PJ3_v12_同图迁移对照与新增相位证据_20261130.md'
VARIANTS = ('C0', 'D0', 'N0', 'P0', 'N68', 'P68')
RUNS = {name: ROOT / f'runs/V12_{name}_s17' for name in VARIANTS}
TARGET_BLOCKS = (1, 5, 10, 15, 20, 25, 30, 35, 40)
PROCESS_BLOCKS = (20, 35, 40)
CONDITIONS = ('raw', 'JPEG85', 'resize075_actual', 'resize075_JPEG85_actual', 'JPEG85_resize075_actual')
BOUNDARIES = ('JPEG80', 'resize0625_actual', 'resize0625_JPEG80_actual', 'JPEG80_resize0625_actual', 'resize_half_restore')
shared, bridge = parent.shared, parent.bridge


def timestamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def event(name, **values):
    record = {'event': name, 'at': timestamp(), 'pid': os.getpid(), **values}
    append(STATE / 'events.jsonl', record)
    print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)


def status(phase, **values):
    save(STATE / 'status.json', {'phase': phase, 'at': timestamp(), 'pid': os.getpid(), **values})


def monitor(stop):
    while not stop.wait(1200):
        record = load(STATE / 'status.json') if (STATE / 'status.json').exists() else {}
        try:
            result = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits'],
                                    capture_output=True, text=True, timeout=10, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            record['GPU'] = result.stdout.strip()
        except Exception as error:
            record['GPU_probe_error'] = repr(error)
        record.update(monitor_at=timestamp(), monitor_every_seconds=1200)
        save(STATE / 'monitor_latest.json', record)
        append(STATE / 'monitor_20min.jsonl', record)
        event('monitor_20min', snapshot=record)


def ordered(rows, role):
    return sorted(rows, key=lambda row: hashlib.sha256((role + '|' + row['image_id']).encode()).hexdigest())


def role(name):
    return read_rows(SPLITS / f'{name}.csv')


def training(variant):
    if variant in ('N68', 'P68'):
        return role('fit6800')
    return role('fit_C0' if variant == 'C0' else 'fit_D0')


def prepare_roles():
    current = read_rows(parent.MANIFEST)
    old = {row['image_id']: row for row in read_rows(ROOT / 'splits/manifest.csv')}
    links = {row['image_id']: row for row in read_rows(ROOT / 'research/competition_update_20261125/training_content_identity.csv') if row['old_image_id']}
    members = []
    for row in current:
        match = links.get(row['image_id'])
        previous = old[match['old_image_id']] if match else None
        if previous:
            require(row['label'] == previous['label'], 'Historical label mismatch')
        members.append({**row, 'historical_size': f'{previous["width"]}x{previous["height"]}' if previous else 'unmatched',
                        'historical_group': previous['group_id'] if previous else '', 'old_image_id': previous['image_id'] if previous else ''})
    require(len(members) == 8000 and len({row['group_id'] for row in members}) == 8000, 'Unexpected duplicate groups; review roles before training')
    fit = [row for row in members if row['split'] == 'train']
    development = [row for row in members if row['split'] == 'dev']
    real = ordered([row for row in fit if row['label'] == '0'], 'v12_target_real')
    ai = [row for row in fit if row['label'] == '1']
    historical = ordered([row for row in ai if row['historical_size'] == '1024x1024'], 'v12_target_AI')
    other = ordered([row for row in ai if row['historical_size'] != '1024x1024'], 'v12_other_AI')
    require((len(fit), len(development), len(real), len(historical), len(other)) == (6800, 1200, 3400, 427, 2973), 'Unexpected pool counts')
    target = historical[:200] + real[:427]
    coverage = historical[200:]
    pools = {'fit_C0': real[427:] + other[:2746] + coverage, 'fit_D0': real[427:] + other,
             'target627': target, 'dev1200': development, 'fit6800': fit}
    select, calibration = [], []
    for label in ('0', '1'):
        sorted_class = ordered([row for row in development if row['label'] == label], 'v12_selectcal')
        select.extend(sorted_class[:300])
        calibration.extend(sorted_class[300:])
    pools.update(select600=select, cal600=calibration)
    pools['panel256'] = sum([ordered([row for row in target if row['label'] == label], 'v12_processing_panel')[:128] for label in ('0', '1')], [])
    target_ids = {row['image_id'] for row in target}
    development_ids = {row['image_id'] for row in development}
    for name in ('fit_C0', 'fit_D0'):
        rows = pools[name]
        require(Counter(row['label'] for row in rows) == {'0': 2973, '1': 2973}, 'Training balance differs')
        require(not ({row['image_id'] for row in rows} & (target_ids | development_ids)), 'Training/evaluation ID overlap')
        for key in ('group_id', 'historical_group'):
            groups = {row[key] for row in rows if row[key]}
            require(not groups.intersection(row[key] for row in target + development if row[key]), 'Historical/current group crosses evaluation')
    require(not {row['image_id'] for row in select} & {row['image_id'] for row in calibration}, 'Selection/calibration ID overlap')
    require(sum(first['image_id'] != second['image_id'] for first, second in zip(pools['fit_C0'], pools['fit_D0'])) == 227, 'Matched slot count differs')
    for name, rows in pools.items():
        path = SPLITS / f'{name}.csv'
        if path.exists():
            require(read_rows(path) == rows, 'Frozen role changed: ' + name)
        else:
            table(path, rows)
    audit = load(bridge.current.STATE / 'dataset_audit.json')
    require(audit['training_duplicate_groups'] == 0 and not audit['near_duplicate_pairs'], 'Unresolved current near duplicates')
    pairs = [{'slot': index, 'C0_image_id': first['image_id'], 'D0_image_id': second['image_id'], 'label': first['label'],
              'same_image': first['image_id'] == second['image_id']} for index, (first, second) in enumerate(zip(pools['fit_C0'], pools['fit_D0']))]
    table(SPLITS / 'paired_slots.csv', pairs)
    receipt = {'passed': True, 'roles': {name: {'images': len(rows), 'classes': dict(Counter(row['label'] for row in rows)),
               'sha256': digest(SPLITS / f'{name}.csv')} for name, rows in pools.items()}, 'shared_training_images': 5719,
               'replaced_AI_pairs': 227, 'test_in_training': False, 'proxy_domain_not_verified_generator': True,
               'historical_group_overlap': 0, 'current_near_duplicate_pairs': 0, 'test_metadata_sha256': digest(bridge.current.STATE / 'test_manifest.csv')}
    save(STATE / 'roles_verification.json', receipt)
    return receipt


class Sampler:
    def __init__(self, rows):
        self.rows = rows
        self.indices = [np.array([index for index, row in enumerate(rows) if row['label'] == str(label)]) for label in (0, 1)]
        require(len(self.indices[0]) == len(self.indices[1]), 'Unbalanced sampler')
        self.cycle_steps = math.ceil(len(self.indices[0]) / 16)
        self.epoch = 0
        self.cycles = {}

    def cycle(self, number):
        if number not in self.cycles:
            random = parent.runtime.sample_rng(17, number, 0, 101)
            self.cycles[number] = [random.permutation(indices) for indices in self.indices]
        return self.cycles[number]

    def __len__(self):
        return 175

    def __iter__(self):
        for offset in range(175):
            step = self.epoch * 175 + offset
            cycle, position = divmod(step, self.cycle_steps)
            orders = self.cycle(cycle)
            keys = []
            for label in (0, 1):
                selected = orders[label][position * 16:position * 16 + 16].tolist()
                selected += orders[label][:16 - len(selected)].tolist()
                require(len(selected) == len(set(selected)) == 16, 'Duplicate ID within batch')
                permutation = parent.runtime.sample_rng(17, cycle, position, 9200 + label).permutation(16)
                conditions = [bridge.history.QUOTA[int(index)] for index in permutation]
                keys.extend((int(index), cycle, position, condition, 512, 0) for index, condition in zip(selected, conditions))
            yield keys

    def fingerprint(self):
        return hashlib.sha256(np.array([key[0] for batch in self for key in batch], dtype=np.int64).tobytes()).hexdigest()


def process(image, condition):
    if condition == 'raw':
        return image
    if condition in ('JPEG80', 'JPEG85'):
        return shared.jpeg(image, int(condition[4:]))
    if condition == 'resize_half_restore':
        return image.resize((256, 256), Image.Resampling.BILINEAR).resize((512, 512), Image.Resampling.BILINEAR)
    factor = .75 if '075' in condition else .625
    quality = 85 if '075' in condition else 80
    size = round(512 * factor)
    if condition.startswith('JPEG'):
        image = shared.jpeg(image, quality)
    image = image.resize((size, size), Image.Resampling.BILINEAR)
    if condition.startswith('resize') and 'JPEG' in condition:
        image = shared.jpeg(image, quality)
    require(condition in CONDITIONS + BOUNDARIES, 'Unknown V12 condition')
    return image


class EvaluationImages(Dataset):
    def __init__(self, rows, condition='raw'):
        self.rows, self.condition, self.array = rows, condition, None
        self.indices = {row['image_id']: index for index, row in enumerate(load(bridge.current.STATE / 'train_metadata.json')['records'])}
        require(all(row['image_id'] in self.indices for row in rows), 'Unknown labeled image ID')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if self.array is None:
            self.array = np.load(bridge.current.CACHE, mmap_mode='r')
        row = self.rows[index]
        image = process(Image.fromarray(np.array(self.array[self.indices[row['image_id']]], copy=True)), self.condition)
        return {'images': to_tensor(image).unsqueeze(0), 'label': int(row['label']), 'image_id': row['image_id'],
                'group_id': row['group_id'], 'condition': self.condition, 'small_image': False, 'input_upsampled': False}


def forward(model, images):
    return (model(normalized(images), raw_images=images) if hasattr(model, 'supplement') else model(normalized(images))).flatten()


def predict(model, batches):
    model.eval()
    rows = []
    with bridge.inference_settings(), torch.inference_mode():
        for batch in batches:
            images = batch['images'].cuda(non_blocking=True)
            values = []
            for start in range(0, len(images), 8):
                model.context(batch['image_ids'][start:start + 8])
                values.extend(forward(model, images[start:start + 8]).float().cpu().tolist())
            require(len(values) == len(batch['image_ids']) and all(math.isfinite(value) for value in values), 'Invalid inference')
            for index, value in enumerate(values):
                rows.append({'image_id': batch['image_ids'][index], 'label': int(batch['labels'][index]), 'condition': batch['conditions'][index],
                             'logit': value, 'probability': float(expit(value)), 'prediction': int(value >= 0), 'view_count': 1})
    return rows


def metrics(rows):
    require(bool(rows), 'Empty metric set')
    labels = np.array([int(row['label']) for row in rows])
    logits = np.array([float(row['logit']) for row in rows])
    require(set(labels) <= {0, 1} and np.isfinite(logits).all(), 'Metrics require finite labeled inputs')
    decisions = logits >= 0
    result = {'images': len(rows), 'real_images': int((labels == 0).sum()), 'AI_images': int((labels == 1).sum()),
              'accuracy': float(np.mean(decisions == labels)), 'bce': float(np.mean(np.logaddexp(0, logits) - labels * logits))}
    for label, name in ((0, 'real_recall'), (1, 'AI_recall')):
        result[name] = float(np.mean(decisions[labels == label] == label)) if (labels == label).any() else None
    if len(set(labels)) == 2:
        false_positive, true_positive, _ = roc_curve(labels, logits, drop_intermediate=False)
        result.update(auc=float(roc_auc_score(labels, logits)), balanced_accuracy=(result['real_recall'] + result['AI_recall']) / 2,
                      AI_recall_at_FPR10=float(true_positive[false_positive <= .1 + 1e-12].max()))
    else:
        result.update(auc=None, balanced_accuracy=None, AI_recall_at_FPR10=None)
    return result


def numeric(rows):
    return [{**row, 'label': int(row['label']), 'logit': float(row['logit']), 'probability': float(row['probability']),
             'prediction': int(row['prediction'])} for row in rows]


def distribution(variant, kind, block, rows, previous):
    logits = np.array([float(row['logit']) for row in rows])
    result = {'variant': variant, 'kind': kind, 'block': block, 'global_step': block * 175, 'images': len(rows),
              'predicted_AI': int((logits >= 0).sum()), 'predicted_real': int((logits < 0).sum()),
              'mean_AI_probability': float(expit(logits).mean()), 'mean_logit': float(logits.mean()), 'test_accuracy': None}
    if previous is not None:
        require([row['image_id'] for row in rows] == [row['image_id'] for row in previous], 'Adjacent test order mismatch')
        before = np.array([float(row['logit']) for row in previous])
        result.update(adjacent_flips=int(((before >= 0) != (logits >= 0)).sum()),
                      real_to_AI=int(((before < 0) & (logits >= 0)).sum()), AI_to_real=int(((before >= 0) & (logits < 0)).sum()),
                      adjacent_mean_logit_change=float((logits - before).mean()), rank_spearman=float(spearmanr(before, logits).statistic))
    return result

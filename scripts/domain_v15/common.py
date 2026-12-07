from collections import Counter
from datetime import datetime
import hashlib
import io
import json
import math
import os
from pathlib import Path
import threading
import time
from zoneinfo import ZoneInfo

os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import numpy as np
from PIL import Image
from scipy.special import expit
import torch
from torch.nn import functional
from torch.utils.data import Dataset

from pyramid_v14 import common as base
from pyramid_v14.atomic_io import read_text, write_text
from src.data import sample_rng, to_tensor


ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / 'research/domain_v15_20261202'
PLAN = ROOT / '实验规划/PJ3_v15_处理机制优化与异构表征探索_分阶段完整方案_20261202.md'
PANEL_BLOCKS = (5, 10, 15, 20, 25, 30, 35, 40)
PRESSURE = ('A_scale', 'A_pre420', 'A_mid420')
DAILY = ('A_raw', 'A_J75', 'A_J420') + PRESSURE
FACTORS = ('A_raw', 'A_scale', 'A_J444', 'A_J420', 'A_pre444', 'A_pre420', 'A_mid444', 'A_mid420', 'A_chroma')
BOUNDARIES = ('Q80_pre320', 'Q80_mid320', 'Q80_pre504', 'Q80_mid504', 'actual384')
require, digest, load, save, freeze, read_rows, table, numeric, metrics = (
    base.require, base.digest, base.load, base.save, base.freeze, base.read_rows, base.table, base.numeric, base.metrics)
_lock = threading.RLock()


def timestamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def event(name, **values):
    record = {'event': name, 'at': timestamp(), 'pid': os.getpid(), **values}
    STATE.mkdir(parents=True, exist_ok=True)
    with _lock, (STATE / 'events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)


def status(phase, **values):
    save(STATE / 'status.json', {'phase': phase, 'at': timestamp(), 'pid': os.getpid(), **values})


def setup():
    base.setup()


def role(name):
    path = STATE / 'roles' / (name + '.csv')
    return read_rows(path if path.exists() else base.STATE / 'roles' / (name + '.csv'))


def prepare_roles():
    base.verify_contract()
    for name in ('fit6800', 'fit5946', 'dev1200', 'select600', 'cal600', 'select_panel256', 'target627', 'target_panel256'):
        values = base.role(name)
        path = STATE / 'roles' / (name + '.csv')
        if path.exists():
            require(read_rows(path) == values, 'Role identity changed: ' + name)
        else:
            table(path, values)
    for label in ('0', '1'):
        values = sorted([row for row in role('cal600') if row['label'] == label],
                        key=lambda row: hashlib.sha256(('V15-cal|' + row['image_id']).encode()).hexdigest())
        for name, members in [('cal_fit300', values[:150]), ('cal_check300', values[150:])]:
            path = STATE / 'roles' / (name + '.csv')
            existing = read_rows(path) if path.exists() else []
            if any(row['label'] == label for row in existing):
                require([row for row in existing if row['label'] == label] == members, 'Calibration split differs')
            else:
                table(path, existing + members)
    fit_ids = {row['image_id'] for row in role('fit6800')}
    dev_ids = {row['image_id'] for row in role('dev1200')}
    target_ids = {row['image_id'] for row in role('target627')}
    require(not fit_ids & dev_ids and len(fit_ids) == 6800 and len(dev_ids) == 1200, 'Fit/dev ownership')
    require(not {row['image_id'] for row in role('fit5946')} & target_ids, 'Target leakage')
    require(not {row['image_id'] for row in role('cal_fit300')} & {row['image_id'] for row in role('cal_check300')}, 'Calibration overlap')


def source_snapshot(stage, filenames):
    paths = [ROOT / 'scripts/domain_v15' / name for name in filenames] + [PLAN]
    source_hashes = {str(path.relative_to(ROOT)): digest(path) for path in paths}
    source_hashes.update({str(path.relative_to(ROOT)): digest(path) for path in (STATE / 'roles').glob('*.csv')})
    payload = {'stage': stage, 'plan_sha256': digest(PLAN), 'source_hashes': source_hashes,
               'user_authorized_execution': True, 'seed': 17, 'EMA': False, 'test_training': False}
    freeze(STATE / 'contracts' / (stage + '.json'), payload)
    return digest(STATE / 'contracts' / (stage + '.json'))


def verify_stage(stage):
    contract = load(STATE / 'contracts' / (stage + '.json'))
    for name, expected in contract['source_hashes'].items():
        require(digest(ROOT / name) == expected, 'Frozen V15 source changed: ' + name)
    base.verify_contract()


def jpeg(image, quality=85, sampling=2):
    with io.BytesIO() as buffer:
        image.save(buffer, format='JPEG', quality=quality, subsampling=sampling, optimize=False, progressive=False)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert('RGB')


def color_roundtrip(image, reduce_chroma=False):
    pixels = np.asarray(image, dtype=np.float32) / 255
    red, green, blue = pixels.transpose(2, 0, 1)
    luminance = .299 * red + .587 * green + .114 * blue
    cb = -.168736 * red - .331264 * green + .5 * blue
    cr = .5 * red - .418688 * green - .081312 * blue
    if reduce_chroma:
        bands = torch.from_numpy(np.stack((cb, cr)))[None]
        bands = functional.interpolate(functional.avg_pool2d(bands, 2), size=image.size[::-1], mode='bilinear', align_corners=False)[0].numpy()
        cb, cr = bands
    recovered = np.stack((luminance + 1.402 * cr, luminance - .344136 * cb - .714136 * cr, luminance + 1.772 * cb), -1)
    clipped_fraction = float(((recovered < 0) | (recovered > 1)).mean())
    output = Image.fromarray(np.clip(np.round(recovered * 255), 0, 255).astype(np.uint8))
    return output, clipped_fraction


def process(image, condition):
    if condition == 'A_raw':
        return image
    if condition in ('A_chroma', 'A_color_control'):
        return color_roundtrip(image, condition == 'A_chroma')[0]
    if condition == 'actual384':
        return image.resize((384, 384), Image.Resampling.BILINEAR)
    size, quality = 384, 85
    sampling = 0 if '444' in condition else 2
    if condition.startswith('Q80_'):
        size, quality = int(condition[-3:]), 80
    if condition in ('A_J444', 'A_J420', 'A_J75'):
        return jpeg(image, 75 if condition == 'A_J75' else quality, sampling)
    require(condition in ('A_scale', 'A_pre444', 'A_pre420', 'A_mid444', 'A_mid420') + BOUNDARIES, 'Unknown condition: ' + condition)
    if 'pre' in condition:
        image = jpeg(image, quality, sampling)
    image = image.resize((size, size), Image.Resampling.BILINEAR)
    if 'mid' in condition:
        image = jpeg(image, quality, sampling)
    return image.resize((512, 512), Image.Resampling.BILINEAR)


def recipe(variant):
    return variant[2:] if variant.startswith('T_') else variant


def fit_role(variant):
    return 'fit5946' if variant.startswith('T_') else 'fit6800'


def processing_parent():
    return load(STATE / 'decisions/processing_parent.json')['selected']


def processing_recipe(variant):
    name = recipe(variant)
    return name if name in ('B0', 'B1', 'B2', 'B3') else processing_parent()


class Sampler(base.old.prior.Sampler):
    def __init__(self, rows, variant):
        super().__init__(rows)
        self.variant = variant

    def __iter__(self):
        mode = processing_recipe(self.variant)
        for keys in super().__iter__():
            selected = []
            cycle, position = keys[0][1:3]
            global_batch = self.epoch * 175 + position - (self.epoch * 175 % self.cycle_steps)
            for label in (0, 1):
                group = [key for key in keys if self.rows[key[0]]['label'] == str(label)]
                conditions = [base.bridge.effective_condition('J0', key[3]) for key in group]
                if mode == 'B2':
                    random = sample_rng(17, cycle, position, 15010 + label)
                    conditions = [(['raw'] + ['JPEG95'] * 3 + ['JPEG75'] * 12)[int(index)] for index in random.permutation(16)]
                encoded = [index for index, condition in enumerate(conditions) if condition != 'raw']
                random = sample_rng(17, cycle, position, 15020 + label)
                order = random.permutation(encoded).tolist()
                direct = len(encoded) if mode == 'B0' else (6 if mode == 'B2' else 4)
                before = (4 + ((cycle * self.cycle_steps + position) % 2)) if mode == 'B2' else 3
                before = 0 if mode == 'B0' else before
                chains = {index: 'direct' for index in encoded}
                for index in order[direct:direct + before]:
                    chains[index] = 'pre'
                for index in order[direct + before:]:
                    chains[index] = 'mid'
                for offset, key in enumerate(group):
                    chain = chains.get(offset, 'raw')
                    random = sample_rng(17, cycle, key[0], 15030)
                    size = round(512 * float(random.uniform(.70, .95))) if chain in ('pre', 'mid') else 512
                    kernel = 'bicubic' if random.random() < .5 else 'bilinear'
                    selected.append((*key[:4], conditions[offset], chain, size, kernel))
            yield selected


class TrainingImages(base.old.shared.TrainingImages):
    def __init__(self, rows, variant):
        super().__init__(rows)
        self.variant = variant
        self.mode = processing_recipe(variant)

    def __getitem__(self, key):
        index, cycle, position, original, condition, chain, size, kernel = key
        image = self._image(index)
        require(image.size == (512, 512) and image.mode == 'RGB', 'Training must be native512RGB')
        sampling = 0 if self.mode == 'B3' else 2
        quality = int(condition[4:]) if condition != 'raw' else None
        interpolation = Image.Resampling.BICUBIC if kernel == 'bicubic' else Image.Resampling.BILINEAR
        if chain in ('direct', 'pre'):
            image = jpeg(image, quality, sampling)
        if chain in ('pre', 'mid'):
            image = image.resize((size, size), interpolation)
            if chain == 'mid':
                image = jpeg(image, quality, sampling)
            image = image.resize((512, 512), interpolation)
        flipped = bool(sample_rng(17, cycle, index, 11).random() < .5)
        if flipped:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        row = self.rows[index]
        return {'images': to_tensor(image), 'label': int(row['label']), 'image_id': row['image_id'],
                'condition': condition, 'original': original, 'chain': chain, 'scale': size, 'kernel': kernel,
                'subsampling': sampling if quality else None, 'jpeg_count': int(quality is not None),
                'resize_count': 2 if chain in ('pre', 'mid') else 0, 'flipped': flipped,
                'data_cycle': cycle + 1, 'data_position': position + 1, 'historical_group': base.old.historical_group(row)}


class EvaluationImages(base.EvaluationImages):
    def __getitem__(self, index):
        if self.array is None:
            self.array = np.load(base.bridge.current.CACHE, mmap_mode='r')
        row = self.rows[index]
        image = Image.fromarray(np.array(self.array[self.indices[row['image_id']]], copy=True))
        return {'images': to_tensor(process(image, self.condition)), 'label': int(row['label']),
                'image_id': row['image_id'], 'condition': self.condition}


loader, collate, TestImages, save_checkpoint = base.loader, base.collate, base.TestImages, base.save_checkpoint


def forward(model, images):
    if getattr(model, 'v15_raw_input', False) or (hasattr(model, 'v14_recipe') and model.v14_recipe != 'H1'):
        return model(images).flatten()
    normalized = base.normalized(images)
    return (model(normalized, raw_images=images) if hasattr(model, 'supplement') else model(normalized)).flatten()


def predict(model, batches, context=None):
    model.eval()
    rows = []
    with base.bridge.inference_settings(), torch.inference_mode():
        for batch_index, batch in enumerate(batches):
            if hasattr(model, 'context'):
                model.context(batch['image_ids'])
            values = forward(model, torch.stack(batch['images']).cuda(non_blocking=True)).float().cpu().tolist()
            require(all(math.isfinite(value) for value in values), 'Nonfinite evaluation')
            rows.extend({'image_id': identity, 'label': int(label), 'condition': condition, 'logit': value,
                         'probability': float(expit(value)), 'prediction': int(value >= 0)}
                        for identity, label, condition, value in zip(batch['image_ids'], batch['labels'], batch['condition'], values))
            if context and batch_index % 20 == 0:
                status('evaluation', **context, inference_batch=batch_index + 1)
    return rows


def rate_for(step):
    return base.rate_for(step)


def configuration(variant):
    return {'variant': variant, 'seed': 17, 'fit_role': fit_role(variant), 'select_role': 'select600',
            'processing': processing_recipe(variant), 'updates': 7000, 'blocks': 40, 'updates_per_block': 175,
            'batch_size': 32, 'microbatch': 8, 'learning_rate': 3e-4, 'weight_decay': 1e-4,
            'warmup_updates': 875, 'cosine_horizon': 26250, 'quarter_LR_step': 5250, 'gradient_clip': 10,
            'label_smoothing': .05 if recipe(variant) == 'C1' else 0., 'EMA': False, 'threshold': .5,
            'AMP': 'BF16', 'evaluation': 'FP32', 'TF32': False, 'plan_sha256': digest(PLAN),
            'dataset_revision': '815319ff253dce73b08e4e7c19f5e857127bf0df', 'pretrained': False,
            'test_training': False, 'test_each_block': False}


def group_metrics(rows):
    metadata = {row['image_id']: row for row in role('fit6800') + role('dev1200')}
    groups = sorted({(row['label'], base.old.historical_group(metadata[row['image_id']])) for row in rows})
    return [{'label': label, 'historical_group': group, **metrics([row for row in rows if row['label'] == label and base.old.historical_group(metadata[row['image_id']]) == group])}
            for label, group in groups]


def run_path(variant):
    return ROOT / 'runs' / ('V15_' + variant + '_s17')


def monitor(stop):
    while not stop.wait(1200):
        snapshot = load(STATE / 'status.json') if (STATE / 'status.json').exists() else {}
        save(STATE / 'monitor_latest.json', {'at': timestamp(), 'status': snapshot, 'assistant_monitoring_required': True})

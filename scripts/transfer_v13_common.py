import math
import os
from pathlib import Path
import subprocess
from zoneinfo import ZoneInfo
from datetime import datetime

os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

import transfer_v12_common as prior
from evidence_v9_common import append, digest, freeze, load, read_rows, require, save, source_hashes, table
from exploration_v6_models import normalized
from src.data import sample_rng, to_tensor


ROOT = prior.ROOT
STATE = ROOT / 'research/transfer_v13_20261201'
PLAN = ROOT / '实验规划/PJ3_v13_处理覆盖收敛与异构证据完整实验方案_20261201.md'
VARIANTS = ('L0', 'L1', 'R1', 'R2', 'D1', 'W1', 'N1', 'S1', 'A1')
RUNS = {name: ROOT / f'runs/V13_{name}_s17' for name in VARIANTS + ('J1', 'F8')}
PANEL_BLOCKS = (1, 5, 10, 20, 30, 35, 40, 41, 45, 50)
CONDITIONS = ('raw', 'JPEG75', 'JPEG85', 'resize075_restore', 'resize075_actual',
              'resize075_JPEG85_actual', 'JPEG85_resize075_actual')
BOUNDARIES = ('JPEG80', 'resize0625_actual', 'resize0625_restore', 'resize0625_JPEG80_actual',
              'JPEG80_resize0625_actual', 'resize0625_JPEG80_restore', 'JPEG80_resize0625_restore', 'resize_half_restore')
parent, shared, bridge = prior.parent, prior.shared, prior.bridge


def timestamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def event(name, **values):
    record = {'event': name, 'at': timestamp(), 'pid': os.getpid(), **values}
    append(STATE / 'events.jsonl', record)
    print(__import__('json').dumps(record, ensure_ascii=False, allow_nan=False), flush=True)


def status(phase, **values):
    save(STATE / 'status.json', {'phase': phase, 'at': timestamp(), 'pid': os.getpid(), **values})


def monitor(stop):
    while not stop.wait(1200):
        snapshot = load(STATE / 'status.json') if (STATE / 'status.json').exists() else {}
        try:
            result = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits'],
                                    capture_output=True, text=True, timeout=10, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            snapshot['GPU'] = result.stdout.strip()
        except Exception as error:
            snapshot['GPU_probe_error'] = repr(error)
        snapshot.update(monitor_at=timestamp(), monitor_every_seconds=1200)
        save(STATE / 'monitor_latest.json', snapshot)
        append(STATE / 'monitor_20min.jsonl', snapshot)
        event('monitor_20min', snapshot=snapshot)


def roles():
    return {name: read_rows(STATE / 'roles' / f'{name}.csv') for name in ('fit6800', 'fit5946', 'dev1200', 'target627', 'panel256', 'target_panel256')}


def training(variant):
    return read_rows(STATE / 'roles' / ('fit5946.csv' if variant == 'D1' else 'fit6800.csv'))


def historical_group(row):
    size = row['historical_size']
    if size == 'unmatched':
        return 'unmatched'
    width, height = map(int, size.split('x'))
    if int(row['label']) == 1:
        return size
    edge = min(width, height)
    return 'short_le250' if edge <= 250 else 'short251_400' if edge <= 400 else 'short401_600' if edge <= 600 else 'short_gt600'


class Sampler(prior.Sampler):
    def __init__(self, rows, variant):
        super().__init__(rows)
        self.variant = variant

    def __iter__(self):
        for keys in super().__iter__():
            if self.variant not in ('R1', 'R2', 'D1', 'J1'):
                yield keys
                continue
            scales = [512] * 32
            cycle, position = keys[0][1:3]
            for label in (0, 1):
                positions = [index for index, key in enumerate(keys) if int(self.rows[key[0]]['label']) == label]
                random = sample_rng(17, cycle, position, 13700 + label)
                order = np.roll(random.permutation(positions), cycle % 16)
                for index in order[8:12]:
                    scales[int(index)] = 448
                for index in order[12:16]:
                    scales[int(index)] = 384
            yield [(*key[:4], scales[index], key[5]) for index, key in enumerate(keys)]


class TrainingImages(shared.TrainingImages):
    def __init__(self, rows, variant):
        super().__init__(rows)
        self.variant = variant
        self.actual_only = variant == 'R2' or (variant == 'J1' and load(STATE / 'combination_decision.json').get('processing_parent') == 'R2')

    def __getitem__(self, key):
        index, cycle, position, original, scale, reference = key
        image = self._image(index)
        require(image.size == (512, 512) and image.mode == 'RGB', 'Unexpected training image geometry')
        if scale != 512:
            image = image.resize((scale, scale), Image.Resampling.BICUBIC)
            if not self.actual_only:
                image = image.resize((512, 512), Image.Resampling.BICUBIC)
        condition = bridge.effective_condition('J0', original)
        if condition != 'raw':
            image = shared.jpeg(image, int(condition[4:]))
        flipped = bool(sample_rng(17, cycle, index, 11).random() < .5)
        if flipped:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        row = self.rows[index]
        return {'images': to_tensor(image), 'label': int(row['label']), 'image_id': row['image_id'],
                'condition': condition, 'original': original, 'scale': scale, 'flipped': flipped,
                'data_cycle': cycle + 1, 'data_position': position + 1, 'reference': reference,
                'resize_count': (1 if self.actual_only else 2) if scale != 512 else 0,
                'jpeg_count': int(condition != 'raw'), 'historical_group': historical_group(row)}


def collate(items):
    result = {name: [item[name] for item in items] for name in items[0]}
    result['labels'] = torch.tensor(result.pop('label'), dtype=torch.float32)
    result['image_ids'] = result.pop('image_id')
    return result


def process(image, condition):
    require(condition in CONDITIONS + BOUNDARIES, 'Unknown V13 evaluation condition')
    if condition == 'raw':
        return image
    if condition.startswith('JPEG') and '_' not in condition:
        return shared.jpeg(image, int(condition[4:]))
    if condition == 'resize075_restore':
        return image.resize((384, 384), Image.Resampling.BILINEAR).resize((512, 512), Image.Resampling.BILINEAR)
    if condition == 'resize_half_restore':
        return shared.processing(image, condition)
    factor = .75 if '075' in condition else .625
    quality = 85 if '075' in condition else 80
    if condition.startswith('JPEG'):
        image = shared.jpeg(image, quality)
    size = round(512 * factor)
    image = image.resize((size, size), Image.Resampling.BILINEAR)
    if condition.startswith('resize') and 'JPEG' in condition:
        image = shared.jpeg(image, quality)
    if condition.endswith('_restore'):
        image = image.resize((512, 512), Image.Resampling.BILINEAR)
    return image


class EvaluationImages(prior.EvaluationImages):
    def __getitem__(self, index):
        if self.array is None:
            self.array = np.load(bridge.current.CACHE, mmap_mode='r')
        row = self.rows[index]
        image = process(Image.fromarray(np.array(self.array[self.indices[row['image_id']]], copy=True)), self.condition)
        return {'images': to_tensor(image).unsqueeze(0), 'label': int(row['label']), 'image_id': row['image_id'],
                'group_id': row['group_id'], 'condition': self.condition, 'small_image': False, 'input_upsampled': False}


forward, predict, metrics, numeric = prior.forward, prior.predict, prior.metrics, prior.numeric


def distribution(variant, kind, block, rows, previous):
    result = prior.distribution(variant, kind, block, rows, previous)
    logits = np.array([row['logit'] for row in rows])
    probability = np.array([row['probability'] for row in rows])
    result.update(median_AI_probability=float(np.median(probability)), near_threshold_040_060=int(((probability >= .4) & (probability <= .6)).sum()),
                  abs_logit_below1=int((np.abs(logits) < 1).sum()))
    for quantile in (.1, .25, .5, .75, .9):
        result[f'logit_q{int(quantile*100):02d}'] = float(np.quantile(logits, quantile))
    return result

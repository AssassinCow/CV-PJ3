"""Full-frame adapters around the frozen, deterministic V26 processing helpers."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from local_bag_v26 import data as source

ROOT = Path(__file__).resolve().parents[2]
ROLE_SOURCE = ROOT / 'research/complementary_residual_v23_20261207/roles'
NATIVE = ROOT / 'data/versions/ai_detection_20261125/cache/train_rgb.npy'
Sampler, collate, loader = source.Sampler, source.collate, source.loader


def read_rows(path):
    import csv
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def role(name):
    return read_rows(ROLE_SOURCE / (name + '.csv'))


def full_frame_pixels(pixels, step, pair):
    params = source.ticket(step, pair)
    # Keep the original random draw sequence while ignoring its patch-only coordinates.
    params = {k: v for k, v in params.items() if k != 'coordinates_yx'}
    result = source.transform(pixels, params)
    if result.shape != (512, 512, 3):
        raise RuntimeError('Full-frame input contract violated')
    return result, params


class TrainingFrames(Dataset):
    def __init__(self, rows):
        if any(r['split'] != 'train' for r in rows):
            raise ValueError('Only fit6800 may enter optimizer updates or BN calibration')
        self.rows = rows
        mapping = source.native_indices()
        self.indices = [mapping[r['image_id']] for r in rows]
        self.array = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        if self.array is None:
            self.array = np.load(NATIVE, mmap_mode='r')
        index, step, pair = key
        pixels, params = full_frame_pixels(self.array[self.indices[index]], step, pair)
        row = self.rows[index]
        return {'images': torch.from_numpy(pixels).permute(2, 0, 1).contiguous(),
            'label': int(row['label']), 'image_id': row['image_id'], 'step': step, 'pair': pair,
            'ticket': json.dumps(params, sort_keys=True),
            'pixel_sha256': hashlib.sha256(pixels.tobytes()).hexdigest()}


class EvaluationFrames(Dataset):
    def __init__(self, name, condition, run):
        if name not in ('select600', 'cal600'):
            raise ValueError('Unexpected development role')
        if name == 'cal600' and not (Path(run) / 'decisions/finalists_before_cal.json').exists():
            raise RuntimeError('cal600 requires frozen candidates for this V27 run')
        self.rows = role(name)
        digest = hashlib.sha256(json.dumps([(r['image_id'], int(r['label'])) for r in self.rows]).encode()).hexdigest()
        self.path = source.c.ARCHIVE / digest[:12] / (condition + '.npy')
        receipt = json.loads(self.path.with_suffix('.json').read_text(encoding='utf-8-sig'))
        if receipt['role'] != name or receipt['condition'] != condition or receipt['images'] != 600:
            raise RuntimeError('Panel identity mismatch')
        if self.path.stat().st_size != receipt['bytes']:
            raise RuntimeError('Incomplete development panel')
        expected = source.c.sha(ROOT / 'scripts/history_control_v22/data.py')
        if receipt['source_sha256'] != expected:
            raise RuntimeError('Development panel source mismatch')
        self.array = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if self.array is None:
            self.array = np.load(self.path, mmap_mode='r')
        row = self.rows[index]
        return {'images': torch.from_numpy(np.array(self.array[index], copy=True)).permute(2, 0, 1).contiguous(),
                'image_id': row['image_id'], 'label': int(row['label'])}


class TestFrames(Dataset):
    def __init__(self, state):
        if not (Path(state) / 'all_variants_before_test.json').exists():
            raise RuntimeError('Both variants must be frozen before test inference')
        self.rows = read_rows(ROOT / 'research/competition_update_20261125/test_manifest.csv')
        if [r['image_id'] for r in self.rows] != [r['image_id'] for r in role('test1000')]:
            raise RuntimeError('Test identity mismatch')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        base = ROOT / 'data/versions/ai_detection_20261125'
        path = (base / row['image_path']).resolve()
        if not path.is_relative_to((base / 'dataset/test').resolve()):
            raise RuntimeError('Test image path escaped its root')
        with Image.open(path) as image:
            pixels = np.array(image.convert('RGB'), copy=True)
        if pixels.shape != (512, 512, 3):
            raise RuntimeError('Unexpected test dimensions')
        return {'images': torch.from_numpy(pixels).permute(2, 0, 1).contiguous(),
                'image_id': row['image_id'], 'label': -1}

import hashlib
import io
import json

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader

from local_bag_v26 import common as c


def seed_rng(*parts):
    return np.random.default_rng(np.random.SeedSequence(parts))


def native_indices():
    return {row['image_id']: index for index, row in enumerate(c.load(c.METADATA)['records'])}


def jpeg(image, quality, subsampling):
    with io.BytesIO() as buffer:
        image.save(buffer, format='JPEG', quality=int(quality), subsampling=int(subsampling),
                   optimize=False, progressive=False)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert('RGB')


def ticket(step, pair):
    rng = seed_rng(17, step, pair, 26031)
    quality = int(rng.integers(95, 99)) if rng.random() < .2 else int(rng.integers(75, 95))
    coords = [(row * 256 + int(rng.integers(129)), col * 256 + int(rng.integers(129)))
              for row in range(2) for col in range(2)]
    return {'chain': str(rng.choice(['direct', 'pre', 'mid'], p=[.4, .3, .3])),
            'quality': quality, 'subsampling': int(rng.choice([2, 1, 0], p=[.8, .1, .1])),
            'edge': round(512 * float(rng.uniform(.8, 1.))),
            'down_kernel': str(rng.choice(['bilinear', 'bicubic', 'lanczos', 'area'])),
            'up_kernel': str(rng.choice(['bilinear', 'bicubic', 'lanczos'])),
            'D4': int(rng.integers(8)), 'coordinates_yx': coords}


def resize(image, edge, kernel):
    if kernel == 'area':
        return Image.fromarray(cv2.resize(np.asarray(image), (edge, edge), interpolation=cv2.INTER_AREA))
    names = {'bilinear': Image.Resampling.BILINEAR, 'bicubic': Image.Resampling.BICUBIC,
             'lanczos': Image.Resampling.LANCZOS}
    return image.resize((edge, edge), names[kernel])


def transform(pixels, params):
    image = Image.fromarray(np.array(pixels, copy=True))
    if params['chain'] in ('direct', 'pre'):
        image = jpeg(image, params['quality'], params['subsampling'])
    if params['chain'] != 'direct':
        image = resize(image, params['edge'], params['down_kernel'])
        if params['chain'] == 'mid':
            image = jpeg(image, params['quality'], params['subsampling'])
        image = resize(image, 512, params['up_kernel'])
    output = np.rot90(np.asarray(image), params['D4'] % 4)
    if params['D4'] >= 4:
        output = np.flip(output, 1)
    return np.array(output, copy=True, order='C')


class Sampler:
    def __init__(self, rows, start_step=0, steps=200):
        self.rows, self.start_step, self.steps = rows, start_step, steps
        self.groups = [np.array([i for i, r in enumerate(rows) if int(r['label']) == label]) for label in (0, 1)]
        c.require([len(x) for x in self.groups] == [3400, 3400], 'fit6800 balance required')

    def __len__(self):
        return self.steps

    def __iter__(self):
        cycles = {}
        for step in range(self.start_step, self.start_step + self.steps):
            cycle, position = divmod(step, 213)
            if cycle not in cycles:
                random = seed_rng(17, cycle, 0, 101)
                cycles[cycle] = [random.permutation(group) for group in self.groups]
            selected = []
            for order in cycles[cycle]:
                indices = order[position * 16:position * 16 + 16].tolist()
                if len(indices) < 16:
                    indices += order[:16 - len(indices)].tolist()
                c.require(len(set(indices)) == 16, 'duplicate original inside half-batch')
                selected.append(indices)
            yield [(index, step, pair) for pair in range(16) for index in (selected[0][pair], selected[1][pair])]


class TrainingBags(Dataset):
    def __init__(self, rows):
        c.require(all(r['split'] == 'train' for r in rows), 'development entered training')
        self.rows = rows
        mapping = native_indices()
        self.indices = [mapping[r['image_id']] for r in rows]
        self.array = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        if self.array is None:
            self.array = np.load(c.NATIVE, mmap_mode='r')
        index, step, pair = key
        params = ticket(step, pair)
        pixels = transform(self.array[self.indices[index]], params)
        patches = np.stack([pixels[y:y + 128, x:x + 128] for y, x in params['coordinates_yx']])
        c.require(patches.shape == (4, 128, 128, 3), 'patch geometry')
        row = self.rows[index]
        return {'images': torch.from_numpy(patches).permute(0, 3, 1, 2).contiguous(),
                'label': int(row['label']), 'image_id': row['image_id'], 'step': step, 'pair': pair,
                'ticket': json.dumps(params, sort_keys=True),
                'pixel_sha256': hashlib.sha256(patches.tobytes()).hexdigest()}


def collate(items):
    return {'images': torch.stack([i['images'] for i in items]),
            'labels': torch.tensor([i['label'] for i in items], dtype=torch.float32),
            'metadata': [{k: v for k, v in i.items() if k != 'images'} for i in items]}


def loader(dataset, sampler=None, batch_size=8, workers=2):
    options = {'num_workers': workers, 'pin_memory': True, 'collate_fn': collate,
               'generator': torch.Generator().manual_seed(26017)}
    if workers:
        options.update(persistent_workers=True, prefetch_factor=2)
    return DataLoader(dataset, batch_sampler=sampler, **options) if sampler is not None else DataLoader(dataset, batch_size=batch_size, shuffle=False, **options)


def panel_path(role, condition):
    c.require(role in ('select600', 'cal600'), 'invalid development role')
    if role == 'cal600':
        c.require((c.STATE / 'decisions/finalists_before_cal.json').exists(), 'cal600 before finalist freeze')
    rows = c.role(role)
    identity = hashlib.sha256(json.dumps([(r['image_id'], int(r['label'])) for r in rows]).encode()).hexdigest()
    path = c.ARCHIVE / identity[:12] / (condition + '.npy')
    receipt = c.load(path.with_suffix('.json'))
    c.require(receipt['role'] == role and receipt['condition'] == condition and receipt['images'] == 600, 'panel identity')
    c.require(path.stat().st_size == receipt['bytes'], 'panel incomplete')
    c.require(receipt['source_sha256'] == c.sha(c.ROOT / 'scripts/history_control_v22/data.py'), 'panel source differs')
    return path


class EvaluationImages(Dataset):
    def __init__(self, role, condition):
        self.rows = c.role(role)
        self.path = panel_path(role, condition)
        self.array = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if self.array is None:
            self.array = np.load(self.path, mmap_mode='r')
        row = self.rows[index]
        return {'images': torch.from_numpy(np.array(self.array[index], copy=True)).permute(2, 0, 1).contiguous(),
                'image_id': row['image_id'], 'label': int(row['label'])}


class TestImages(Dataset):
    def __init__(self):
        c.require((c.STATE / 'decisions/final_before_test.json').exists(), 'test inference before freeze')
        self.rows = c.read_rows(c.ROOT / 'research/competition_update_20261125/test_manifest.csv')
        c.require([r['image_id'] for r in self.rows] == [r['image_id'] for r in c.role('test1000')], 'test ID order changed')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        data = c.ROOT / 'data/versions/ai_detection_20261125'
        path = (data / row['image_path']).resolve()
        c.require(path.is_relative_to((data / 'dataset/test').resolve()), 'test path escaped declared root')
        with Image.open(path) as image:
            pixels = np.array(image.convert('RGB'), copy=True)
        c.require(pixels.shape == (512, 512, 3), 'unexpected test geometry')
        return {'images': torch.from_numpy(pixels).permute(2, 0, 1).contiguous(), 'image_id': row['image_id'], 'label': -1}

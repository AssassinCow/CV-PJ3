import hashlib
import io
import json
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from src.data import sample_rng, to_tensor
from history_control_v22 import common as shared
from history_v17 import common as legacy
from robust_single_v19.data import process as unseen_process


def process(image, condition, identity):
    if condition == 'P0_RAW':
        return image
    if condition.startswith('V17_'):
        return legacy.process(image, condition.removeprefix('V17_'), identity)
    if condition.startswith('U'):
        return unseen_process(image, condition, identity)
    jpeg = legacy.old.jpeg
    if condition == 'P1_J75':
        return jpeg(image, 75, 2)
    quality = 85 if condition == 'P5_MID384_Q85' else 75
    edge = 448 if condition == 'P4_MID448' else 384
    if condition == 'P2_PRE384':
        image = jpeg(image, quality, 2)
    image = image.resize((edge, edge), Image.Resampling.BILINEAR)
    if condition != 'P2_PRE384':
        image = jpeg(image, quality, 2)
    return image.resize((512, 512), Image.Resampling.BILINEAR)


class Sampler(legacy.Sampler):
    def __init__(self, members, recipe='M', seed=17):
        super().__init__(members, 'M', seed)
        self.factor_recipe = recipe

    def __iter__(self):
        for offset, originals in enumerate(super().__iter__()):
            step = self.epoch * 175 + offset
            changed = list(originals)
            if self.factor_recipe in ('NR', 'NR_GE'):
                for label in (0, 1):
                    positions = [position for position, key in enumerate(originals)
                                 if int(self.rows[key[0]]['label']) == label and key[4] == 'raw']
                    shared.require(len(positions) == 6, 'NR original raw quota')
                    random = sample_rng(self.seed, originals[0][1], originals[0][2], 22010 + label)
                    quality_order = random.permutation(positions).tolist()
                    high_quality = set(quality_order[:[1, 1, 1, 1, 2][step % 5]])
                    for position in positions:
                        key = list(changed[position])
                        key[4], key[5] = ('JPEG95' if position in high_quality else 'JPEG75'), 'direct'
                        key[8] = {**key[8], 'NR_added': True}
                        changed[position] = tuple(key)
            if self.factor_recipe in ('GE', 'NR_GE'):
                for position, original in enumerate(originals):
                    if original[5] not in ('pre', 'mid'):
                        continue
                    key = list(changed[position])
                    random = sample_rng(self.seed, key[1], key[0], 22040)
                    short = int(random.integers(400, 513))
                    horizontal = bool(random.integers(0, 2))
                    start = int(random.integers(0, 513 - short))
                    inset = (512 - short) // 2
                    rectangle = [0, start, 512, start + short] if horizontal else [start, 0, start + short, 512]
                    effective = [inset, start, inset + short, start + short] if horizontal else [start, inset, start + short, inset + short]
                    key[6] = round(short * key[8]['factor'])
                    key[8] = {**key[8], 'm': short, 'orientation': 'horizontal' if horizontal else 'vertical',
                              'rectangle': rectangle, 'effective_box': effective, 'GE_added': True}
                    changed[position] = tuple(key)
            yield changed


class TrainingImages(legacy.TrainingImages):
    def __init__(self, members, recipe='M', seed=17):
        super().__init__(members, 'M', seed)
        self.factor_recipe = recipe

    def __getitem__(self, key):
        index, cycle, position, original, condition, chain, edge, kernel, meta = key
        image = self._image(index)
        quality = int(condition[4:]) if condition != 'raw' else None
        recipe = 'R0' if meta.get('GE_added') else 'M'
        image, geometry = legacy.transform(image, recipe, chain, quality, edge, kernel, meta)
        flipped = bool(sample_rng(self.seed, cycle, index, 11).random() < .5)
        if flipped:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        row = self.rows[index]
        return {'images': to_tensor(image), 'label': int(row['label']), 'image_id': row['image_id'],
                'condition': condition, 'original': original, 'chain': chain, 'scale': edge, 'kernel': kernel,
                'subsampling': 2 if quality else None, 'jpeg_count': int(quality is not None),
                'resize_count': 2 if chain in ('pre', 'mid') else 0, 'flipped': flipped,
                'data_cycle': cycle + 1, 'data_position': position + 1,
                'historical_group': legacy.old.base.old.historical_group(row),
                'geometry_json': json.dumps({**meta, **geometry}, sort_keys=True),
                'pixel_sha256': hashlib.sha256(image.tobytes()).hexdigest()}


def collate(items):
    result = {field: [item[field] for item in items] for field in items[0]}
    result['labels'] = torch.tensor(result.pop('label'), dtype=torch.float32)
    result['image_ids'] = result.pop('image_id')
    return result


def loader(dataset, sampling=None, batch_size=8, workers=4):
    options = {'num_workers': workers, 'pin_memory': True,
               'generator': torch.Generator().manual_seed(10017), 'collate_fn': collate}
    if workers:
        options.update(persistent_workers=True, prefetch_factor=2)
    if sampling is None:
        return DataLoader(dataset, batch_size=batch_size, shuffle=False, **options)
    return DataLoader(dataset, batch_sampler=sampling, **options)


def cache_path(role, condition):
    source = shared.digest(__file__)
    identity = shared.identity_hash(shared.role(role))
    return shared.STATE / 'cache' / source[:12] / identity[:12] / (condition + '.npy')


def cache(role, condition):
    path = cache_path(role, condition)
    receipt = path.with_suffix('.json')
    if receipt.exists():
        saved = shared.load(receipt)
        shared.require(path.exists() and saved['bytes'] == path.stat().st_size, 'Panel cache incomplete')
        return path
    members = shared.role(role)
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.lib.format.open_memmap(path, mode='w+', dtype=np.uint8, shape=(len(members), 512, 512, 3))
    if role == 'test1000':
        shared.require((shared.STATE / 'decisions/final_before_test.json').exists(), 'New test evaluation before freeze')
        native = legacy.TestImages()
        shared.require([row['image_id'] for row in native.rows] == [row['image_id'] for row in members], 'Test order mismatch')
    else:
        native = legacy.EvaluationImages(members, 'A_raw')
        native.array = np.load(legacy.old.base.bridge.current.CACHE, mmap_mode='r')
    pixel_digest = hashlib.sha256()
    started = time.perf_counter()
    for position, row in enumerate(members):
        if role == 'test1000':
            item = native[position]['images'].permute(1, 2, 0).mul(255).round().byte().numpy()
        else:
            item = native.array[native.indices[row['image_id']]]
        image = process(Image.fromarray(np.array(item, copy=True)), condition, row['image_id'])
        pixels = np.asarray(image, dtype=np.uint8)
        array[position] = pixels
        pixel_digest.update(pixels.tobytes())
        if position % 100 == 0:
            shared.status('panel_cache', role=role, condition=condition, images=position, total=len(members))
    array.flush()
    del array
    shared.save(receipt, {'images': len(members), 'condition': condition, 'role': role,
                         'bytes': path.stat().st_size, 'pixel_sha256': pixel_digest.hexdigest(),
                         'source_sha256': shared.digest(__file__), 'seconds': time.perf_counter() - started})
    return path


class CachedImages(Dataset):
    def __init__(self, role, condition):
        self.rows = shared.role(role)
        self.condition = condition
        self.path = cache(role, condition)
        self.array = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if self.array is None:
            self.array = np.load(self.path, mmap_mode='r')
        row = self.rows[index]
        return {'images': to_tensor(Image.fromarray(np.array(self.array[index], copy=True))),
                'label': int(row['label']), 'image_id': row['image_id'], 'condition': self.condition}

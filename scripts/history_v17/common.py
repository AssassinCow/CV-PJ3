from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional

from architecture_methods_models_v1 import Ferret
from domain_v15 import common as old
from hypotheses_v16 import common as v16
from src.data import sample_rng, to_tensor


ROOT = old.ROOT
STATE = ROOT / 'research/history_v17_20261203'
PLAN = ROOT / '实验规划/PJ3_v17_历史覆盖与残差表征匹配_分阶段完整实验方案_20261203.md'
require, digest, load, save, freeze, read_rows, table, numeric, metrics = (
    old.require, old.digest, old.load, old.save, old.freeze, old.read_rows, old.table, old.numeric, old.metrics)
timestamp, save_checkpoint, loader, collate = old.timestamp, old.save_checkpoint, old.loader, old.collate
from history_v17.transport import loader
DAILY, PRESSURE, BOUNDARIES = old.DAILY, old.PRESSURE, old.BOUNDARIES
NEW = ('W256_raw', 'W256_mid', 'W480_raw', 'W480_mid',
       'C_raw', 'C_pre', 'C_mid', 'R_raw', 'R_pre', 'R_mid')
PANEL_BLOCKS = (5, 10, 15, 20, 25, 30, 35, 40)
NEW_BLOCKS = (20, 30, 35, 40)
TAIL_PANEL = ('A_pre420', 'A_mid420', 'W256_mid', 'C_mid', 'R_mid')


def event(event_type, **values):
    record = {'event': event_type, 'at': timestamp(), 'pid': os.getpid(), **values}
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / 'events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)


def status(phase, **values):
    save(STATE / 'status.json', {'phase': phase, 'at': timestamp(), 'pid': os.getpid(), **values})


def role(name):
    return read_rows(STATE / 'roles' / (name + '.csv'))


def setup(seed=17):
    old.base.bridge.legacy.seed_everything(seed)
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')


def run_path(name):
    return ROOT / 'runs' / ('V17_' + name)


def specification(name):
    parts = name.split('_')
    seed = int(parts[-1][1:])
    recipe = '_'.join(parts[:-1])
    transfer = recipe.startswith('T_')
    if transfer:
        recipe = recipe[2:]
    tail = recipe.startswith('END_') or recipe.startswith('HEND_')
    if tail:
        config = load(STATE / 'tail_sources.json')[name]
        return {**config, 'name': name, 'seed': seed, 'tail': True, 'transfer': False}
    return {'name': name, 'seed': seed, 'recipe': recipe, 'tail': False, 'transfer': transfer,
            'fit_role': 'fit5946' if transfer else 'fit6800'}


def configuration(name):
    spec = specification(name)
    return {**spec, 'updates': 1750 if spec['tail'] else 7000, 'batch_size': 32, 'microbatch': 8,
            'learning_rate': 3e-4, 'weight_decay': 1e-4, 'Adam_betas': [.9, .999],
            'warmup_updates': 875, 'cosine_horizon': 26250, 'quarter_LR_step': 5250,
            'gradient_clip': 10, 'AMP': 'BF16', 'evaluation': 'FP32', 'TF32': False,
            'EMA': False, 'threshold': .5, 'label_smoothing': 0., 'pretrained': False,
            'dataset_revision': '815319ff253dce73b08e4e7c19f5e857127bf0df',
            'plan_sha256': digest(PLAN), 'test_training': False, 'test_each_block': False}


def verify():
    for filename, expected in load(STATE / 'contract.json')['source_hashes'].items():
        require(digest(ROOT / filename) == expected, 'Frozen V17 dependency differs: ' + filename)


def rate_for(step):
    return old.rate_for(step)


class Sampler(old.base.old.prior.Sampler):
    def __init__(self, rows, recipe, seed=17):
        super().__init__(rows)
        self.recipe, self.seed = recipe, seed

    def cycle(self, number):
        if number not in self.cycles:
            random = sample_rng(self.seed, number, 0, 101)
            self.cycles[number] = [random.permutation(indices) for indices in self.indices]
        return self.cycles[number]

    def __iter__(self):
        light = self.recipe in ('L0', 'N0')
        geometry = self.recipe in ('R0', 'C0', 'RS0')
        wide = self.recipe in ('S0', 'RS0')
        for offset in range(175):
            cycle, position = divmod(self.epoch * 175 + offset, self.cycle_steps)
            orders, keys = self.cycle(cycle), []
            for label in (0, 1):
                selected = orders[label][position * 16:position * 16 + 16].tolist()
                selected += orders[label][:16 - len(selected)].tolist()
                require(len(set(selected)) == 16, 'Duplicate original within class batch')
                permutation = sample_rng(self.seed, cycle, position, 9200 + label).permutation(16)
                originals = [old.base.bridge.history.QUOTA[int(index)] for index in permutation]
                conditions = [old.base.bridge.effective_condition('J0', value) for value in originals]
                encoded = [index for index, value in enumerate(conditions) if value != 'raw']
                order = sample_rng(self.seed, cycle, position, 15020 + label).permutation(encoded).tolist()
                chains = {index: 'direct' for index in encoded}
                if not light:
                    chains.update({index: 'pre' for index in order[4:7]})
                    chains.update({index: 'mid' for index in order[7:]})
                for within, index in enumerate(selected):
                    chain = chains.get(within, 'raw')
                    random = sample_rng(self.seed, cycle, index, 15030)
                    narrow = float(random.uniform(.70, .95)) if chain in ('pre', 'mid') else .70
                    fraction = (narrow - .70) / .25
                    kernel = 'bicubic' if random.random() < .5 else 'bilinear'
                    meta = {'m': 512, 'orientation': 'square', 'rectangle': [0, 0, 512, 512],
                            'effective_box': [0, 0, 512, 512]}
                    if geometry and chain in ('pre', 'mid'):
                        geometric = sample_rng(self.seed, cycle, index, 17040)
                        short = int(geometric.integers(352, 513))
                        horizontal = bool(geometric.integers(0, 2))
                        start = int(geometric.integers(0, 513 - short))
                        inset = (512 - short) // 2
                        rectangle = [0, start, 512, start + short] if horizontal else [start, 0, start + short, 512]
                        box = [inset, start, inset + short, start + short] if horizontal else [start, inset, start + short, inset + short]
                        meta = {'m': short, 'orientation': 'horizontal' if horizontal else 'vertical',
                                'rectangle': rectangle, 'effective_box': box}
                    short = meta['m']
                    factor = max(.45, 240 / short) + (.98 - max(.45, 240 / short)) * fraction if wide else narrow
                    edge = round(short * factor) if chain in ('pre', 'mid') else 512
                    keys.append((index, cycle, position, originals[within], conditions[within], chain, edge, kernel,
                                 {**meta, 'factor': factor, 'fraction': fraction}))
            yield keys


def transform(image, recipe, chain, quality, edge, kernel, meta, encoded=True):
    interpolation = Image.Resampling.BICUBIC if kernel == 'bicubic' else Image.Resampling.BILINEAR
    geometric = recipe in ('R0', 'RS0', 'C0') and chain in ('pre', 'mid')
    work = image.crop(tuple(meta['effective_box'] if recipe == 'C0' else meta['rectangle'])) if geometric else image
    if encoded and chain in ('direct', 'pre'):
        work = old.jpeg(work, quality, 2)
    canvas = list(work.size)
    crop_offset = [0, 0]
    if chain in ('pre', 'mid'):
        short = meta['m'] if geometric else 512
        long_edge = round(512 * edge / short)
        size = ((long_edge, edge) if meta['orientation'] == 'horizontal' else (edge, long_edge)) if geometric and recipe != 'C0' else (edge, edge)
        work = work.resize(size, interpolation)
        if encoded and chain == 'mid':
            canvas = list(work.size)
            work = old.jpeg(work, quality, 2)
        if work.size != (edge, edge):
            crop_offset = [(work.width - edge) // 2, (work.height - edge) // 2]
            work = work.crop((crop_offset[0], crop_offset[1], crop_offset[0] + edge, crop_offset[1] + edge))
        work = work.resize((512, 512), interpolation)
    return work, {'jpeg_canvas': canvas if encoded and quality else [], 'crop_offset': crop_offset,
                  'JPEG_grid_offset_mod8': [value % 8 for value in crop_offset],
                  'JPEG_grid_offset_mod16': [value % 16 for value in crop_offset]}


class TrainingImages(old.TrainingImages):
    def __init__(self, rows, recipe, seed=17):
        super().__init__(rows, 'B1')
        self.recipe, self.seed = recipe, seed

    def __getitem__(self, key):
        index, cycle, position, original, condition, chain, edge, kernel, meta = key
        image = self._image(index)
        require(image.size == (512, 512) and image.mode == 'RGB', 'Expected native512 RGB training')
        quality = int(condition[4:]) if condition != 'raw' else None
        image, geometry = transform(image, self.recipe, chain, quality, edge, kernel, meta)
        flipped = bool(sample_rng(self.seed, cycle, index, 11).random() < .5)
        if flipped:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        row = self.rows[index]
        return {'images': to_tensor(image), 'label': int(row['label']), 'image_id': row['image_id'],
                'original': original, 'condition': condition, 'chain': chain, 'scale': edge, 'kernel': kernel,
                'jpeg_count': int(quality is not None), 'subsampling': 2 if quality else None,
                'resize_count': 2 if chain in ('pre', 'mid') else 0, 'flipped': flipped,
                'data_cycle': cycle + 1, 'data_position': position + 1,
                'historical_group': old.base.old.historical_group(row),
                'geometry_json': json.dumps({**meta, **geometry}, sort_keys=True)}


def process(image, condition, identity):
    if condition not in NEW:
        return old.process(image, condition)
    kind, chain = condition.split('_')
    quality = None if chain == 'raw' else 80
    if kind.startswith('W'):
        edge = int(kind[1:])
        if quality:
            image = image.resize((edge, edge), Image.Resampling.BILINEAR)
            image = old.jpeg(image, quality, 2)
            return image.resize((512, 512), Image.Resampling.BILINEAR)
        return image.resize((edge, edge), Image.Resampling.BILINEAR).resize((512, 512), Image.Resampling.BILINEAR)
    horizontal = int(hashlib.sha256(('V17-panel|' + identity).encode()).hexdigest(), 16) % 2 == 0
    meta = {'m': 400, 'orientation': 'horizontal' if horizontal else 'vertical',
            'rectangle': [0, 56, 512, 456] if horizontal else [56, 0, 456, 512],
            'effective_box': [56, 56, 456, 456]}
    return transform(image, 'C0' if kind == 'C' else 'R0', 'mid' if chain == 'raw' else chain,
                     quality, 300, 'bilinear', meta, encoded=quality is not None)[0]


class EvaluationImages(old.EvaluationImages):
    def __getitem__(self, index):
        if self.array is None:
            self.array = np.load(old.base.bridge.current.CACHE, mmap_mode='r')
        row = self.rows[index]
        image = Image.fromarray(np.array(self.array[self.indices[row['image_id']]], copy=True))
        return {'images': to_tensor(process(image, self.condition, row['image_id'])), 'label': int(row['label']),
                'image_id': row['image_id'], 'condition': self.condition}


class NearestReconstruction(torch.nn.Module):
    def forward(self, images):
        return functional.interpolate(functional.interpolate(images, scale_factor=.5, mode='nearest',
                                      recompute_scale_factor=True), scale_factor=2., mode='nearest', recompute_scale_factor=True)


def model_for(recipe):
    model = Ferret(dim=32)
    if recipe in ('N0', 'N1'):
        model.lpd = NearestReconstruction()
    return model


def forward(model, images):
    return model(old.base.normalized(images)).flatten()


predict = v16.bind(v16.predict, {**v16.__dict__, 'forward': forward, 'status': status})
TestImages = old.TestImages


class PanelImages(EvaluationImages):
    def __init__(self, rows, conditions):
        super().__init__(rows, conditions[0])
        self.conditions = conditions

    def __len__(self):
        return len(self.rows) * len(self.conditions)

    def __getitem__(self, index):
        condition, position = divmod(index, len(self.rows))
        self.condition = self.conditions[condition]
        return super().__getitem__(position)


def panel_predict(model, members, conditions, context):
    from history_v17.transport import panel_predict as cached_predict
    return cached_predict(model, members, conditions, context)


def groups(values):
    metadata = {row['image_id']: row for row in role('fit6800') + role('dev1200')}
    output = []
    for label in (0, 1):
        names = sorted({old.base.old.historical_group(metadata[row['image_id']]) for row in values if row['label'] == label})
        for name in names:
            selected = [row for row in values if row['label'] == label and old.base.old.historical_group(metadata[row['image_id']]) == name]
            output.append({'label': label, 'historical_group': name, **metrics(selected)})
    return output

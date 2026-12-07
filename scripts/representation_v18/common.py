from collections import OrderedDict
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.special import expit
import torch
from torch.utils.data import DataLoader

from history_v17 import common as previous
from representation_v18.models import StatisticalFerret
from src.data import sample_rng, to_tensor


ROOT = previous.ROOT
STATE = ROOT / 'research/representation_v18_20261204'
PLAN = ROOT / '实验规划/PJ3_v18_算子匹配稳定训练与二阶统计_完整实验方案_20261204.md'
require, digest, load, save, freeze, read_rows, table, numeric, metrics = (
    previous.require, previous.digest, previous.load, previous.save, previous.freeze,
    previous.read_rows, previous.table, previous.numeric, previous.metrics)
timestamp, collate, save_checkpoint = previous.timestamp, previous.collate, previous.save_checkpoint
PRESSURE, DAILY, NEW = previous.PRESSURE, previous.DAILY, previous.NEW
BASES = ('A_NL', 'A_NM', 'A_TS', 'B_LR', 'B_BN32', 'B_MED8', 'C_GAP32', 'C_COV32')
DEFINITIONS = {
    'A_NL': {'operator': 'nearest', 'recipe': 'N0', 'parent': 'REF_L0'},
    'A_NM': {'operator': 'nearest', 'parent': 'REF_M'},
    'A_TS': {'recipe': 'S0', 'transfer': True, 'parent': 'REF_T_M'},
    'B_LR': {'schedule': 'complete', 'parent': 'REF_M'},
    'B_BN32': {'microbatch': 32, 'parent': 'REF_M'},
    'B_MED8': {'operator': 'median8', 'parent': 'REF_M'},
    'C_GAP32': {'pooling': 'gap32', 'parent': 'REF_M'},
    'C_COV32': {'pooling': 'cov32', 'parent': 'C_GAP32_s17'},
    'D_256': {'recipe': 'D_256', 'parent': 'REF_M'},
    'D_NEAR': {'recipe': 'D_NEAR', 'parent': 'REF_M'},
    'D_FIXED': {'operator': 'fixed_predictor', 'parent': 'REF_M'},
    'D_BAYAR': {'operator': 'learned_predictor', 'parent': 'D_FIXED_s17'},
}
PANELS = OrderedDict()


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


def specification(name):
    variant, seed = name.rsplit('_s', 1)
    definitions = dict(DEFINITIONS)
    if (STATE / 'additional_definitions.json').exists():
        definitions.update(load(STATE / 'additional_definitions.json'))
    definition = definitions[variant]
    return {'operator': 'median', 'recipe': 'M', 'pooling': 'original', 'microbatch': 8,
            'schedule': 'old', 'transfer': False, **definition, 'variant': variant, 'seed': int(seed), 'name': name}


def configuration(name):
    spec = specification(name)
    return {**spec, 'fit_role': 'fit5946' if spec['transfer'] else 'fit6800', 'updates': 7000,
            'batch_size': 32, 'blocks': 40, 'EMA': False, 'threshold': .5,
            'AMP': 'BF16', 'evaluation': 'FP32', 'TF32': False, 'pretrained': False,
            'test_training': False, 'learning_rate': 3e-4, 'weight_decay': 1e-4,
            'plan_sha256': digest(PLAN), 'BN_momentum': .1}


def run_path(name):
    return ROOT / 'runs' / ('V18_' + name)


def setup(seed=17):
    previous.setup(seed)


def model_for(config):
    return StatisticalFerret(config['operator'], config['pooling'], config['seed'])


def verify():
    for relative, expected in load(STATE / 'training_contract.json')['source_hashes'].items():
        require(digest(ROOT / relative) == expected, 'Frozen V18 source changed: ' + relative)


def rate(step, config):
    if config['schedule'] == 'old' or step < 875:
        return previous.rate_for(step)
    progress = (step - 875) / (6999 - 875)
    return 1e-5 + .5 * (3e-4 - 1e-5) * (1 + math.cos(math.pi * progress))


class Sampler(previous.Sampler):
    def __iter__(self):
        for keys in super().__iter__():
            if self.recipe not in ('D_256', 'D_NEAR'):
                yield keys
                continue
            changed = list(keys)
            for label in (0, 1):
                for chain in ('pre', 'mid'):
                    positions = [position for position, key in enumerate(keys)
                                 if int(self.rows[key[0]]['label']) == label and key[5] == chain]
                    position = positions[0]
                    key = list(changed[position])
                    edge = 256 if self.recipe == 'D_256' else (255 if sample_rng(self.seed, key[1], key[0], 18090).random() < .5 else 257)
                    key[6], key[8] = edge, {**key[8], 'factor': edge / 512}
                    changed[position] = tuple(key)
            yield changed


TrainingImages = previous.TrainingImages


class EvaluationImages(previous.EvaluationImages):
    def __init__(self, members, conditions=('A_raw',), flipped=False):
        super().__init__(members, conditions[0])
        self.conditions, self.flipped = tuple(conditions), flipped

    def __len__(self):
        return len(self.rows) * len(self.conditions)

    def __getitem__(self, index):
        condition, position = divmod(index, len(self.rows))
        self.condition = self.conditions[condition]
        if self.condition.startswith('Dscale_'):
            if self.array is None:
                self.array = np.load(previous.old.base.bridge.current.CACHE, mmap_mode='r')
            row = self.rows[position]
            image = Image.fromarray(np.array(self.array[self.indices[row['image_id']]], copy=True))
            unused, edge, chain = self.condition.split('_')
            image = image.resize((int(edge), int(edge)), Image.Resampling.BILINEAR)
            if chain == 'mid':
                image = previous.old.jpeg(image, 80, 2)
            image = image.resize((512, 512), Image.Resampling.BILINEAR)
            item = {'images': to_tensor(image), 'label': int(row['label']), 'image_id': row['image_id'], 'condition': self.condition}
        else:
            item = super().__getitem__(position)
        if self.flipped:
            item['images'] = item['images'].flip(-1)
        return item


def loader(dataset, sampling=None, batch_size=8):
    options = {'num_workers': 2, 'persistent_workers': True, 'prefetch_factor': 2,
               'pin_memory': True, 'generator': torch.Generator().manual_seed(10017), 'collate_fn': collate}
    return DataLoader(dataset, batch_sampler=sampling, **options) if sampling is not None else DataLoader(dataset, batch_size=batch_size, shuffle=False, **options)


def forward(model, images):
    return model(previous.old.base.normalized(images)).flatten()


def predict(model, batches, context=None):
    model.eval()
    output = []
    with previous.old.base.bridge.inference_settings(), torch.inference_mode():
        for batch_index, batch in enumerate(batches):
            images = torch.stack(batch['images']).cuda(non_blocking=True)
            logits = forward(model, images).float().cpu().tolist()
            require(np.isfinite(logits).all(), 'Nonfinite FP32 scores')
            output.extend({'image_id': identity, 'label': int(label), 'condition': condition, 'logit': logit,
                           'probability': float(expit(logit)), 'prediction': int(logit >= 0)}
                          for identity, label, condition, logit in zip(batch['image_ids'], batch['labels'], batch['condition'], logits))
            if context and batch_index % 20 == 0:
                status('evaluation', **context, inference_batch=batch_index + 1)
    return output


def panel_predict(model, members, conditions, context=None, flipped=False):
    identity_hash = hashlib.sha256('|'.join(row['image_id'] for row in members).encode()).hexdigest()
    key = (identity_hash, tuple(conditions), flipped)
    if key not in PANELS:
        while len(PANELS) >= 2:
            PANELS.popitem(last=False)
        PANELS[key] = loader(EvaluationImages(members, conditions, flipped))
    PANELS.move_to_end(key)
    return predict(model, PANELS[key], context)


def clear():
    PANELS.clear()


def condition_metrics(rows):
    return {condition: metrics([row for row in rows if row['condition'] == condition])
            for condition in sorted({row['condition'] for row in rows})}


def groups(rows):
    return previous.groups(rows)

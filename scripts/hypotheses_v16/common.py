from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import threading

import numpy as np
from scipy.special import expit
import torch

from domain_v15 import common as previous


ROOT = previous.ROOT
STATE = ROOT / 'research/hypotheses_v16_20261202'
PLAN = ROOT / '实验规划/PJ3_v15收尾与v16_容量采样位置及学习几何_完整实验方案_20261202.md'
base = previous.base
PANEL_BLOCKS, DAILY, PRESSURE, BOUNDARIES = previous.PANEL_BLOCKS, previous.DAILY, previous.PRESSURE, previous.BOUNDARIES
require, digest, load, save, freeze, read_rows, table, numeric, metrics = (
    previous.require, previous.digest, previous.load, previous.save, previous.freeze,
    previous.read_rows, previous.table, previous.numeric, previous.metrics)
setup, timestamp, rate_for, role, fit_role = previous.setup, previous.timestamp, previous.rate_for, previous.role, previous.fit_role
recipe = previous.recipe
loader, collate, EvaluationImages, TestImages, save_checkpoint, group_metrics = (
    previous.loader, previous.collate, previous.EvaluationImages, previous.TestImages, previous.save_checkpoint, previous.group_metrics)
write_text = previous.write_text
LOCK = threading.RLock()


def event(name, **values):
    record = {'event': name, 'at': timestamp(), 'pid': os.getpid(), **values}
    STATE.mkdir(parents=True, exist_ok=True)
    with LOCK, (STATE / 'events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)


def status(phase, **values):
    save(STATE / 'status.json', {'phase': phase, 'at': timestamp(), 'pid': os.getpid(), **values})


def run_path(variant):
    return ROOT / 'runs' / ('V16_' + variant + '_s17')


class Sampler(previous.Sampler):
    def __init__(self, rows, variant):
        super().__init__(rows, 'B1')


class TrainingImages(previous.TrainingImages):
    def __init__(self, rows, variant):
        super().__init__(rows, 'B1')


def configuration(variant):
    microbatch = load(STATE / 'checks/training_preflight.json')['ferret_microbatch'] if recipe(variant).startswith('F_') else 8
    return {'variant': variant, 'seed': 17, 'fit_role': fit_role(variant), 'select_role': 'select600',
            'processing': 'B1', 'updates': 7000, 'blocks': 40, 'updates_per_block': 175,
            'batch_size': 32, 'microbatch': microbatch, 'learning_rate': 3e-4, 'weight_decay': 1e-4,
            'BN_microbatch_class_balance': recipe(variant).startswith('F_'),
            'Ferret_forward_order': 'Interleave classes within each unchanged batch; restore original order in logits',
            'warmup_updates': 875, 'cosine_horizon': 26250, 'quarter_LR_step': 5250, 'gradient_clip': 10,
            'label_smoothing': 0., 'EMA': False, 'threshold': .5, 'AMP': 'BF16', 'evaluation': 'FP32', 'TF32': False,
            'alpha': 8 if recipe(variant).startswith('G') else None, 'm_real': .5, 'm_AI': .1, 'center_boundary': .3,
            'objective': 'real_center_margin' if recipe(variant) == 'G2' else 'hard_BCE',
            'plan_sha256': digest(PLAN), 'dataset_revision': '815319ff253dce73b08e4e7c19f5e857127bf0df',
            'pretrained': False, 'test_training': False, 'test_each_block': False}


def forward(model, images):
    return model(base.normalized(images)).flatten()


def predict(model, batches, context=None):
    model.eval()
    rows = []
    with base.bridge.inference_settings(), torch.inference_mode():
        for batch_index, batch in enumerate(batches):
            values = forward(model, torch.stack(batch['images']).cuda(non_blocking=True)).float().cpu().tolist()
            require(np.isfinite(values).all(), 'Nonfinite FP32 V16 inference')
            rows.extend({'image_id': identity, 'label': int(label), 'condition': condition, 'logit': value,
                         'probability': float(expit(value)), 'prediction': int(value >= 0)}
                        for identity, label, condition, value in zip(batch['image_ids'], batch['labels'], batch['condition'], values))
            if context and batch_index % 20 == 0:
                status('evaluation', **context, inference_batch=batch_index + 1)
    return rows


def verify_stage(unused='training'):
    previous.verify_stage('training')
    contract = load(STATE / 'contract.json')
    for path, expected in contract['source_hashes'].items():
        require(digest(ROOT / path) == expected, 'Frozen V16 dependency changed: ' + path)


def monitor(stop):
    while not stop.wait(1200):
        save(STATE / 'monitor_latest.json', {'at': timestamp(), 'status': load(STATE / 'status.json'), 'assistant_check_required': True})


def bind(function, namespace):
    import types
    bound = types.FunctionType(function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__)
    bound.__kwdefaults__ = function.__kwdefaults__
    return bound

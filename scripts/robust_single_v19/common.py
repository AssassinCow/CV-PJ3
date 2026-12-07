from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import threading
from zoneinfo import ZoneInfo

import numpy as np
from sklearn.metrics import roc_curve
import torch

from representation_v18 import common as previous


ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / 'research/robust_single_v19_20261204'
PLAN = ROOT / '实验规划/PJ3_v19_单模型稳健表征与验证重构_完整实验方案_20261204.md'
QUEUE = ROOT / '实验规划/PJ3_v19_实验队列_20261204.json'
require, digest, load, save, freeze, read_rows, table, numeric = (
    previous.require, previous.digest, previous.load, previous.save, previous.freeze,
    previous.read_rows, previous.table, previous.numeric)
save_checkpoint = previous.save_checkpoint
PRESSURE = ('A_scale', 'A_pre420', 'A_mid420')
UNSEEN = ('U1', 'U2', 'U3', 'U4', 'U5', 'U6')
GEOMETRY = ('G1', 'G2', 'R_raw', 'R_pre', 'R_mid')
SCALE = ('Dscale_255_raw', 'Dscale_256_raw', 'Dscale_257_raw',
         'Dscale_255_mid', 'Dscale_256_mid', 'Dscale_257_mid')
CONDITIONS = ('A_raw',) + PRESSURE + UNSEEN + GEOMETRY + SCALE
LOCK = threading.RLock()
PARENTS = {
    'F1024_A_NM': 'REF_F1024_FS', 'F1024_C_GAP32': 'REF_F1024_FS',
    'F1024_C_COV32': 'F1024_C_GAP32_s17', 'H_MS': 'REF_FS', 'H_MIX': 'H_MS_s17',
    'F1024_H_MS': 'REF_F1024_FS', 'F1024_H_MIX': 'F1024_H_MS_s17',
    'P00': 'REF_FS', 'P10': 'P00_s17', 'P01': 'P00_s17', 'P11': 'P01_s17',
    'P_SYM': 'P10_s17', 'F1024_P00': 'REF_F1024_FS',
    'F1024_P10': 'F1024_P00_s17', 'F1024_P01': 'F1024_P00_s17',
    'F1024_P11': 'F1024_P01_s17',
}


def timestamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def event(kind, **values):
    STATE.mkdir(parents=True, exist_ok=True)
    record = {'event': kind, 'at': timestamp(), 'pid': os.getpid(), **values}
    with LOCK, (STATE / 'events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)


def status(phase, **values):
    save(STATE / 'status.json', {'phase': phase, 'at': timestamp(), 'pid': os.getpid(), **values})


def setup(seed=17):
    previous.setup(seed)


def role(name):
    return read_rows(STATE / 'roles' / (name + '.csv'))


def runtime_plan():
    path = STATE / 'execution_plan.json'
    return load(path if path.exists() else QUEUE)


def specification(name):
    variant, seed = name.rsplit('_s', 1)
    definitions = {item['name']: item for item in runtime_plan()['core_queue']}
    path = STATE / 'additional_definitions.json'
    if path.exists():
        definitions.update(load(path))
    require(variant in definitions, 'Unknown V19 variant: ' + variant)
    return {**definitions[variant], 'name': name, 'variant': variant, 'seed': int(seed)}


def configuration(name):
    spec = specification(name)
    folded = {'F0': 'fit6800', 'F1024': 'fit_F1024', 'F128': 'fit_F128'}
    scale = STATE / 'checks/preflight_scale.json'
    weight = load(scale)['selected_lambda'] if scale.exists() else .2
    paired = spec['views'] != 'single'
    momentum = 1 - math.sqrt(.9) if paired and spec['normalization'] == 'shared' else .1
    config = {
        **spec, 'fit_role': folded[spec['fold']], 'updates': 7000, 'blocks': 40,
        'updates_per_block': 175, 'batch_size': 32, 'microbatch': 8,
        'learning_rate': 3e-4, 'weight_decay': 1e-4, 'betas': [.9, .999],
        'gradient_clip': 10, 'AMP': 'BF16', 'evaluation': 'FP32', 'TF32': False,
        'threshold': .5, 'EMA': False, 'SWA': False, 'pretrained': False,
        'test_training': False, 'BN_momentum': momentum, 'lambda_max': weight,
        'classification_weights': [.375, .625], 'alignment': spec.get('alignment', 'gap128'),
        'parent': spec.get('parent', PARENTS.get(spec['variant'], 'REF_FS')),
        'plan_sha256': digest(PLAN), 'dataset_revision': '815319ff253dce73b08e4e7c19f5e857127bf0df',
        'num_workers': 2, 'prefetch_factor': 2, 'native_BN_protocol_primary': True,
    }
    if config['seed'] != 17 and config['parent'].endswith('_s17'):
        config['parent'] = config['parent'].rsplit('_s', 1)[0] + '_s' + str(config['seed'])
    return config


def run_path(name):
    return ROOT / 'runs' / ('V19_' + name)


def rate(step):
    return previous.previous.rate_for(step)


def consistency_weight(step, config):
    return config['lambda_max'] * min(max((step - 875) / 875, 0.), 1.)


def metrics(rows):
    result = previous.metrics(rows)
    if result['real_images'] and result['AI_images']:
        labels = np.array([int(row['label']) for row in rows])
        scores = np.array([float(row['logit']) for row in rows])
        false_positive, true_positive, unused = roc_curve(labels, scores, drop_intermediate=False)
        result['AI_recall_at_FPR5'] = float(true_positive[false_positive <= .05 + 1e-12].max())
    else:
        result['AI_recall_at_FPR5'] = None
    return result


def condition_metrics(rows):
    return {condition: metrics([row for row in rows if row['condition'] == condition])
            for condition in sorted({row['condition'] for row in rows})}


def verify():
    path = STATE / 'training_contract.json'
    require(path.exists(), 'V19 training contract is not frozen')
    for relative, expected in load(path)['source_hashes'].items():
        require(digest(ROOT / relative) == expected, 'Frozen V19 dependency changed: ' + relative)


def identity_hash(rows):
    return hashlib.sha256('|'.join(row['image_id'] for row in rows).encode()).hexdigest()


def snapshot_rng():
    return previous.previous.old.base.bridge.legacy.rng_state()


def restore_rng(value):
    previous.previous.old.base.bridge.legacy.restore_rng(value)


def state_cpu(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def state_hash(model):
    return previous.previous.old.base.bridge.legacy.state_hash(model)

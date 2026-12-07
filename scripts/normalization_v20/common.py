from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import threading
from zoneinfo import ZoneInfo

import torch
from robust_single_v19 import common as old

ROOT = old.ROOT
STATE = ROOT / 'research/normalization_v20_20261205'
PLAN = ROOT / '实验规划/PJ3_v20_归一化漂移因果诊断与单模型验证_具体实验方案_20261205.md'
QUEUE = ROOT / '实验规划/PJ3_v20_实验队列_20261205.json'
require, digest, load, save, freeze, read_rows, table, numeric = old.require, old.digest, old.load, old.save, old.freeze, old.read_rows, old.table, old.numeric
setup, state_cpu, state_hash = old.setup, old.state_cpu, old.state_hash
snapshot_rng, restore_rng, save_checkpoint = old.snapshot_rng, old.restore_rng, old.save_checkpoint
metrics, condition_metrics, identity_hash, rate = old.metrics, old.condition_metrics, old.identity_hash, old.rate
PRESSURE, UNSEEN, GEOMETRY = old.PRESSURE, old.UNSEEN, old.GEOMETRY
CONDITIONS = ('A_raw',) + UNSEEN
LOCK = threading.RLock()
SOURCES = {
    'FS_F0': 'V16_F_S_s17', 'FS_F1024': 'V16_T_F_S_s17', 'FS_F128': 'V19_F128_FS_s17',
    'P00_F0': 'V19_P00_s17', 'P00_F1024': 'V19_F1024_P00_s17', 'P00_F128': 'V19_F128_PARENT_s17',
    'AE_F0': 'V19_P01_s17', 'AE_F1024': 'V19_F1024_P01_s17',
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

def role(name):
    return read_rows(STATE / 'roles' / (name + '.csv'))

def runtime_plan():
    path = STATE / 'execution_plan.json'
    return load(path if path.exists() else QUEUE)

def configuration(name):
    route, fold, seed_text = name.split('_')
    seed = int(seed_text[1:])
    require(route in ('AE', 'GN', 'FS', 'P00') and fold in ('F0', 'F1024', 'F128'), 'Unknown V20 configuration')
    config = old.configuration('P01_s17' if route == 'AE' else 'P00_s17')
    config.update(name=name, variant=route + '_' + fold, seed=seed, fold=fold,
                  fit_role={'F0': 'fit6800', 'F1024': 'fit_F1024', 'F128': 'fit_F128'}[fold],
                  views='paired' if route in ('AE', 'P00') else 'single',
                  normalization='auxiliary' if route == 'AE' else 'group' if route == 'GN' else 'shared',
                  BN_momentum=(1 - .9 ** .5) if route == 'P00' else .1,
                  consistency='none', lambda_max=0., operator='median', pooling='original',
                  plan_sha256=digest(PLAN), parent='FS_' + fold, deployment_branch='encoded' if route == 'AE' else 'native',
                  channels_per_group=8, epsilon=1e-5, route=route, native_BN_protocol_primary=False)
    return config

def run_path(name):
    return ROOT / 'runs' / ('V20_' + name)

def consistency_weight(step, config):
    return 0.

def verify():
    contract = load(STATE / 'training_contract.json')
    for relative, expected in contract['source_hashes'].items():
        require(digest(ROOT / relative) == expected, 'Frozen V20 source changed: ' + relative)
    for relative, expected in contract['role_hashes'].items():
        require(digest(ROOT / relative) == expected, 'Frozen V20 role changed: ' + relative)

def parameters_hash(model):
    value = hashlib.sha256()
    for name, tensor in model.named_parameters():
        value.update(name.encode())
        value.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()

def buffers_hash(model):
    value = hashlib.sha256()
    for name, tensor in model.named_buffers():
        value.update(name.encode())
        value.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()

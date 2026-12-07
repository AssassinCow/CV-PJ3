import hashlib
import json
import os
import threading
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_curve
import torch

from normalization_v20 import common as base

old = base.old
ROOT = base.ROOT
STATE = ROOT / 'research/normalization_v21_20261206'
PLAN = ROOT / '实验规划/PJ3_v21_残差能量与对比度双保留及尾段稳定化_具体实验方案_20261206.md'
QUEUE = ROOT / '实验规划/PJ3_v21_实验队列_20261206.json'
require, digest, load, save, freeze, read_rows, table, numeric = base.require, base.digest, base.load, base.save, base.freeze, base.read_rows, base.table, base.numeric
setup, state_cpu, state_hash = base.setup, base.state_cpu, base.state_hash
snapshot_rng, restore_rng, save_checkpoint = base.snapshot_rng, base.restore_rng, base.save_checkpoint
identity_hash, timestamp = base.identity_hash, base.timestamp
parameters_hash, buffers_hash = base.parameters_hash, base.buffers_hash
PRESSURE, UNSEEN, GEOMETRY = base.PRESSURE, base.UNSEEN, base.GEOMETRY
CONDITIONS = ('A_raw',) + UNSEEN
SOURCES = {**{key: value for key, value in base.SOURCES.items() if key.startswith('FS_')},
           **{'GN_' + fold: 'V20_GN_' + fold + '_s17' for fold in ('F0', 'F1024', 'F128')}}
LOCK = threading.RLock()

class PauseRequested(Exception):
    pass

def check_pause():
    if (STATE / 'pause.request').exists():
        raise PauseRequested('User requested pause; resume from the latest complete block')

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
    tail = name.startswith('TC_')
    route, fold, seed_text = name.removeprefix('TC_').split('_')
    require(route in ('SN', 'GNE', 'GNR', 'FS', 'GN') and fold in ('F0', 'F1024', 'F128'), 'Unknown V21 name')
    config = base.configuration('GN_' + fold + '_s17')
    config.update(name=name, variant=route + '_' + fold, route=route, seed=int(seed_text[1:]),
                  normalization={'SN': 'split', 'GNE': 'group', 'GNR': 'group', 'GN': 'group', 'FS': 'shared'}[route],
                  tail=tail, start_block=35 if tail else 0, parent=name.removeprefix('TC_') if tail else 'FS_' + fold,
                  plan_sha256=digest(PLAN), energy=route in ('GNE', 'GNR'), energy_relative=route == 'GNR',
                  energy_activation='SiLU', energy_extra_parameters=41 if route in ('GNE', 'GNR') else 0,
                  purposes='single-model amplitude/normalization intervention', views='single', consistency='none', lambda_max=0.)
    return config

def run_path(name):
    return ROOT / 'runs' / ('V21_' + name)

def rate(step, config=None):
    if config is None or not config.get('tail'):
        return base.rate(step)
    position = step - 6125
    require(0 <= position <= 874, 'Tail position outside registered875 updates')
    return 1e-6 + .5 * (base.rate(6125) - 1e-6) * (1 + np.cos(np.pi * position / 874))

def metrics(rows):
    result = base.metrics(rows)
    labels = np.array([int(row['label']) for row in rows])
    if set(labels) == {0, 1}:
        fpr, tpr, unused = roc_curve(labels, [float(row['logit']) for row in rows], drop_intermediate=False)
        result['AI_recall_at_FPR10'] = float(tpr[fpr <= .1 + 1e-12].max())
    else:
        result['AI_recall_at_FPR10'] = None
    return result

def condition_metrics(rows):
    return {condition: metrics([row for row in rows if row['condition'] == condition]) for condition in sorted({row['condition'] for row in rows})}

def verify():
    value = load(STATE / 'training_contract.json')
    for relative, expected in {**value['source_hashes'], **value['role_hashes']}.items():
        require(digest(ROOT / relative) == expected, 'Frozen V21 dependency changed: ' + relative)

def freeze_contract():
    sources = dict(load(base.STATE / 'training_contract.json')['source_hashes'])
    paths = [PLAN, QUEUE] + [ROOT / 'scripts/normalization_v21' / (name + '.py') for name in ('common', 'models', 'data', 'training')]
    for path in paths:
        sources[str(path.relative_to(ROOT))] = digest(path)
    value = {'source_hashes': sources, 'role_hashes': {str(path.relative_to(ROOT)): digest(path) for path in (STATE / 'roles').glob('*.csv')},
             'version': 'V21-plan-2', 'ordinary_only': True, 'max_updates': 72625}
    path = STATE / 'training_contract.json'
    if path.exists() and load(path) != value:
        budget = STATE / 'budget.json'
        require(not budget.exists() or not load(budget)['attempts'], 'Cannot amend trained V21 core sources')
        freeze(STATE / 'checks/contract_history' / (digest(path) + '.json'), load(path))
        save(path, value)
        event('pretraining_contract_amended', reason='graceful pause handling; no formal updates')
    else:
        freeze(path, value)

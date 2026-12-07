from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import time
import subprocess
import threading

import numpy as np
import psutil
import torch

from history_control_v22 import common as previous


ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / 'research/complementary_residual_v23_20261207'
PLAN = ROOT / '实验规划/PJ3_v23_全量交付与单主干双残差_具体实施方案_20261207.md'
QUEUE = ROOT / '实验规划/PJ3_v23_实验队列_20261207.json'
CORE = previous.CORE
UNSEEN = previous.UNSEEN
ALL = ('P0_RAW', 'P1_J75') + CORE + ('V17_R_mid', 'V17_C_mid') + UNSEEN
require = previous.require
load = previous.load
save = previous.save
freeze = previous.freeze
digest = previous.digest
table = previous.table
read_rows = previous.read_rows
numeric = previous.numeric
metrics = previous.metrics
condition_metrics = previous.condition_metrics
normalized = previous.normalized
setup = previous.setup
timestamp = previous.timestamp
checkpoint = previous.checkpoint
state_cpu = previous.state_cpu
snapshot_rng = previous.snapshot_rng
restore_rng = previous.restore_rng
state_hash = previous.state_hash


def role(name):
    return read_rows(STATE / 'roles' / (name + '.csv'))


def run_path(name):
    return ROOT / 'runs' / name


def event(event_type, **values):
    record = {'event': event_type, 'at': timestamp(), 'pid': os.getpid(), **values}
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / 'events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)


def status(phase, **values):
    save(STATE / 'status.json', {'phase': phase, 'at': timestamp(), 'pid': os.getpid(), **values})


def task(identity, state, **values):
    path = STATE / 'progress.json'
    result = load(path) if path.exists() else {'protocol': 'PJ3-V23.2', 'tasks': {}}
    result['tasks'][identity] = {'status': state, 'at': timestamp(), **values}
    save(path, result)


class PauseRequested(Exception):
    pass


def check_pause():
    if (STATE / 'pause.request').exists():
        raise PauseRequested('Pause requested; last complete block remains recoverable')


@contextmanager
def run_lock():
    STATE.mkdir(parents=True, exist_ok=True)
    path = STATE / 'queue.lock'
    if path.exists():
        owner = load(path)
        require(not psutil.pid_exists(owner['pid']), 'V23 process already running: ' + str(owner))
        path.unlink()
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
        json.dump({'pid': os.getpid(), 'at': timestamp()}, stream)
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def configuration(run):
    return {**run, **load(QUEUE)['training'], 'name': run['id'], 'recipe': 'M', 'schedule': 'OLD',
            'plan_sha256': digest(PLAN), 'queue_sha256': digest(QUEUE),
            'dataset_revision': load(QUEUE)['data']['dataset_revision'], 'EMA': False,
            'ordinary_only': True, 'test_training': False, 'workers': load(STATE / 'checks/preflight.json')['workers']}


def verify_contract():
    contract = load(STATE / 'contracts/training.json')
    for relative, expected in contract['source_hashes'].items():
        require(digest(ROOT / relative) == expected, 'Frozen V23 source differs: ' + relative)


def budget():
    path = STATE / 'budget.json'
    return load(path) if path.exists() else {'maximum_formal_updates': 35000, 'maximum_engineering_updates': 64,
                                            'engineering_updates': 0, 'attempts': [], 'engineering_attempts': []}


def engineering(updates, purpose):
    ledger = budget()
    require(ledger['engineering_updates'] + updates <= 64, 'V23 engineering update budget exceeded')
    ledger['engineering_updates'] += updates
    ledger['engineering_attempts'].append({'purpose': purpose, 'updates': updates, 'at': timestamp()})
    save(STATE / 'budget.json', ledger)


def reserve(name):
    ledger = budget()
    if not any(attempt['name'] == name for attempt in ledger['attempts']):
        require(sum(attempt['reserved_updates'] for attempt in ledger['attempts']) + 7000 <= 35000,
                'V23 formal budget exceeded')
        ledger['attempts'].append({'name': name, 'reserved_updates': 7000, 'completed_updates': 0, 'status': 'running'})
        save(STATE / 'budget.json', ledger)


def account(name, updates, complete=False):
    ledger = budget()
    for attempt in ledger['attempts']:
        if attempt['name'] == name:
            attempt.update(completed_updates=updates, status='completed' if complete else 'running')
    save(STATE / 'budget.json', ledger)
    table(STATE / 'attempt_ledger.csv', ledger['attempts'])


def freeze_training():
    if (STATE / 'contracts/training.json').exists():
        verify_contract()
        return
    paths = {PLAN, QUEUE}
    paths.update((STATE / 'roles').glob('*.csv'))
    paths.update((ROOT / 'scripts/complementary_residual_v23').glob('*.py'))
    for module in list(sys.modules.values()):
        filename = getattr(module, '__file__', None)
        if filename:
            path = Path(filename).resolve()
            if path.is_relative_to(ROOT) and path.suffix == '.py' and path.is_file():
                paths.add(path)
    freeze(STATE / 'contracts/training.json', {'protocol': 'PJ3-V23.2', 'frozen_at': timestamp(),
           'ordinary_only': True, 'maximum_formal_updates': 35000,
           'source_hashes': {str(path.relative_to(ROOT)): digest(path) for path in sorted(paths)}})


@contextmanager
def preserve_rng():
    saved = snapshot_rng()
    try:
        yield
    finally:
        restore_rng(saved)


def finite(value):
    return value is not None and bool(np.isfinite(value))


def start_resource_monitor():
    stopped = threading.Event()
    def sample():
        while not stopped.is_set():
            record = {'at': timestamp(), 'pid': os.getpid(), 'CPU_percent': psutil.cpu_percent(),
                      'RAM_available_bytes': psutil.virtual_memory().available}
            try:
                completed = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,power.draw',
                                            '--format=csv,noheader,nounits'], capture_output=True, text=True,
                                           timeout=10, creationflags=subprocess.CREATE_NO_WINDOW)
                record['GPU_samples'] = completed.stdout.strip()
                record['returncode'] = completed.returncode
            except Exception as error:
                record['sampling_error'] = str(error)
            with (STATE / 'resource_samples.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
            stopped.wait(30)
    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    return stopped

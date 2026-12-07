from contextlib import contextmanager
from datetime import datetime
import csv
import hashlib
import json
import os
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import numpy as np
import psutil
from scipy.special import expit
from sklearn.metrics import roc_auc_score, roc_curve
import torch

from history_v17 import common as legacy


ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / 'research/history_control_v22_20261206'
PLAN = ROOT / '实验规划/PJ3_v22_处理历史控制与配对收尾_具体实施方案_20261206.md'
QUEUE = ROOT / '实验规划/PJ3_v22_实验队列_20261206.json'
CORE = ('P2_PRE384', 'P3_MID384', 'P4_MID448', 'P5_MID384_Q85')
TARGETS = {'NR': ('P1_J75',), 'GE': ('V17_R_mid',), 'NR_GE': ('P1_J75', 'V17_R_mid')}
RANK = CORE + ('P1_J75', 'V17_R_mid')
UNSEEN = tuple('U' + str(index) for index in range(1, 7))
ALL = ('P0_RAW',) + RANK + UNSEEN + ('V17_C_mid',)
setup = legacy.setup
normalized = legacy.old.base.normalized
state_cpu = legacy.old.base.bridge.state_cpu
snapshot_rng = legacy.old.base.bridge.legacy.rng_state
restore_rng = legacy.old.base.bridge.legacy.restore_rng
state_hash = legacy.old.base.bridge.legacy.state_hash


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def timestamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def identity_hash(rows):
    return hashlib.sha256(json.dumps([(row['image_id'], int(row['label'])) for row in rows]).encode()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def freeze(path, value):
    path = Path(path)
    if path.exists():
        require(load(path) == value, 'Frozen record differs: ' + str(path))
    else:
        save(path, value)


def read_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def table(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def numeric(rows):
    return [{**row, 'label': int(row['label']), 'logit': float(row['logit']),
             'probability': float(row['probability']), 'prediction': int(row['prediction'])} for row in rows]


def role(name):
    return read_rows(STATE / 'roles' / (name + '.csv'))


def event(event_type, **values):
    record = {'event': event_type, 'at': timestamp(), 'pid': os.getpid(), **values}
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / 'events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)


def status(phase, **values):
    save(STATE / 'status.json', {'phase': phase, 'at': timestamp(), 'pid': os.getpid(), **values})


def metrics(rows):
    labels = np.array([int(row['label']) for row in rows])
    scores = np.array([float(row['logit']) for row in rows])
    require(np.isfinite(scores).all(), 'Nonfinite scores')
    predictions = scores >= 0
    real, generated = labels == 0, labels == 1
    real_recall = float((~predictions[real]).mean()) if real.any() else None
    ai_recall = float(predictions[generated].mean()) if generated.any() else None
    result = {'images': len(rows), 'real_images': int(real.sum()), 'AI_images': int(generated.sum()),
              'accuracy': float((predictions == labels).mean()),
              'balanced_accuracy': (real_recall + ai_recall) / 2 if real.any() and generated.any() else None,
              'bce': float((np.logaddexp(0, scores) - labels * scores).mean()),
              'real_recall': real_recall, 'AI_recall': ai_recall,
              'auc': float(roc_auc_score(labels, scores)) if real.any() and generated.any() else None}
    if real.any() and generated.any():
        fpr, tpr, unused = roc_curve(labels, scores, drop_intermediate=False)
        for rate in (.05, .10):
            result['AI_recall_at_FPR' + str(round(100 * rate))] = float(tpr[fpr <= rate + 1e-12].max())
    return result


def condition_metrics(rows):
    return {condition: metrics([row for row in rows if row['condition'] == condition])
            for condition in dict.fromkeys(row['condition'] for row in rows)}


def macro(values, conditions, field):
    return float(np.mean([values[condition][field] for condition in conditions]))


def checkpoint(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    torch.save(value, temporary)
    os.replace(temporary, path)


def run_path(name):
    return ROOT / 'runs' / name


def configuration(name, recipe='M', schedule='OLD', seed=17, parent=None):
    result = dict(load(QUEUE)['model'])
    result.update(name=name, recipe=recipe, schedule=schedule, seed=seed, parent=parent,
                  plan_sha256=digest(PLAN), queue_sha256=digest(QUEUE), EMA=False,
                  threshold=.5, normalization='original', tail=parent is not None)
    return result


def rate(step, schedule):
    if schedule == 'OLD' or step < 6125:
        return legacy.rate_for(step)
    position = step - 6125
    require(0 <= position <= 874, 'TC step outside registered tail')
    return 1e-6 + .5 * (legacy.rate_for(6125) - 1e-6) * (1 + np.cos(np.pi * position / 874))


def verify_contract():
    value = load(STATE / 'contracts/training.json')
    for relative, expected in value['source_hashes'].items():
        require(digest(ROOT / relative) == expected, 'Frozen dependency changed: ' + relative)


class PauseRequested(Exception):
    pass


def check_pause():
    if (STATE / 'pause.request').exists():
        raise PauseRequested('Pause requested; complete block state preserved')


@contextmanager
def run_lock():
    path = STATE / 'queue.lock'
    STATE.mkdir(parents=True, exist_ok=True)
    if path.exists():
        owner = load(path)
        require(not psutil.pid_exists(owner['pid']), 'V22 queue already active: ' + str(owner))
        path.unlink()
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
        json.dump({'pid': os.getpid(), 'at': timestamp()}, stream)
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def mark_task(identity, state, **values):
    path = STATE / 'progress.json'
    result = load(path) if path.exists() else {'protocol': 'PJ3-V22.2', 'tasks': {}}
    result['tasks'][identity] = {'status': state, 'at': timestamp(), **values}
    save(path, result)


def write_text(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding='utf-8')

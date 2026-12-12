from __future__ import annotations
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import time
from zoneinfo import ZoneInfo

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / 'research/local_bag_v26_20261209'
RUN = ROOT / 'runs/V26_LOCAL_RGB_BAG_s17'
PLAN = ROOT / '实验规划/PJ3_v26_局部RGB图像级聚合_实施方案_20261209.md'
QUEUE = ROOT / '实验规划/PJ3_v26_执行队列_20261209.json'
ROLE_SOURCE = ROOT / 'research/complementary_residual_v23_20261207/roles'
NATIVE = ROOT / 'data/versions/ai_detection_20261125/cache/train_rgb.npy'
METADATA = ROOT / 'research/competition_update_20261125/train_metadata.json'
ARCHIVE = Path('E:/tmp/PJ3_repository_archive_20261207_195329/payload/research/history_control_v22_20261206/cache/b833bcd428fe')
CONDITIONS = ('P0_RAW', 'P1_J75', 'P2_PRE384', 'P3_MID384', 'U1', 'U4', 'U6')
PRESSURE = ('P1_J75', 'P2_PRE384', 'P3_MID384', 'U4', 'U6')
MEAN, STD = (.485, .456, .406), (.229, .224, .225)
UPDATES, BLOCK_STEPS, BLOCKS = 12000, 200, 60


def require(value, message):
    if not value:
        raise RuntimeError(message)


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def replace(tmp, path):
    for attempt in range(30):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 29:
                raise
            time.sleep(.1)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    replace(tmp, path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def freeze(path, value):
    if Path(path).exists():
        require(load(path) == value, 'Frozen value changed: ' + str(path))
    else:
        save(path, value)


def read_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def table(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    require(bool(rows), 'Empty table')
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    replace(tmp, path)


def role(name):
    return read_rows(ROLE_SOURCE / (name + '.csv'))


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def status(stage, **values):
    record = {'time': now(), 'stage': stage, 'pid': os.getpid(), **values}
    save(STATE / 'status.json', record)
    with (STATE / 'events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps(record, ensure_ascii=False), flush=True)


def setup(seed=17):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state_all(state['cuda'])


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def checkpoint(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    torch.save(value, tmp)
    replace(tmp, path)


def verify_contract():
    for path, expected in load(STATE / 'contract.json')['sources_sha256'].items():
        require(sha(ROOT / path) == expected, 'Source changed since freeze: ' + path)


def freeze_contract(config):
    paths = [PLAN, QUEUE, ROOT / 'AGENTS.md', METADATA,
             ROOT / 'research/competition_update_20261125/rgb_cache.json',
             STATE / 'checks/identity.json', STATE / 'checks/runtime.json',
             ROOT / 'scripts/history_control_v22/data.py',
             ROOT / 'data/versions/ai_detection_20261125/train_labels.csv',
             ROOT / 'data/versions/ai_detection_20261125/sample_submission.csv',
             ROOT / 'runs/V22_M_OLD_s17/predictions/test1000/block040.csv',
             ROOT / 'runs/V22_M_OLD_s17/predictions/select600/block040.csv']
    paths += sorted(Path(__file__).parent.glob('*.py'))
    paths += [ROLE_SOURCE / (name + '.csv') for name in ('fit6800', 'select600', 'cal600', 'test1000')]
    freeze(STATE / 'contract.json', {'run': RUN.name, 'configuration': config,
           'ordinary_only': True, 'formal_training_runs': 1, 'updates': UPDATES, 'no_full8000_refit': True,
           'sources_sha256': {str(p.relative_to(ROOT)).replace('\\', '/'): sha(p) for p in paths}})


def rate(step):
    if step < 400:
        return 3e-4 * (step + 1) / 400
    progress = min(1., (step - 400) / (UPDATES - 1 - 400))
    return float(2e-5 + (3e-4 - 2e-5) * (1 + np.cos(np.pi * progress)) * .5)


def pause_requested():
    if (STATE / 'PAUSE').exists():
        status('paused_at_block_boundary')
        raise SystemExit('PAUSE marker requested; complete checkpoint preserved')

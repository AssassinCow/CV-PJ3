from datetime import datetime
import os
from pathlib import Path
import subprocess
import threading
import time
from zoneinfo import ZoneInfo

from evidence_v9_common import append, digest, freeze, load, read_rows, require, save, source_hashes, table
from exploration_v10_common import roles


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/exploration_v11_20261130'
PLAN = ROOT / '实验规划/PJ3_v11_细节证据汇聚与轻量注意力_8至9小时实验方案_20261130.md'
MANIFEST = ROOT / 'splits/ai_detection_pool6800_20261128/manifest.csv'
DATA = ROOT / 'data/versions/ai_detection_20261125'
VARIANTS = ('P0', 'P1', 'P3', 'P2')
RUNS = {variant: ROOT / f'runs/V11_{variant}_s17' for variant in VARIANTS}
PANEL_BLOCKS = (1, 5, 10, 20, 30, 35, 40)
CONDITIONS = ('raw', 'JPEG75', 'JPEG85', 'resize075_restore')
BOUNDARIES = ('JPEG70', 'JPEG80', 'resize0625_JPEG80_restore', 'JPEG80_resize0625_restore')


def timestamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def event(name, **values):
    value = {'event': name, 'at': timestamp(), 'pid': os.getpid(), **values}
    append(STATE / 'events.jsonl', value)
    print(__import__('json').dumps(value, ensure_ascii=False, allow_nan=False), flush=True)


def status(phase, **values):
    save(STATE / 'status.json', {'phase': phase, 'at': timestamp(), 'pid': os.getpid(), **values})


def begin_budget():
    path = STATE / 'budget.json'
    if not path.exists():
        save(path, {'started_at': timestamp(), 'started_unix': time.time(), 'budget_seconds': 9 * 3600,
                    'final_review_reserve_seconds': 2700, 'scope': 'implementation_preflight_training_review'})
    return load(path)


def remaining():
    budget = begin_budget()
    return budget['started_unix'] + budget['budget_seconds'] - time.time()


def monitor(stop):
    while not stop.wait(1200):
        snapshot = load(STATE / 'status.json') if (STATE / 'status.json').exists() else {}
        try:
            result = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total',
                                     '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10,
                                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            snapshot['GPU'] = result.stdout.strip()
        except Exception as error:
            snapshot['GPU_probe_error'] = repr(error)
        snapshot.update(at=timestamp(), monitor_every_seconds=1200, budget_remaining_seconds=remaining())
        save(STATE / 'monitor_latest.json', snapshot)
        append(STATE / 'monitor_20min.jsonl', snapshot)
        event('monitor_20min', snapshot=snapshot)


def start_monitor():
    stop = threading.Event()
    worker = threading.Thread(target=monitor, args=(stop,), daemon=True)
    worker.start()
    return stop, worker

from datetime import datetime
import os
from pathlib import Path
import subprocess
import threading
from zoneinfo import ZoneInfo

from evidence_v9_common import append, digest, freeze, load, read_rows, require, save, source_hashes, table


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/exploration_v10_20261129'
PLAN = ROOT / '实验规划/PJ3_v10_代理组鲁棒监督与跨尺度相关实验方案_20261129.md'
MANIFEST = ROOT / 'splits/ai_detection_pool6800_20261128/manifest.csv'
DATA = ROOT / 'data/versions/ai_detection_20261125'
VARIANTS = ('G0', 'G1', 'G2', 'X0', 'X1', 'X2', 'X3')
RUNS = {variant: ROOT / f'runs/V10_{variant}_s17' for variant in VARIANTS + ('C0', 'D0', 'D1')}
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
        snapshot.update(at=timestamp(), monitor_every_seconds=1200)
        save(STATE / 'monitor_latest.json', snapshot)
        append(STATE / 'monitor_20min.jsonl', snapshot)
        event('monitor_20min', snapshot=snapshot)


def start_monitor():
    stop = threading.Event()
    worker = threading.Thread(target=monitor, args=(stop,), daemon=True)
    worker.start()
    return stop, worker


def roles():
    rows = read_rows(MANIFEST)
    training = [row for row in rows if row['split'] == 'train']
    development = [row for row in rows if row['split'] == 'dev']
    require((len(training), len(development)) == (6800, 1200), 'V10 data membership differs')
    require(sum(int(row['label']) for row in training) == 3400 and sum(int(row['label']) for row in development) == 600, 'V10 role class balance differs')
    require(not ({row['image_id'] for row in training} & {row['image_id'] for row in development}), 'Training/development ID overlap')
    require(not ({row['group_id'] for row in training} & {row['group_id'] for row in development}), 'Training/development group overlap')
    return training, development

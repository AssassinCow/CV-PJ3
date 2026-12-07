import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/evidence_v9_20261129'
PLAN = ROOT / '实验规划/PJ3_v9_固定系统参照与证据可靠性实验方案_20261129.md'
DATA = ROOT / 'data/versions/ai_detection_20261125'
OLD_MANIFEST = ROOT / 'splits/ai_detection_20261125/manifest.csv'
MANIFEST = ROOT / 'splits/ai_detection_pool6800_20261128/manifest.csv'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def timestamp():
    return datetime.now().astimezone().isoformat()


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1048576), b''):
            value.update(block)
    return value.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, suffix='.json.tmp', delete=False) as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        temporary = Path(handle.name)
    for attempt in range(6):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.05 * (attempt + 1))


def read_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def table(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def append(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
    try:
        os.write(descriptor, encoded)
    finally:
        os.close(descriptor)


def event(name, **values):
    value = {'event': name, 'at': timestamp(), 'pid': os.getpid(), **values}
    append(STATE / 'events.jsonl', value)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def status(phase, **values):
    save(STATE / 'status.json', {'phase': phase, 'at': timestamp(), 'pid': os.getpid(), **values})


def source_hashes(paths):
    return {str(Path(path).relative_to(ROOT)): digest(path) for path in paths}


def freeze(path, value):
    path = Path(path)
    if path.exists():
        require(load(path) == value, 'Existing frozen protocol changed: ' + str(path))
    else:
        save(path, value)


def monitor(stop):
    while not stop.wait(1200):
        snapshot = load(STATE / 'status.json') if (STATE / 'status.json').exists() else {}
        try:
            result = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits'],
                                    capture_output=True, text=True, timeout=10, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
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


def role_rows(role):
    return [row for row in read_rows(OLD_MANIFEST) if row['split'] == role]


def audit_roles():
    rows = read_rows(OLD_MANIFEST)
    pools = {role: [row for row in rows if row['split'] == role] for role in ('train', 'audit', 'dev')}
    require([len(pools[role]) for role in ('train', 'audit', 'dev')] == [5600, 1200, 1200], 'Original data roles differ')
    for role, values in pools.items():
        require(sum(int(row['label']) for row in values) == len(values) // 2, 'Unbalanced original role')
    for first, second in (('train', 'audit'), ('train', 'dev'), ('audit', 'dev')):
        require(not ({row['image_id'] for row in pools[first]} & {row['image_id'] for row in pools[second]}), 'ID overlap')
        require(not ({row['group_id'] for row in pools[first]} & {row['group_id'] for row in pools[second]}), 'Group overlap')
    current = read_rows(MANIFEST)
    require({row['image_id'] for row in current if row['split'] == 'train'} == {row['image_id'] for row in pools['train'] + pools['audit']}, '6800 pool membership differs')
    for folder in ('NX3R1_GJ_nprGN32_native512_J0_micro8_s17', 'AM1R1_FR_ferretnet_S_median3_native512_J0_s17'):
        config = load(ROOT / f'runs/{folder}/config.json')
        frozen = config.get('source_and_dataset_hashes', config.get('source_hashes', {}))
        require(any(Path(name).name == 'manifest.csv' and value == digest(OLD_MANIFEST) for name, value in frozen.items()), 'Frozen expert data manifest differs')
    receipt = {'passed': True, 'expert_fit': 5600, 'gate_fit': 1200, 'development': 1200,
               'expert_and_gate_training_ID_overlap': 0, 'expert_and_gate_group_overlap': 0,
               'historical_audit_is_gate_training_not_confirmation': True, 'B0_gate_fit_predictions_prohibited_for_training': True,
               'old_manifest_sha256': digest(OLD_MANIFEST), 'current_manifest_sha256': digest(MANIFEST)}
    save(STATE / 'data_role_verification.json', receipt)
    return receipt

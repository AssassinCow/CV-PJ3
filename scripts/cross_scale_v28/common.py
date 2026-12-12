"""Local run ownership and lazy access to frozen historical helpers."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/cross_scale_v28_pilot.json'
STATE = ROOT / 'research/cross_scale_v28_20261210'
RUN = ROOT / 'runs/V28_A4_CSR_s17'
ROLES = ROOT / 'research/complementary_residual_v23_20261207/roles'
NATIVE = ROOT / 'data/versions/ai_detection_20261125/cache/train_rgb.npy'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf8')
    replace(tmp, path)


def replace(temporary, destination):
    # Windows readers/antivirus may briefly open the destination without sharing
    # delete access. Retry only PermissionError; preserve atomic replacement.
    for attempt in range(50):
        try:
            os.replace(temporary, destination)
            return
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(.05)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def table(path, records):
    require(bool(records), 'Empty table')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    replace(tmp, path)


def event(stage, **values):
    record = {'stage': stage, 'time': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
              'pid': os.getpid(), **values}
    save(STATE / 'status.json', record)
    with (STATE/'events.jsonl').open('a', encoding='utf8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n')
    print(json.dumps(record, ensure_ascii=False), flush=True)


def configuration():
    c = load(CONFIG)
    require(c['variant'] == 'A4_CSR' and c['run'] == RUN.name and c['seed'] == 17, 'Only A4 seed17 is prepared')
    require(c['updates'] == c['blocks']*c['updates_per_block'] == 7000, 'Update budget changed')
    require(c['effective_batch'] == 32 and c['microbatch'] == 8, 'BN/accumulation contract changed')
    require(c['conditions'] == ['P0_RAW', 'P1_J75', 'P2_PRE384', 'P3_MID384', 'U4', 'U6'], 'Panel changed')
    require(c['CMA_microbatches'] == 320 and c['threshold'] == .5, 'Deployment contract changed')
    require(c['parameters'] == 141649, 'Model contract changed')
    require(c['W_conditions'] == ['Dscale_255_mid', 'Dscale_256_mid', 'Dscale_257_mid'], 'W pixels changed')
    require(c['W_blocks'] == [20, 30, 32, 34, 35, 36, 38, 40], 'W timing changed')
    require(c['CMA_risk_guard'] == {'G_BA_gain': .03, 'raw_BA_floor': -.005, 'G_AUC_floor': -.0025}, 'BN guard changed')
    require(c['relation_scale_mode'] == 'original_no_shared_RMS', 'RMS architecture edit not authorized')
    require([c['fit'], c['select'], c['cal']] == ['fit6800', 'select600', 'cal600'], 'Roles changed')
    require(all(not c[k] for k in ('automatic_controls', 'automatic_seed29', 'pretrained', 'external_images',
                                  'full8000_refit', 'EMA', 'SWA', 'D4', 'automatic_upload', 'automatic_test_export')), 'Unsupported execution scope')
    require(isinstance(c['workers'], int) and c['workers'] >= 0, 'Invalid workers')
    return c


def legacy():
    # Import does not verify/mutate historical contracts or start their runners.
    scripts = str(ROOT / 'scripts')
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from hypotheses_v16 import common as old
    from hypotheses_v16.runner import train_step
    from history_control_v22.data import process
    from local_bag_v26 import common as io
    return old, train_step, process, io


def sources():
    paths = set(Path(__file__).parent.glob('*.py')) | {CONFIG, ROOT/'AGENTS.md'}
    for module in list(sys.modules.values()):
        name = getattr(module, '__file__', None)
        if not name:
            continue
        path = Path(name).resolve()
        if path.suffix == '.py' and (path.is_relative_to(ROOT/'scripts') or path.is_relative_to(ROOT/'src')):
            paths.add(path)
    paths.update(ROLES/(name+'.csv') for name in ('fit6800', 'select600', 'cal600', 'test1000'))
    paths.add(ROOT/'research/competition_update_20261125/train_metadata.json')
    paths.add(ROOT/'research/representation_v18_20261204/roles/scale128.csv')
    paths.update(ROOT/'实验规划'/name for name in ('PJ3_v28_架构与验证合同_20261210.json',
                 'PJ3_v28_跨尺度关系主干_完整实施方案_20261210.md', 'PJ3_v28_A4主力先行_代码就绪说明_20261210.md'))
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(paths)}


def verify_sources():
    for name, expected in load(STATE/'contract.json')['sources'].items():
        require(sha(ROOT/name) == expected, 'Frozen dependency changed: '+name)

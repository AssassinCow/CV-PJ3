"""V30 owns its contracts, checkpoints and logs; old experiments stay frozen."""
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

from scripts.cross_scale_v28 import common as old_io

ROOT = old_io.ROOT
STATE = ROOT/'research/phase_sampling_v30_20261210'
CONFIG = ROOT/'configs/phase_sampling_v30.json'
PLAN = ROOT/'实验规划/PJ3_v30_采样相位主干_实施合同_20261210.md'
RUN = None
VARIANT = None
require, load, save, rows, table, sha, legacy = (old_io.require, old_io.load, old_io.save,
    old_io.rows, old_io.table, old_io.sha, old_io.legacy)


def activate(variant):
    global RUN, VARIANT
    require(variant in ('APS', 'SHIFT'), 'Unknown experiment')
    VARIANT = variant
    RUN = ROOT/f'runs/V30_{variant}_s17'
    RUN.mkdir(parents=True, exist_ok=True)


def configuration():
    config = load(CONFIG)
    require(config['variants'] == ['APS', 'SHIFT'] and config['seed'] == 17, 'Queue changed')
    require(config['updates'] == config['blocks']*config['updates_per_block'] == 8750, 'Budget changed')
    require(config['microbatch'] == 8 and config['effective_batch'] == 32, 'Batch contract changed')
    require(config['parameters'] == 126289 and config['threshold'] == .5, 'Model/threshold changed')
    require(not any(config[key] for key in ('EMA', 'SWA', 'pretrained', 'external_images',
        'full8000_refit', 'automatic_upload', 'automatic_test_export')), 'Unsupported execution')
    return config


def event(stage, **values):
    record = {'stage': stage, 'variant': VARIANT, 'pid': os.getpid(),
              'time': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), **values}
    STATE.mkdir(parents=True, exist_ok=True)
    save(STATE/'status.json', record)
    if RUN is not None:
        save(RUN/'status.json', record)
    with (STATE/'events.jsonl').open('a', encoding='utf8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n')
    print(json.dumps(record, ensure_ascii=False), flush=True)


def sources():
    paths = set(Path(__file__).parent.glob('*.py')) | {CONFIG, PLAN, ROOT/'AGENTS.md'}
    paths.update(old_io.ROLES/(name+'.csv') for name in ('fit6800', 'select600', 'cal600'))
    paths.update((ROOT/'research/competition_update_20261125/train_metadata.json',
                  ROOT/'research/representation_v18_20261204/roles/scale128.csv'))
    for module in list(sys.modules.values()):
        filename = getattr(module, '__file__', None)
        if filename:
            path = Path(filename).resolve()
            if path.suffix == '.py' and (path.is_relative_to(ROOT/'scripts') or path.is_relative_to(ROOT/'src')):
                paths.add(path)
    return {path.relative_to(ROOT).as_posix(): sha(path) for path in sorted(paths)}


def verify():
    for relative, expected in load(STATE/'contract.json')['sources'].items():
        require(sha(ROOT/relative) == expected, 'Frozen V30 dependency changed: '+relative)

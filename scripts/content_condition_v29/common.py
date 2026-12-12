"""Single pilot ownership; frozen historical helpers are reused without mutation."""
from datetime import datetime
from pathlib import Path
import json
import os
import sys
from zoneinfo import ZoneInfo

from scripts.cross_scale_v28 import common as previous

ROOT = previous.ROOT
CONFIG = ROOT/'configs/content_condition_v29_pilot.json'
DESIGN = ROOT/'实验规划/PJ3_v29_架构与执行合同_20261210.json'
PLAN = ROOT/'实验规划/PJ3_v29_内容条件残差主干_具体实验方案_20261210.md'
ADDENDUM = ROOT/'实验规划/PJ3_v29_COND主力先行_执行补充_20261210.md'
STATE = ROOT/'research/content_condition_v29_20261210'
RUN = ROOT/'runs/V29_COND_s17'
require, load, save, rows, table, sha = (previous.require, previous.load, previous.save,
                                      previous.rows, previous.table, previous.sha)
legacy = previous.legacy


def configuration():
    config = load(CONFIG)
    require(config['variant'] == 'COND' and config['run'] == RUN.name and config['seed'] == 17,
            'Only COND seed17 is authorized')
    require(config['updates'] == config['blocks']*config['updates_per_block'] == 8750, 'Budget changed')
    require(config['effective_batch'] == 32 and config['microbatch'] == 8, 'Batch contract changed')
    require(config['parameters'] == 208745 and config['BN_count'] == 18, 'Architecture changed')
    require(config['maximum_submission_files'] == 1 and config['threshold'] == .5, 'Delivery scope changed')
    require(config['conditions'] == ['P0_RAW', 'P1_J75', 'P2_PRE384', 'P3_MID384', 'U4', 'U6'], 'G changed')
    require(config['W_blocks'] == load(DESIGN)['evaluation']['W_blocks'], 'W timing changed')
    require(all(not config[key] for key in ('automatic_controls', 'automatic_seed29', 'automatic_SHIFT',
        'automatic_test_export', 'automatic_upload', 'EMA', 'SWA', 'D4', 'pretrained', 'external_images',
        'full8000_refit')), 'Unsupported scope')
    return config


def event(stage, **values):
    record = {'stage': stage, 'time': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
              'pid': os.getpid(), **values}
    STATE.mkdir(parents=True, exist_ok=True)
    save(STATE/'status.json', record)
    with (STATE/'events.jsonl').open('a', encoding='utf8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n')
    print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)


def sources():
    paths = {ROOT/name for name in previous.sources()}
    paths.update(Path(__file__).parent.glob('*.py'))
    paths.update((CONFIG, DESIGN, PLAN, ADDENDUM))
    for module in list(sys.modules.values()):
        name = getattr(module, '__file__', None)
        if name:
            path = Path(name).resolve()
            if path.suffix == '.py' and path.is_relative_to(ROOT/'scripts'):
                paths.add(path)
    return {path.relative_to(ROOT).as_posix(): sha(path) for path in sorted(paths)}


def verify_sources():
    for relative, expected in load(STATE/'runtime_contract.json')['sources'].items():
        require(sha(ROOT/relative) == expected, 'Frozen V29 dependency changed: '+relative)


def engineering_update(purpose):
    path = STATE/'engineering_updates.json'
    ledger = load(path) if path.exists() else {'optimizer_updates': 0, 'attempts': []}
    require(ledger['optimizer_updates'] < configuration()['engineering_optimizer_updates_maximum'],
            'Engineering optimizer budget exhausted')
    ledger['optimizer_updates'] += 1
    ledger['attempts'].append({'purpose': purpose, 'count': ledger['optimizer_updates']})
    save(path, ledger)

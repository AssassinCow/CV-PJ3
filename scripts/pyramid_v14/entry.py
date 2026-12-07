import argparse
import gc
import json
import os
from pathlib import Path
import sys
import threading
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import torch

from pyramid_v14 import common as shared


def queue():
    from pyramid_v14.prepare import prepare
    from pyramid_v14.runner import train, train_predictor
    from pyramid_v14.review import gate, review, transfer_report, finish
    prepare()
    decisions = []
    for variant in shared.CORE:
        train(variant)
        review(variant)
        if variant != 'P0':
            parent = {'H1': 'R1', 'P1': 'P0', 'C1': 'P1'}[variant]
            decisions.append(gate(variant, parent))
    pyramid_support = next(row for row in decisions if row['candidate'] == 'P1')
    if pyramid_support['continue']:
        shared.freeze(shared.STATE / 'decisions/G1_start.json', {'start': True, 'parent_gate': pyramid_support,
                      'reason': 'Registered multi-scale mechanism or fixed-system gate passed', 'test_used': False})
        train_predictor()
        train('G1'); review('G1')
        decisions.append(gate('G1', 'P1'))
    else:
        shared.freeze(shared.STATE / 'decisions/G1_start.json', {'start': False,
                      'reason': 'Registered P1 support condition not met; retain core independent C1', 'test_used': False})
    eligible = {row['candidate']: row for row in decisions if row['continue']}
    priority = ['G1', 'C1', 'P1', 'H1']
    chosen = next((name for name in priority if name in eligible and eligible[name]['mechanism_supported']), None)
    chosen = chosen or next((name for name in priority if name in eligible), None)
    if chosen == 'H1':
        choice = {'candidate': chosen, 'parent': 'D1', 'parent_transfer': 'D1', 'new_variants': ['T_H1']}
    elif chosen:
        parent = eligible[chosen]['parent']
        choice = {'candidate': chosen, 'parent': parent, 'parent_transfer': 'T_' + parent,
                  'new_variants': ['T_' + parent, 'T_' + chosen]}
    else:
        choice = {'candidate': None, 'new_variants': [], 'reason': 'No registered mechanism or fixed-system gate passed'}
    choice.update(test_statistics_used=False, calibration_used=False,
                  priority_definition='Mechanism-supported before system-only; fixed G1,C1,P1,H1 priority; no cross-panel score ranking')
    shared.freeze(shared.STATE / 'transfer_choice.json', choice)
    for variant in choice['new_variants']:
        train(variant)
        review(variant)
        transfer_report(variant)
    finish()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'queue', 'train', 'review'])
    parser.add_argument('--variant')
    arguments = parser.parse_args()
    stop = threading.Event()
    monitoring = threading.Thread(target=shared.monitor, args=(stop,), daemon=True)
    monitoring.start()
    shared.STATE.mkdir(parents=True, exist_ok=True)
    try:
        if arguments.command == 'prepare':
            from pyramid_v14.prepare import prepare
            prepare()
        elif arguments.command == 'queue':
            with shared.old.parent.runtime.run_lock(shared.STATE):
                queue()
        elif arguments.command == 'train':
            shared.require(arguments.variant, 'Missing variant')
            from pyramid_v14.runner import train
            train(arguments.variant)
        else:
            shared.require(arguments.variant, 'Missing variant')
            from pyramid_v14.review import review
            review(arguments.variant)
    except BaseException as error:
        shared.save(shared.STATE / 'failure_latest.json', {'at': shared.timestamp(), 'error': repr(error),
                    'traceback': traceback.format_exc(), 'command': arguments.command})
        shared.event('failed', error=repr(error))
        shared.status('failed', error=repr(error))
        raise
    finally:
        stop.set()
        monitoring.join(timeout=2)


if __name__ == '__main__':
    main()

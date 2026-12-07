import argparse
import os
from pathlib import Path
import sys
import threading
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

from hypotheses_v16 import common as shared


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['queue', 'preflight', 'train', 'review', 'supplement'])
    parser.add_argument('--variant')
    parser.add_argument('--wait-v15', action='store_true')
    arguments = parser.parse_args()
    shared.STATE.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    monitor = threading.Thread(target=shared.monitor, args=(stop,), daemon=True)
    monitor.start()
    try:
        with shared.base.old.parent.runtime.run_lock(shared.STATE):
            if arguments.wait_v15:
                shared.status('waiting_V15_completion', EMA=False)
                while not (shared.previous.STATE / 'completion.json').exists():
                    if stop.wait(30):
                        return
            if arguments.command == 'queue':
                from hypotheses_v16.execution import queue
                queue()
            elif arguments.command == 'preflight':
                from hypotheses_v16.prepare import prepare
                prepare()
            elif arguments.command == 'train':
                from hypotheses_v16.runner import train
                train(arguments.variant)
            elif arguments.command == 'supplement':
                from hypotheses_v16.execution import v15_supplement
                v15_supplement()
            else:
                from hypotheses_v16.review import review
                review(arguments.variant)
    except BaseException as error:
        shared.save(shared.STATE / 'failure_latest.json', {'at': shared.timestamp(), 'error': repr(error), 'traceback': traceback.format_exc()})
        shared.status('failed', error=repr(error))
        shared.event('failed', error=repr(error))
        raise
    finally:
        stop.set()
        monitor.join(timeout=2)


if __name__ == '__main__':
    main()

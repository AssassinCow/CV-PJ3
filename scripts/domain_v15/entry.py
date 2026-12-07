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

from domain_v15 import common as shared


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['A', 'queue', 'preflight', 'train', 'review'])
    parser.add_argument('--variant')
    arguments = parser.parse_args()
    shared.STATE.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    monitoring = threading.Thread(target=shared.monitor, args=(stop,), daemon=True)
    monitoring.start()
    try:
        with shared.base.old.parent.runtime.run_lock(shared.STATE):
            if arguments.command == 'A':
                from domain_v15.diagnostics import stage_a
                stage_a()
            elif arguments.command == 'queue':
                from domain_v15.execution import queue
                queue()
            elif arguments.command == 'preflight':
                from domain_v15.prepare import prepare
                prepare()
            elif arguments.command == 'train':
                from domain_v15.runner import train
                train(arguments.variant)
            else:
                from domain_v15.review import review
                review(arguments.variant)
    except BaseException as error:
        shared.save(shared.STATE / 'failure_latest.json', {'at': shared.timestamp(), 'command': arguments.command,
                    'error': repr(error), 'traceback': traceback.format_exc()})
        shared.status('failed', error=repr(error))
        shared.event('failed', error=repr(error))
        raise
    finally:
        stop.set()
        monitoring.join(timeout=2)


if __name__ == '__main__':
    main()

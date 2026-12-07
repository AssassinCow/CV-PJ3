import argparse
import os
from pathlib import Path
import sys
import traceback


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

from history_v17 import common as shared


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('preflight', 'train', 'queue', 'review'))
    parser.add_argument('--name')
    options = parser.parse_args()
    try:
        with shared.old.base.old.parent.runtime.run_lock(shared.STATE):
            if options.command == 'preflight':
                from history_v17.prepare import prepare
                prepare()
            elif options.command == 'train':
                from history_v17.runner import train
                train(options.name)
            elif options.command == 'review':
                from history_v17.review import review
                review(options.name)
            else:
                from history_v17.execution import queue
                queue()
    except BaseException as error:
        shared.save(shared.STATE / 'failure_latest.json', {'at': shared.timestamp(), 'error': repr(error),
                    'traceback': traceback.format_exc(), 'command': options.command, 'name': options.name})
        shared.status('failed', error=repr(error))
        raise


if __name__ == '__main__':
    main()

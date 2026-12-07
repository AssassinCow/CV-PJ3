import argparse
import os
from pathlib import Path
import sys
import traceback


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

from robust_single_v19 import common as shared


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('preflight', 'queue', 'train', 'review'))
    parser.add_argument('--name')
    options = parser.parse_args()
    try:
        with shared.previous.previous.old.base.old.parent.runtime.run_lock(shared.STATE):
            if options.command == 'preflight':
                from robust_single_v19.prepare import prepare
                prepare()
            elif options.command == 'queue':
                from robust_single_v19.execution import queue
                queue()
            elif options.command == 'train':
                from robust_single_v19.training import train
                train(options.name)
            else:
                from robust_single_v19.analysis import review
                review(options.name)
    except BaseException as error:
        shared.save(shared.STATE / 'failure_latest.json', {'at': shared.timestamp(), 'error': repr(error),
                    'traceback': traceback.format_exc(), 'command': options.command})
        shared.status('failed', error=repr(error), command=options.command)
        raise


if __name__ == '__main__':
    main()

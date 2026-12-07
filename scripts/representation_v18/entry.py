import argparse
import os
from pathlib import Path
import sys
import traceback


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

from representation_v18 import common as shared


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('preflight', 'diagnose', 'train', 'review', 'queue', 'finish'))
    parser.add_argument('--name')
    options = parser.parse_args()
    try:
        with shared.previous.old.base.old.parent.runtime.run_lock(shared.STATE):
            if options.command == 'preflight':
                from representation_v18.prepare import prepare
                prepare()
            elif options.command == 'train':
                from representation_v18.runner import train
                train(options.name)
            elif options.command == 'diagnose':
                from representation_v18.diagnostics import diagnose
                diagnose()
            elif options.command == 'review':
                from representation_v18.review import review
                review(options.name)
            else:
                from representation_v18.execution import queue, finish
                (queue if options.command == 'queue' else finish)()
    except BaseException as error:
        shared.save(shared.STATE / 'failure_latest.json', {'at': shared.timestamp(), 'command': options.command,
                    'name': options.name, 'error': repr(error), 'traceback': traceback.format_exc()})
        shared.status('failed', error=repr(error), command=options.command, name=options.name)
        raise


if __name__ == '__main__':
    main()

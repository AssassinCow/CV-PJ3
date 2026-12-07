import argparse
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

from normalization_v21 import common as shared

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('preflight', 'queue', 'train', 'finish'))
    parser.add_argument('--name')
    options = parser.parse_args()
    try:
        with shared.old.previous.previous.old.base.old.parent.runtime.run_lock(shared.STATE):
            from normalization_v21.initialization import activate
            activate()
            if options.command == 'preflight':
                from normalization_v21.prepare import preflight
                preflight()
            elif options.command == 'train':
                from normalization_v21.training import train
                train(options.name)
            elif options.command == 'queue':
                from normalization_v21.execution import queue
                queue()
            else:
                from normalization_v21.execution import finish
                finish()
    except shared.PauseRequested as error:
        shared.status('paused_by_user', reason=str(error), resume='latest complete block')
        shared.event('paused_by_user', reason=str(error))
    except BaseException as error:
        shared.save(shared.STATE / 'failure_latest.json', {'at': shared.timestamp(), 'error': repr(error), 'traceback': traceback.format_exc()})
        shared.status('failed', error=repr(error))
        raise

if __name__ == '__main__':
    main()

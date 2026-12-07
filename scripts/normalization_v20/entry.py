import argparse
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

from normalization_v20 import common as shared

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('preflight', 'queue', 'train', 'diagnostics', 'finish'))
    parser.add_argument('--name')
    options = parser.parse_args()
    try:
        with shared.old.previous.previous.old.base.old.parent.runtime.run_lock(shared.STATE):
            if options.command == 'preflight':
                from normalization_v20.prepare import preflight
                preflight()
            elif options.command == 'train':
                from normalization_v20.training import train
                train(options.name)
            elif options.command == 'diagnostics':
                from normalization_v20.analysis import four_cells, calibrations
                shared.setup(17)
                four_cells()
                calibrations()
            elif options.command == 'queue':
                from normalization_v20.execution import queue
                queue()
            else:
                from normalization_v20.execution import finish
                finish()
    except BaseException as error:
        shared.save(shared.STATE / 'failure_latest.json', {'at': shared.timestamp(), 'error': repr(error), 'traceback': traceback.format_exc()})
        shared.status('failed', error=repr(error))
        raise

if __name__ == '__main__':
    main()


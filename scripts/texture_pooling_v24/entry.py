import argparse
import ctypes
import os
from pathlib import Path
import sys
import traceback


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'
os.environ['PYTHONIOENCODING'] = 'utf-8'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('diagnostics', 'preflight', 'queue', 'resume', 'status'))
    arguments = parser.parse_args()
    from texture_pooling_v24 import common as shared
    if arguments.command == 'status':
        print(__import__('json').dumps(shared.load(shared.STATE / 'status.json'), ensure_ascii=False))
        return
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    monitor = None
    try:
        with shared.run_lock():
            monitor = shared.start_resource_monitor()
            from texture_pooling_v24 import execution
            execution.execute(arguments.command)
            failure = shared.STATE / 'failure.json'
            if failure.exists():
                shared.freeze(shared.STATE / 'checks/resolved_failures' / (shared.digest(failure) + '.json'),
                              {'failure': shared.load(failure), 'resolved_at': shared.timestamp()})
                failure.unlink()
    except shared.PauseRequested as error:
        shared.status('paused', reason=str(error))
        shared.event('paused', reason=str(error))
    except Exception:
        shared.save(shared.STATE / 'failure.json', {'at': shared.timestamp(), 'traceback': traceback.format_exc()})
        shared.status('failed', traceback=traceback.format_exc())
        shared.event('execution_failure', traceback=traceback.format_exc())
        raise
    finally:
        if monitor is not None:
            monitor.set()
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == '__main__':
    main()

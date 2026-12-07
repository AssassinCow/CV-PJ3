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
    parser.add_argument('command', choices=('preflight', 'queue', 'resume', 'status'))
    arguments = parser.parse_args()
    from complementary_residual_v23 import common as shared
    if arguments.command == 'status':
        path = shared.STATE / 'status.json'
        print(__import__('json').dumps(shared.load(path) if path.exists() else {'phase': 'not_started'}, ensure_ascii=False))
        return
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    resource_monitor = None
    try:
        with shared.run_lock():
            resource_monitor = shared.start_resource_monitor()
            if arguments.command == 'preflight':
                from complementary_residual_v23.preflight import run
                run()
            else:
                from complementary_residual_v23.execution import execute
                execute()
            failure = shared.STATE / 'failure.json'
            if failure.exists():
                shared.freeze(shared.STATE / 'checks/resolved_failures' / (shared.digest(failure) + '.json'),
                              {'failure': shared.load(failure), 'resolved_at': shared.timestamp(), 'command': arguments.command})
                failure.unlink()
    except shared.PauseRequested as error:
        shared.status('paused', reason=str(error))
        shared.event('paused', reason=str(error))
    except Exception:
        shared.event('execution_failure', traceback=traceback.format_exc())
        shared.save(shared.STATE / 'failure.json', {'at': shared.timestamp(), 'traceback': traceback.format_exc()})
        shared.status('failed', traceback=traceback.format_exc())
        raise
    finally:
        if resource_monitor is not None:
            resource_monitor.set()
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == '__main__':
    main()

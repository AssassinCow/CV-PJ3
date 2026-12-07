import argparse
import os
from pathlib import Path
import sys
import traceback


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('stage-a', 'queue', 'preflight'))
    arguments = parser.parse_args()
    from history_control_v22 import common as shared
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        with shared.run_lock():
            if arguments.command == 'stage-a':
                from history_control_v22.prepare import stage_a
                stage_a()
            else:
                from history_control_v22.execution import execute
                execute(preflight_only=arguments.command == 'preflight')
            failure = shared.STATE / 'failure.json'
            if failure.exists():
                shared.freeze(shared.STATE / 'checks/resolved_failures' / (shared.digest(failure) + '.json'),
                              {'original_failure': shared.load(failure), 'resolved_at': shared.timestamp(),
                               'successful_command': arguments.command})
    except shared.PauseRequested as error:
        shared.status('paused', reason=str(error))
        shared.event('paused', reason=str(error))
    except Exception:
        shared.save(shared.STATE / 'failure.json', {'at': shared.timestamp(), 'traceback': traceback.format_exc()})
        shared.status('failed', traceback=traceback.format_exc())
        raise
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == '__main__':
    main()

from contextlib import contextmanager
from pathlib import Path
import os
import sys
import threading
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

from domain_v15 import common as shared
from domain_v15.execution import queue


def main():
    shared.verify_stage('training')
    original_freeze = shared.freeze
    restored_path = shared.STATE / 'decisions/transfer_queue.json'

    def resume_freeze(path, value):
        if Path(path) == restored_path and Path(path).exists():
            existing = shared.load(path)
            shared.require({key: entry for key, entry in existing.items() if key != 'at'} ==
                           {key: entry for key, entry in value.items() if key != 'at'}, 'Frozen transfer work changed')
            return
        return original_freeze(path, value)

    proof = shared.STATE / 'resume_repairs/timestamp_registration.json'
    shared.save(proof, {'repair': 'Reuse exact frozen transfer work instead of comparing a newly generated timestamp',
                'wrapper_sha256': shared.digest(Path(__file__)), 'frozen_training_sources_modified': False,
                'training_math_changed': False, 'queue_sha256': shared.digest(restored_path), 'at': shared.timestamp()})
    stop = threading.Event()
    monitor = threading.Thread(target=shared.monitor, args=(stop,), daemon=True)
    monitor.start()
    try:
        with shared.base.old.parent.runtime.run_lock(shared.STATE), patch.object(shared, 'freeze', resume_freeze):
            queue()
    except BaseException as error:
        import traceback
        shared.save(shared.STATE / 'resume_repairs/failure_latest.json', {'at': shared.timestamp(), 'error': repr(error), 'traceback': traceback.format_exc()})
        shared.event('failed', error=repr(error))
        raise
    finally:
        stop.set()
        monitor.join(timeout=2)


if __name__ == '__main__':
    main()

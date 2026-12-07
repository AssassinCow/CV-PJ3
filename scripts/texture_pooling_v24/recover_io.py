import json
import os
from pathlib import Path
import sys
import time
import uuid


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'
os.environ['PYTHONIOENCODING'] = 'utf-8'


def atomic_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    try:
        for attempt in range(12):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                if attempt == 11:
                    raise
                time.sleep(.025 * (attempt + 1))
    finally:
        temporary.unlink(missing_ok=True)


def main():
    from texture_pooling_v24 import common as shared
    from texture_pooling_v24 import entry
    shared.verify_contract()
    receipt = shared.STATE / 'checks/io_recovery_v1.json'
    failure = shared.STATE / 'failure.json'
    if not receipt.exists():
        original = shared.load(failure)
        shared.require('WinError 5' in original['traceback'] and 'status.json.tmp' in original['traceback'],
                       'Only registered Windows status replacement failure may use this recovery')
        frozen = shared.load(shared.STATE / 'contracts/training.json')
        shared.require('scripts\\texture_pooling_v24\\recover_io.py' not in frozen['source_hashes'],
                       'Recovery must be separately versioned')
        record = {'at': shared.timestamp(), 'scope': 'JSON atomic write IO only',
                  'previous_failure': original, 'recovery_source': str(Path(__file__).relative_to(ROOT)),
                  'recovery_source_SHA256': shared.digest(__file__),
                  'initial_training_contract_SHA256': shared.digest(shared.STATE / 'contracts/training.json'),
                  'frozen_training_sources_unchanged': True, 'model_data_optimizer_gates_changed': False,
                  'resume_run': 'V24_RP_CONTRAST_s17', 'resume_complete_block': 11, 'resume_update': 1925,
                  'discarded_optimizer_updates': 171,
                  'discarded_update_derivation': 'failure at next logging point after update2086, hence update2096; complete checkpoint1925',
                  'recovery_retries_for_this_root_cause': 1}
        atomic_save(receipt, record)
        ledger = shared.budget()
        ledger['discarded_optimizer_updates'] = ledger.get('discarded_optimizer_updates', 0) + 171
        ledger.setdefault('failure_attempts', []).append({'run': 'V24_RP_CONTRAST_s17', 'reason': 'Windows status replacement',
                      'discarded_updates': 171, 'saved_update': 1925, 'failure_update': 2096, 'at': original['at']})
        atomic_save(shared.STATE / 'budget.json', ledger)
    else:
        shared.require(shared.load(receipt)['recovery_source_SHA256'] == shared.digest(__file__), 'IO recovery source changed')
    if failure.exists():
        original = shared.load(failure)
        atomic_save(shared.STATE / 'checks/recovery_incidents' / (shared.digest(failure) + '.json'), original)
        failure.unlink()
    shared.save = atomic_save
    shared.adapted['save'] = atomic_save
    shared.event('IO_recovery_started', complete_block=11, complete_update=1925,
                 discarded_optimizer_updates=171, model_data_optimizer_gates_unchanged=True)
    entry.main()


if __name__ == '__main__':
    main()

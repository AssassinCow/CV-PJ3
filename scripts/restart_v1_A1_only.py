import os
from pathlib import Path
import threading
import traceback

os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import torch

import restart_v1 as engine
import restart_v1_core as core


common = core.common


def recover_journals():
    folder = core.run_folder('A1')
    saved = torch.load(folder / 'last.pt', map_location='cpu', weights_only=False)
    core.validate()
    common.require(saved['sources'] == core.sources(), 'Cannot resume changed A1 source')
    step = saved['step']
    archive = folder / 'execution_segments' / f'A1_only_resume_step_{step:06d}'
    records = {}
    for name in ('training.jsonl', 'evaluation.jsonl', 'input_trace.jsonl'):
        path = folder / name
        if not path.exists():
            continue
        original = path.read_bytes()
        destination = archive / name
        if not destination.exists():
            common.atomic_bytes(destination, original)
        entries = [line for line in original.decode('utf-8').splitlines() if line]
        import json
        retained = [line for line in entries if json.loads(line)['step'] <= step]
        if len(retained) != len(entries):
            common.atomic_bytes(path, ('\n'.join(retained) + '\n').encode('utf-8'))
        records[name] = {'retained': len(retained), 'uncheckpointed_archived': len(entries) - len(retained)}
    change = {'at': common.now(), 'reason': 'User requested pause after A1; B1 must not start',
              'resume_step': step, 'checkpoint_sha256': common.file_hash(folder / 'last.pt'),
              'runtime_wrapper_sha256': common.file_hash(__file__), 'frozen_training_sources_unchanged': True,
              'journals': records, 'queue': ['A1'], 'B1_authorized_to_start': False}
    common.save_json(archive / 'recovery.json', change)
    common.save_json(core.STATE / 'queue_override.json', change)
    engine.event('queue_changed_to_A1_only', **change)


def main():
    core.setup()
    recover_journals()
    stop = threading.Event()
    thread = threading.Thread(target=engine.monitor, args=(stop,), daemon=True)
    thread.start()
    try:
        with common.lock(core.STATE / 'training.lock'):
            engine.train('A1', resume=True)
            engine.finalize_attention()
            engine.status('paused_after_A1_by_user', completed=['A1'], B1_started=False,
                          pending=['B1'], competition_accuracy=None, uploaded=False)
            common.save_json(core.STATE / 'handoff.json', {'at': common.now(), 'status': 'paused_after_A1_by_user',
                                                        'completed': ['A1'], 'pending': ['B1'], 'B1_started': False,
                                                        'incumbent_competition_accuracy': .611,
                                                        'new_competition_improvement_proven': False,
                                                        'submission': 'submissions/submission_A1.csv', 'manual_upload_only': True,
                                                        'next_action': 'Wait for user direction; do not start B1 automatically'})
            engine.event('A1_finished_queue_paused', B1_started=False, upload_performed=False)
    except Exception:
        error = traceback.format_exc()
        engine.status('failed', experiment='A1', error=error, B1_started=False)
        engine.event('A1_failed', error=error, B1_started=False)
        raise
    finally:
        stop.set()
        thread.join(timeout=2)


if __name__ == '__main__':
    main()

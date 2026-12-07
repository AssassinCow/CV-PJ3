import argparse
from pathlib import Path
import subprocess
import sys
import time

import psutil

from evidence_v9_common import load, require, save


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/transfer_v12_20261130'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait-pid', type=int, required=True)
    args = parser.parse_args()
    try:
        process = psutil.Process(args.wait_pid)
        command = ' '.join(process.cmdline())
        require('transfer_v12.py' in command and 'C0' in command, 'Supervisor target is not the existing C0 training')
        created = process.create_time()
    except psutil.NoSuchProcess:
        created = None
    save(STATE / 'supervisor.json', {'phase': 'waiting_for_existing_C0', 'wait_pid': args.wait_pid,
         'process_created': created, 'parallel_training_authorized': False, 'automatic_upload': False})
    while created is not None:
        try:
            if not process.is_running() or process.create_time() != created or process.status() == psutil.STATUS_ZOMBIE:
                break
        except psutil.NoSuchProcess:
            break
        time.sleep(30)
    require((ROOT / 'runs/V12_C0_s17/result.json').exists(), 'Existing C0 did not finish; refusing to hide a failed trajectory')
    require(load(ROOT / 'runs/V12_C0_s17/result.json')['completed'], 'C0 result is incomplete')
    for name, command in [('conditional_queue', [sys.executable, '-X', 'utf8', '-u', 'scripts/transfer_v12.py', 'queue', '--resume']),
                          ('final_verification', [sys.executable, '-X', 'utf8', '-u', 'scripts/transfer_v12_finalize.py'])]:
        save(STATE / 'supervisor.json', {'phase': name, 'command': command, 'automatic_upload': False})
        with (STATE / 'supervisor_pipeline.log').open('a', encoding='utf-8') as output:
            result = subprocess.run(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT,
                                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        require(result.returncode == 0, 'V12 supervisor stage failed: ' + name)
    save(STATE / 'supervisor.json', {'phase': 'completed', 'automatic_upload': False,
         'final_verification': load(STATE / 'final_integrity_review.json')})
    print('V12 conditional queue and final verification completed', flush=True)


if __name__ == '__main__':
    main()

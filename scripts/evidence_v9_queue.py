import argparse
import csv
import io
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import evidence_v9_common as common


ROOT, STATE = common.ROOT, common.STATE
RUN = ROOT / 'runs/R9_LMR68_s17'


def alive(pid):
    result = subprocess.run(['tasklist', '/FI', f'PID eq {pid}', '/FO', 'CSV', '/NH'], capture_output=True,
                            text=True, timeout=10, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    return any(len(row) > 1 and row[1] == str(pid) for row in csv.reader(io.StringIO(result.stdout)))


def execute(name, arguments):
    common.event('queue_stage_started', stage=name, command=arguments)
    common.save(STATE / 'queue_status.json', {'stage': name, 'pid': os.getpid(), 'at': common.timestamp()})
    log = STATE / f'console_{name}.log'
    with log.open('a', encoding='utf-8') as handle:
        result = subprocess.run([sys.executable, '-u', *arguments], cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
    common.require(result.returncode == 0, f'V9 stage {name} failed; inspect {log}')
    common.event('queue_stage_completed', stage=name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--operator-pid', type=int)
    args = parser.parse_args()
    lock = STATE / 'queue.lock.json'
    if lock.exists():
        previous = common.load(lock)
        common.require(not alive(previous['pid']), 'Another V9 queue is active')
    common.save(lock, {'pid': os.getpid(), 'started_at': common.timestamp()})
    source_files = sorted((ROOT / 'scripts').glob('evidence_v9*.py'))
    sources = common.source_hashes(source_files)
    common.save(STATE / f'queue_sources_{os.getpid()}.json', sources)
    try:
        if not (RUN / 'result.json').exists():
            if args.operator_pid and alive(args.operator_pid):
                common.event('queue_waiting_existing_operator', operator_pid=args.operator_pid)
                while alive(args.operator_pid) and not (RUN / 'result.json').exists():
                    time.sleep(15)
                common.require((RUN / 'result.json').exists(), 'Existing operator exited before completion')
            else:
                command = ['scripts/evidence_v9_operator.py', 'train']
                if (RUN / 'last.pt').exists():
                    command.append('--resume')
                execute('operator_train_recovered', command)
        execute('existing_candidates', ['scripts/evidence_v9_existing.py'])
        execute('cache', ['scripts/evidence_v9_cache.py'])
        execute('heads', ['scripts/evidence_v9_heads.py'])
        execute('diagnostics', ['scripts/evidence_v9_diagnostics.py'])
        execute('delivery', ['scripts/evidence_v9_delivery.py'])
        common.save(STATE / 'queue_status.json', {'stage': 'completed', 'at': common.timestamp(), 'pid': os.getpid()})
    except BaseException as error:
        failure = {'at': common.timestamp(), 'pid': os.getpid(), 'error': repr(error), 'traceback': traceback.format_exc()}
        common.append(STATE / 'queue_failures.jsonl', failure)
        common.save(STATE / 'queue_status.json', {'stage': 'failed', **failure})
        common.event('queue_failed', error=repr(error))
        raise
    finally:
        common.save(lock, {'pid': os.getpid(), 'ended_at': common.timestamp(), 'active': False})


if __name__ == '__main__':
    main()

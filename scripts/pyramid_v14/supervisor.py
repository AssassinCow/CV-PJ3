import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from atomic_io import write_text


ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / 'research/pyramid_v14_20261201'


def timestamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def save(path, value):
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def read_status(path):
    for attempt in range(6):
        try:
            return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        except (OSError, json.JSONDecodeError) as error:
            if attempt == 5:
                return {'read_error': repr(error), 'read_failed_at': timestamp()}
            time.sleep(.05 * (attempt + 1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--command', choices=['prepare', 'queue'], default='queue')
    arguments = parser.parse_args()
    STATE.mkdir(parents=True, exist_ok=True)
    import msvcrt
    lock = (STATE / 'supervisor.lock').open('a+b')
    if lock.tell() == 0:
        lock.write(b'0'); lock.flush()
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    name = datetime.now().strftime('%Y%m%d_%H%M%S')
    stdout_path = STATE / f'queue_{name}.stdout.log'
    stderr_path = STATE / f'queue_{name}.stderr.log'
    with stdout_path.open('w', encoding='utf-8') as stdout, stderr_path.open('w', encoding='utf-8') as stderr:
        process = subprocess.Popen([sys.executable, '-X', 'utf8', '-u', str(ROOT / 'scripts/pyramid_v14/entry.py'), arguments.command],
                                   cwd=ROOT, stdout=stdout, stderr=stderr, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        started = time.monotonic()
        while True:
            code = process.poll()
            status_path = STATE / 'status.json'
            snapshot = read_status(status_path)
            age = time.time() - status_path.stat().st_mtime if status_path.exists() else None
            record = {'checked_at': timestamp(), 'supervisor_pid': os.getpid(), 'worker_pid': process.pid,
                      'worker_alive': code is None, 'exit_code': code, 'status_age_seconds': age,
                      'stale_status_warning': age is not None and age > 1200, 'status': snapshot,
                      'stdout': str(stdout_path.relative_to(ROOT)), 'stderr': str(stderr_path.relative_to(ROOT)),
                      'wall_seconds': time.monotonic() - started, 'automatic_restart': False}
            try:
                gpu = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits'],
                                     capture_output=True, text=True, timeout=10, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                record['GPU'] = gpu.stdout.strip()
            except Exception as error:
                record['GPU_error'] = repr(error)
            save(STATE / 'watchdog_latest.json', record)
            with (STATE / 'watchdog_60sec.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
            if code is not None:
                save(STATE / 'worker_exit.json', record)
                if code != 0:
                    save(STATE / 'attention_required.json', {'at': timestamp(), 'reason': 'Worker exited; inspect stderr and recovery before restarting', **record})
                break
            time.sleep(60)
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
    lock.close()
    raise SystemExit(code)


if __name__ == '__main__':
    main()

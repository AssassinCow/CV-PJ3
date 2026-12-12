"""Run the authorized V33 sequence to completion on one GPU."""
from datetime import datetime, timedelta
from pathlib import Path
import os
import subprocess
import sys
import time
import traceback

import v33_run as v
from local_bag_v26 import common as old

STATE = v.STATE
QUEUE = STATE / 'queue.json'


def mark(**updates):
    state = old.load(QUEUE) if QUEUE.exists() else {}
    state.update(updates)
    state['last_update'] = old.now()
    old.save(QUEUE, state)


def stop_requested():
    if (STATE / 'PAUSE').exists():
        mark(stage='paused')
        raise SystemExit(0)


def invoke(path, *args):
    stop_requested()
    tag = args[0]
    mark(stage='running', active=[path, *args])
    command = [sys.executable, '-u', 'scripts/' + path, *args]
    silence = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    with (STATE / f'queue_{tag}.log').open('a', encoding='utf-8') as stream:
        for attempt in (1, 2):
            child = subprocess.Popen(command, cwd=v.ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                     creationflags=silence)
            mark(active_pid=child.pid, command_attempt=attempt)
            code = child.wait()
            mark(active_pid=None, last_exit_code=code)
            stop_requested()
            if code == 0:
                return
            if attempt == 1:
                time.sleep(5)
        raise RuntimeError(f'{path} {args} failed twice. See queue_{tag}.log.')


def wait_for_initial_A():
    import ctypes
    import ctypes.wintypes as w
    path = STATE / 'A.pid'
    if not path.exists():
        invoke('v33_run.py', 'rgb_midlow')
        return
    pid = int(path.read_text(encoding='utf-8-sig').strip())
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
    kernel.OpenProcess.restype = w.HANDLE
    kernel.WaitForSingleObject.argtypes = [w.HANDLE, w.DWORD]
    kernel.WaitForSingleObject.restype = w.DWORD
    kernel.CloseHandle.argtypes = [w.HANDLE]
    kernel.CloseHandle.restype = w.BOOL
    handle = kernel.OpenProcess(0x00100000, False, pid)
    if handle:
        mark(stage='waiting_for_A', active_pid=pid)
        try:
            while kernel.WaitForSingleObject(handle, 30000) == 0x102:
                stop_requested()
        finally:
            kernel.CloseHandle(handle)
    mark(active_pid=None)
    stop_requested()
    if not (v.Run('rgb_midlow').folder / 'training_complete.json').exists():
        invoke('v33_run.py', 'rgb_midlow')


def training_rate(run):
    history = old.load(run.folder / 'history.json')
    tail = history[-10:]
    return sum(row['training_seconds'] for row in tail) / (len(tail) * run.block_steps)


def main():
    prior = old.load(QUEUE) if QUEUE.exists() else {}
    started = prior.get('started', old.now())
    deadline = datetime.fromisoformat(started) + timedelta(hours=9)
    mark(pid=os.getpid(), started=started, deadline=deadline.isoformat(), order=['A', 'B', 'C (conditional)', 'export'])
    if (STATE / 'completion.json').exists():
        return
    wait_for_initial_A()
    invoke('v33_review.py', 'replay')
    # B preflights run serially and agree on a single microbatch before training either variant.
    for name in ('fs_single', 'fs_dual'):
        invoke('v33_run.py', name, '--preflight-only')
    micro = str(min(old.load(STATE / 'checks' / f'{name}.json')['micro'] for name in ('fs_single', 'fs_dual')))
    mark(B_microbatch=int(micro))
    for name in ('fs_single', 'fs_dual'):
        invoke('v33_run.py', name, '--micro', micro)
    invoke('v33_review.py', 'A')
    invoke('v33_review.py', 'B')
    a = old.load(STATE / 'rgb_midlow_review.json')
    b = old.load(STATE / 'fs_dual_review.json')
    pair = []
    kind = ''
    if a['advance_to_holdout']:
        pair, kind, proxy = ['fold_rgb', 'fold_rgb_midlow'], 'fold_rgb', v.Run('rgb_midlow')
    elif b['advance_to_holdout']:
        pair, kind, proxy = ['fold_fs_single', 'fold_fs_dual'], 'fold_fs', v.Run('fs_dual')
    if pair:
        seconds_left = (deadline - datetime.fromisoformat(old.now())).total_seconds()
        estimate = 2 * v.Run(pair[0]).steps * training_rate(proxy) * 1.20 + 35 * 60
        fits = seconds_left >= estimate + 60 * 60
        mark(F1024={'state': 'planned' if fits else 'skipped_time', 'runs': pair,
                    'estimate_seconds': round(estimate), 'seconds_available': round(seconds_left)})
        if fits:
            for name in pair:
                invoke('v33_run.py', name, '--preflight-only')
            group_micro = str(min(old.load(STATE / 'checks' / f'{name}.json')['micro'] for name in pair))
            for name in pair:
                invoke('v33_run.py', name, '--micro', group_micro)
            invoke('v33_review.py', kind)
            mark(F1024={'state': 'complete', 'runs': pair, 'report': 'F1024_review.json'})
    else:
        mark(F1024={'state': 'skipped_evidence', 'A_passed': False, 'B_passed': False})
    invoke('v33_review.py', 'export')
    mark(stage='complete', active=None, active_pid=None)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        mark(stage='failed', error=traceback.format_exc())
        v.status('queue_failed', traceback=traceback.format_exc())
        raise

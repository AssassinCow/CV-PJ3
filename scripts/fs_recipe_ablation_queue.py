"""Supervise the matched F_S recipe ablations and fixed b40 review."""
import json
import os
import subprocess
import sys

import psutil

from scripts import fs_recipe_ablation_train as t

STUDY = t.STUDY


def command(module, *args, log):
    for attempt in (1,2):
        if (STUDY/'PAUSE').exists():
            t.event('paused')
            return False
        with (STUDY/f'{log}.stdout.log').open('ab') as stdout, (STUDY/f'{log}.stderr.log').open('ab') as stderr:
            child = subprocess.Popen([sys.executable,'-u','-m',module,*args], cwd=t.ROOT,
                                     stdout=stdout, stderr=stderr,
                                     creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            t.c.save(STUDY/'queue.json',{'pid':os.getpid(),'active_pid':child.pid,'phase':module,'attempt':attempt})
            code = child.wait()
        if code == 0:
            return not (STUDY/'PAUSE').exists()
    raise RuntimeError(f'{module} failed twice. Read {log}.stderr.log.')


def all_trained():
    return all((t.folder(variant)/'training_complete.json').exists() for variant in t.verify()['variants'])


def main():
    STUDY.mkdir(parents=True,exist_ok=True)
    lock = STUDY/'supervisor.lock'
    if lock.exists():
        t.c.require(not psutil.pid_exists(t.c.load(lock)['pid']),'F_S ablation supervisor already running')
        lock.unlink()
    with lock.open('x',encoding='utf-8') as stream:
        json.dump({'pid':os.getpid()},stream)
    try:
        if (STUDY/'completion.json').exists():
            return
        if not t.CONTRACT.exists() or not all_trained():
            if not command('scripts.fs_recipe_ablation_train','train',log='train_resume'):
                return
        if all_trained() and command('scripts.fs_recipe_ablation_review',log='review'):
            t.c.require((STUDY/'completion.json').exists(),'Missing final review receipt')
            t.c.save(STUDY/'queue.json',{'pid':os.getpid(),'phase':'complete','active_pid':None})
    except Exception as exc:
        t.event('queue_failed',error=str(exc))
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()



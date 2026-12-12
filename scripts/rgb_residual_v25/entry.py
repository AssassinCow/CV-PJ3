from pathlib import Path
import argparse
import os
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

from rgb_residual_v25 import common as c


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['preflight', 'run', 'finish'])
    args = parser.parse_args()
    from rgb_residual_v25.preflight import run as preflight
    preflight()
    if args.phase == 'preflight':
        return
    c.require(c.load(c.STATE / 'checks/runtime.json')['passed'], 'resume/TTA runtime checks required')
    config = c.load(c.STATE / 'checks/preflight.json')
    c.freeze(c.RUN / 'config.json', {'queue': c.load(c.QUEUE), 'resources': config,
                                     'preflight_sha256': c.sha(c.STATE / 'checks/preflight.json')})
    c.freeze_contract(c.load(c.RUN / 'config.json'))
    c.verify_contract()
    if args.phase == 'run':
        from rgb_residual_v25.training import train
        train()
    from rgb_residual_v25.delivery import finish
    finish()


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        c.status('failed', error=repr(exc), traceback=traceback.format_exc())
        raise

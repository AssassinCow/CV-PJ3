from pathlib import Path
import argparse
import sys
import traceback

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from local_bag_v26 import common as c


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['preflight','run','finish'])
    args=parser.parse_args()
    from local_bag_v26.preflight import run as preflight
    preflight()
    if args.phase=='preflight':
        return
    config=c.load(c.STATE/'checks/preflight.json')
    c.require(c.load(c.STATE/'checks/runtime.json')['passed'],'runtime checks required')
    c.freeze(c.RUN/'config.json',{'queue':c.load(c.QUEUE),'resources':config,
                                 'preflight_sha256':c.sha(c.STATE/'checks/preflight.json')})
    c.freeze_contract(c.load(c.RUN/'config.json'))
    c.verify_contract()
    if args.phase=='run':
        from local_bag_v26.training import train
        train()
    from local_bag_v26.delivery import finish
    finish()


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        c.status('failed',error=repr(exc),traceback=traceback.format_exc())
        raise

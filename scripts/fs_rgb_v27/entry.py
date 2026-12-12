"""Explicit commands only; importing or running without arguments never trains."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]


def main(argv=None):
    parser = argparse.ArgumentParser(description='V27 F_S + shallow RGB supplement; no automatic training')
    parser.add_argument('phase', nargs='?', choices=['describe', 'check', 'train', 'finish'], default='describe')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/fs_rgb_v27.json')
    parser.add_argument('--variant', choices=['both', 'control', 'rgb'], default='both')
    parser.add_argument('--start-training', action='store_true',
                        help='Use only after a new explicit user instruction to start training; never inferred from code preparation')
    args = parser.parse_args(argv)
    # Refuse BEFORE importing datasets, CUDA runtime code, or the training runner.
    if args.phase in ('train', 'finish') and not args.start_training:
        parser.error('Training is not authorized by code preparation. Wait for the user to request training, then pass --start-training.')
    if args.phase == 'describe':
        config = json.loads(args.config.read_text(encoding='utf-8-sig'))
        print(json.dumps({'training_started': False, 'config': config}, ensure_ascii=False, indent=2))
    elif args.phase == 'check':
        from fs_rgb_v27.self_check import run
        out = ROOT / 'research/fs_transfer_v27_20261209/code_checks.json'
        print(json.dumps(run(out), ensure_ascii=False, indent=2))
    else:
        from fs_rgb_v27.runner import run
        run(args.config, phase=args.phase, variant=args.variant)


if __name__ == '__main__':
    main()

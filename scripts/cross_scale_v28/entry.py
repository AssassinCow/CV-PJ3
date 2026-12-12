"""No default action; training and test export require explicit, separate gates."""
import argparse
import json


def main():
    parser = argparse.ArgumentParser(description='V28 A4-only code; no action runs by default')
    parser.add_argument('action', choices=['inspect', 'self-check', 'train', 'finalize', 'export'])
    parser.add_argument('--allow-training', action='store_true')
    parser.add_argument('--allow-test-export', action='store_true')
    args = parser.parse_args()
    from scripts.cross_scale_v28 import common as c
    if args.action == 'inspect':
        print(json.dumps(c.configuration(), ensure_ascii=False, indent=2))
    elif args.action == 'self-check':
        from scripts.cross_scale_v28.self_check import main as check
        check()
    else:
        config = c.configuration()
        # Check gates BEFORE importing legacy runners or allocating GPU memory.
        if args.action == 'train':
            c.require(args.allow_training and config['training_enabled'], 'Training disabled by code-only request')
        if args.action == 'export':
            c.require(args.allow_test_export, 'Test export needs a separate explicit action')
        if args.action == 'finalize':
            c.require((c.RUN/'result.json').exists(), 'No trained result to finalize')
        from scripts.cross_scale_v28 import runner
        if args.action == 'train':
            runner.train(args.allow_training)
        elif args.action == 'finalize':
            runner.finalize()
        else:
            runner.export(args.allow_test_export)


if __name__ == '__main__':
    main()

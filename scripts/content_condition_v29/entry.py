"""No training on import; only the explicit COND pilot is executable."""
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('self-check', 'train', 'finalize', 'freeze-one', 'export'))
    parser.add_argument('--allow-training', action='store_true')
    parser.add_argument('--allow-test-export', action='store_true')
    parser.add_argument('--review')
    arguments = parser.parse_args()
    from scripts.content_condition_v29 import common as c
    if arguments.action == 'self-check':
        from scripts.content_condition_v29.self_check import main as check
        check()
        return
    if arguments.action == 'train':
        c.require(arguments.allow_training, 'Training gate missing')
    if arguments.action == 'export':
        c.require(arguments.allow_test_export, 'Test export gate missing')
    from scripts.content_condition_v29 import runner
    if arguments.action == 'train':
        runner.train(arguments.allow_training)
    elif arguments.action == 'finalize':
        runner.finalize()
    elif arguments.action == 'freeze-one':
        c.require(arguments.review is not None, 'Review JSON required')
        runner.freeze_one(c.ROOT/arguments.review)
    else:
        runner.export_one(arguments.allow_test_export)


if __name__ == '__main__':
    main()

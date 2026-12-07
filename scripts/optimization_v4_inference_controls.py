from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import torch

import optimization_v4 as experiment


def verify_fusion():
    sources = [
        ROOT / 'research/next_round_v3_20261126/delivery/GJ/all_epochs/epoch034',
        ROOT / 'research/architecture_methods_v1_20261126/test_distribution_all_epochs/FR/epoch018',
    ]
    receipts = []
    for source in sources:
        receipt = experiment.bridge.load_json(source / 'verification.json')
        observed = experiment.file_sha256(source / 'test_predictions.csv')
        experiment.require(observed == receipt['predictions_sha256'], 'Frozen fusion input predictions changed')
        receipts.append({'source': str(source.relative_to(ROOT)), 'predictions_sha256': observed,
                         'verification_sha256': experiment.file_sha256(source / 'verification.json'),
                         'model_state_sha256': receipt['model_state_sha256']})
    first = experiment.numeric(experiment.read_csv(sources[0] / 'test_predictions.csv'))
    second = experiment.numeric(experiment.read_csv(sources[1] / 'test_predictions.csv'))
    calculated = experiment.fuse_rows(first, second)
    recorded = experiment.numeric(experiment.read_csv(experiment.STATE / 'F0/test_predictions.csv'))
    experiment.require([row['image_id'] for row in calculated] == [row['image_id'] for row in recorded], 'Fusion identity changed')
    maximum = max(abs(left['logit'] - right['logit']) for left, right in zip(calculated, recorded))
    experiment.require(maximum == 0, 'Independent fixed fusion replay differs')
    experiment.save_json(experiment.STATE / 'F0/input_identity_review.json',
                         {'passed': True, 'inputs': receipts, 'test_logit_replay_max_difference': maximum,
                          'threshold': 0.5, 'weights': [0.5, 0.5], 'new_model_training': False})


def controls(variant):
    freeze = experiment.bridge.load_json(experiment.STATE / f'delivery/{variant}/selection_freeze.json')
    candidate = next(row for row in freeze['candidates'] if 'EMA_native_best' in row['roles'])
    output = experiment.STATE / f'inference_controls/{variant}'
    if (output / 'verification.json').exists():
        return
    source = ROOT / candidate['checkpoint']
    freeze_control = {'variant': variant, 'checkpoint': candidate['checkpoint'],
                      'checkpoint_sha256': experiment.file_sha256(source), 'methods': ['canonical', 'four_reference_mean', 'four_flip_TTA'],
                      'aggregation': 'mean_logit', 'threshold': 0.5, 'chosen_by': 'predeclared_EMA_native_development_minimum',
                      'test_statistics_used_for_selection': False}
    experiment.save_json(output / 'freeze_before_inference.json', freeze_control)
    experiment.bridge.current.setup()
    model = experiment.PhaseNPR().cuda()
    saved = torch.load(source, map_location='cpu', weights_only=False)
    model.load_state_dict(saved['model'])
    development, panel = experiment.bridge.panels()
    development_loader = experiment.loader(experiment.LabeledEvaluation(
        [(row, condition) for condition in ('raw', *experiment.BOUNDARIES) for row in panel]))
    test_loader = experiment.loader(experiment.bridge.full.FullTest(
        experiment.read_csv(experiment.bridge.current.STATE / 'test_manifest.csv')))
    template = experiment.read_csv(experiment.DATA / 'sample_submission.csv')
    raw_development = experiment.predict(model, development_loader)
    raw_tests = experiment.numeric(experiment.read_csv(experiment.RUNS[variant] / f'test/ema/epoch{candidate["epoch"]:03d}.csv'))
    summaries, receipts = [], []
    for method in ('canonical', 'four_reference_mean', 'four_flip_TTA'):
        if method == 'canonical':
            dev_predictions, tests = raw_development, raw_tests
        else:
            dev_groups, test_groups = [raw_development], [raw_tests]
            settings = [{'reference': phase} for phase in (1, 2, 3)] if method == 'four_reference_mean' else [
                {'flip': axes} for axes in ((-1,), (-2,), (-2, -1))]
            for settings_item in settings:
                dev_groups.append(experiment.predict(model, development_loader, **settings_item))
                test_groups.append(experiment.predict(model, test_loader, **settings_item))
            dev_predictions = experiment.average_logits(dev_groups)
            tests = experiment.average_logits(test_groups)
        experiment.check_test(tests, template)
        experiment.table(output / method / 'development.csv', dev_predictions)
        experiment.table(output / method / 'test_predictions.csv', tests)
        submission = output / method / f'submission_{variant}_EMA_epoch{candidate["epoch"]:03d}_{method}.csv'
        experiment.table(submission, [{'image_id': row['image_id'], 'label': row['prediction']} for row in tests])
        for condition in ('raw', *experiment.BOUNDARIES):
            summaries.append({'variant': variant, 'epoch': candidate['epoch'], 'method': method, 'condition': condition,
                              **experiment.independent_metrics([row for row in dev_predictions if row['condition'] == condition])})
        receipts.append({'method': method, 'test_rows': len(tests), 'predicted_AI': sum(row['prediction'] for row in tests),
                         'test_changes_vs_single_forward': experiment.delta(raw_tests, tests),
                         'submission': str(submission.relative_to(ROOT)), 'submission_sha256': experiment.file_sha256(submission),
                         'competition_accuracy': None})
    experiment.table(output / 'comparison.csv', summaries)
    experiment.save_json(output / 'verification.json', {'passed': True, **freeze_control, 'receipts': receipts,
                         'new_training_updates': 0, 'candidate_selection_changed': False,
                         'four_forward_control_for_extra_compute': True})
    experiment.event('inference_controls_completed', variant=variant, main_single_forward_candidate_unchanged=True)
    del model, saved, development_loader, test_loader
    torch.cuda.empty_cache()


def main():
    verify_fusion()
    if (experiment.STATE / 'delivery/P1/verification.json').exists():
        for variant in ('E0', 'P1'):
            controls(variant)


if __name__ == '__main__':
    main()

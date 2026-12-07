import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path

os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss, roc_auc_score

import representation_v1_core as core


def journal(path):
    if not path.exists():
        return []
    lines = path.read_text(encoding='utf-8').splitlines()
    records = []
    for index, line in enumerate(lines):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            core.require(index == len(lines) - 1, 'Malformed interior journal record')
    return records


def independently_measured(predictions):
    labels = np.array([int(row['label']) for row in predictions])
    logits = np.array([float(row['logit']) for row in predictions], dtype=np.float64)
    probabilities = np.where(logits >= 0, 1 / (1 + np.exp(-np.minimum(logits, 700))), np.exp(np.maximum(logits, -700)) / (1 + np.exp(np.maximum(logits, -700))))
    require_both = len(set(labels)) == 2
    correct = (logits >= 0).astype(int)
    bce = np.mean(np.maximum(logits, 0) - labels * logits + np.log1p(np.exp(-np.abs(logits))))
    return {'n': len(labels), 'accuracy': float(accuracy_score(labels, correct)),
            'balanced_accuracy': float(balanced_accuracy_score(labels, correct)) if require_both else None,
            'auc': float(roc_auc_score(labels, logits)) if require_both else None,
            'bce': float(bce), 'real_recall': float(np.mean(correct[labels == 0] == 0)) if np.any(labels == 0) else None,
            'fake_recall': float(np.mean(correct[labels == 1] == 1)) if np.any(labels == 1) else None}


def verify_development(path, manifest):
    predictions = core.read_csv(path)
    expected = [row['image_id'] for row in manifest]
    core.require([row['image_id'] for row in predictions] == expected, 'Development ID sequence mismatch')
    for prediction, row in zip(predictions, manifest):
        core.require(int(prediction['label']) == int(row['label']) and prediction['group_id'] == row['group_id'], 'Development label/group mismatch')
        core.require(int(prediction['prediction']) == int(float(prediction['logit']) >= 0), 'Development threshold mismatch')
        core.require(int(prediction['width']) == int(row['width']) and int(prediction['height']) == int(row['height']), 'Source dimensions changed')
    return independently_measured(predictions)


def assert_metrics(measured, recorded):
    for key, value in measured.items():
        if value is None:
            core.require(recorded[key] is None, f'Metric missingness mismatch: {key}')
        else:
            core.require(abs(value - recorded[key]) <= 1e-10, f'Independent metric mismatch: {key}')


def audit_run(experiment):
    folder = core.ROOT / 'runs' / f'RP1_{experiment}_s17'
    if not (folder / 'completed.json').exists():
        return {'experiment': experiment, 'state': 'not_completed', 'checked': False}
    completion = core.load_json(folder / 'completed.json')
    manifest = core.split_rows('dev')
    result = {'experiment': experiment, 'state': 'completed', 'checked': True, 'at': core.now(), 'evaluation_points': 0}
    evaluations = journal(folder / 'evaluation.jsonl')
    core.require([record['step'] for record in evaluations] == list(range(220, 6601, 220)), 'Evaluation schedule mismatch')
    for evaluation in evaluations:
        measured = verify_development(folder / 'evaluations' / f'step_{evaluation["step"]:06d}.csv', manifest)
        assert_metrics(measured, evaluation['metrics'])
        result['evaluation_points'] += 1
    selected = max(evaluations, key=lambda entry: (entry['metrics']['balanced_accuracy'], -entry['metrics']['bce'], -entry['step']))
    core.require(selected['step'] == completion['selected']['step'], 'Frozen checkpoint does not follow selection rule')
    for checkpoint in ('best', 'last'):
        replay = core.load_json(folder / 'replay' / f'{checkpoint}.json')
        measured = verify_development(folder / 'replay' / f'{checkpoint}_dev.csv', manifest)
        assert_metrics(measured, replay['metrics'])
        core.require(replay['checkpoint_hash'] == core.file_hash(folder / f'{checkpoint}.pt'), 'Checkpoint digest mismatch')
    result['conditions'] = {}
    for condition, entry in completion['diagnostics'].items():
        path = folder / 'diagnostics' / f'{condition}.csv'
        measured = verify_development(path, manifest)
        assert_metrics(measured, entry['metrics'])
        core.require(core.file_hash(path) == entry['csv_hash'], 'Diagnostic CSV digest mismatch')
        result['conditions'][condition] = measured
    exposures = journal(folder / 'exposures.jsonl')
    core.require([entry['step'] for entry in exposures] == list(range(1, 6601)), 'Canonical exposure journal has gaps or duplicates')
    core.require(all(entry['jpeg'] == {'0': 64, '75': 32, '85': 16, '95': 16} for entry in exposures), 'Observed JPEG quota differs from plan')
    chain = __import__('hashlib').sha256(b'RP1').hexdigest()
    for entry in exposures:
        chain = __import__('hashlib').sha256((chain + entry['batch_digest']).encode()).hexdigest()
        core.require(chain == entry['chain'], 'Exposure hash chain broken')
    result['exposure_digest'] = chain
    receipt = core.load_json(folder / 'submission/receipt.json')
    predictions = core.read_csv(folder / 'submission/predictions.csv')
    submission = core.read_csv(folder / 'submission/result.csv')
    template = core.read_csv(core.ROOT / 'data/sample_submission.csv')
    core.require(len(submission) == len(predictions) == len(template) == 1000, 'Submission row count mismatch')
    core.require(list(submission[0]) == ['image_id', 'label'], 'Official output column mismatch')
    core.require([row['image_id'] for row in submission] == [row['image_id'] for row in template] == [row['image_id'] for row in predictions], 'Submission ID sequence mismatch')
    core.require(all(int(row['label']) in (0, 1) for row in submission), 'Nonbinary submission label')
    core.require([int(row['label']) for row in submission] == [int(float(row['logit']) >= 0) for row in predictions], 'Submission threshold mismatch')
    core.require(all(int(row['label']) == -1 for row in predictions), 'Unknown test labels must remain -1')
    core.require(receipt['csv_hash'] == core.file_hash(folder / 'submission/result.csv'), 'Submission digest mismatch')
    result.update(submission_rows=1000, submission_csv_hash=receipt['csv_hash'], label_counts_diagnostic_only=dict(Counter(row['label'] for row in submission)),
                  selected_step=selected['step'], source_hashes_unchanged=core.source_hashes() == core.load_json(core.STATE / 'dependencies.json'))
    core.require(result['source_hashes_unchanged'], 'Frozen training source changed')
    core.save_json(core.STATE / 'independent_audits' / f'{experiment}.json', result)
    return result


def plot_run(experiment):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    folder = core.ROOT / 'runs' / f'RP1_{experiment}_s17'
    training = journal(folder / 'training.jsonl')
    development = journal(folder / 'evaluation.jsonl')
    if not development:
        return
    output = core.STATE / 'figures'
    output.mkdir(parents=True, exist_ok=True)
    style = {'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'svg.fonttype': 'none'}
    with plt.rc_context(style):
        figure, axes = plt.subplots(2, 2, figsize=(11, 7.6), layout='constrained')
        axes[0, 0].plot([entry['step'] for entry in training], [entry['bce'] for entry in training], color='#0072B2', label='Training: individual views')
        axes[0, 0].plot([entry['step'] for entry in development], [entry['metrics']['bce'] for entry in development], marker='o', ms=3, color='#D55E00', label='Development: image aggregate')
        axes[0, 0].set(title='Classification BCE (different aggregation)', xlabel='Optimizer updates', ylabel='BCE', ylim=(0, None))
        axes[0, 0].legend()
        for metric, label, color, marker in [('accuracy', 'Accuracy', '#0072B2', 'o'), ('auc', 'AUC', '#D55E00', 's')]:
            axes[0, 1].plot([entry['step'] for entry in development], [entry['metrics'][metric] for entry in development], color=color, marker=marker, ms=3, label=label)
        axes[0, 1].set(title='Development discrimination', xlabel='Optimizer updates', ylabel='Score', ylim=(0, 1))
        axes[0, 1].legend()
        for metric, label, color, marker in [('real_recall', 'Real recall', '#0072B2', 'o'), ('fake_recall', 'AI recall', '#D55E00', 's')]:
            axes[1, 0].plot([entry['step'] for entry in development], [entry['metrics'][metric] for entry in development], color=color, marker=marker, ms=3, label=label)
        axes[1, 0].set(title='Development class recall', xlabel='Optimizer updates', ylabel='Recall', ylim=(0, 1))
        axes[1, 0].legend()
        for metric, label, color, marker in [('global_contrast', 'Global InfoNCE', '#009E73', 'o'), ('local_global_contrast', 'Local-global InfoNCE', '#CC79A7', 's')]:
            axes[1, 1].plot([entry['step'] for entry in training], [entry[metric] for entry in training], color=color, marker=marker, ms=2, markevery=max(1, len(training) // 12), label=label)
        axes[1, 1].set(title='Raw contrastive losses (zero if unused)', xlabel='Optimizer updates', ylabel='InfoNCE', ylim=(0, None))
        axes[1, 1].legend()
        complete = (folder / 'completed.json').exists()
        figure.suptitle(f'{experiment} | seed17 | {"completed" if complete else "partial"} | development evidence, not test performance')
        figure.savefig(output / f'{experiment}_training.png', dpi=150, facecolor='white')
        figure.savefig(output / f'{experiment}_training.pdf', facecolor='white')
        plt.close(figure)
    with Image.open(output / f'{experiment}_training.png') as image:
        size = image.size
    core.save_json(output / f'{experiment}_provenance.json', {'at': core.now(), 'training_hash': core.file_hash(folder / 'training.jsonl'),
                                                            'development_hash': core.file_hash(folder / 'evaluation.jsonl'), 'output_pixels': size,
                                                            'smoothing': 'none', 'replication': 'single seed; no uncertainty intervals',
                                                            'alt_text': f'{experiment} training and development curves against optimizer updates. BCE uses individual training views and aggregated development images. All validation class metrics use dev1200. No competition score is plotted.'})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', choices=(*core.ORDER, 'all'), default='all')
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()
    results = []
    for experiment in core.ORDER if args.experiment == 'all' else (args.experiment,):
        results.append(audit_run(experiment))
        if args.plot:
            plot_run(experiment)
    completed = [entry for entry in results if entry['checked']]
    if len(completed) > 1:
        core.require(len({entry['exposure_digest'] for entry in completed}) == 1, 'Matched runs did not see identical original order and treatments')
    receipt = {'at': core.now(), 'audit_implementation_hash': core.file_hash(__file__), 'runs': results,
               'completed_runs': len(completed), 'all_four_complete': len(completed) == 4,
               'competition_scores': 'unknown; manual submission feedback required'}
    core.save_json(core.STATE / 'independent_review.json', receipt)
    print(json.dumps(receipt, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    main()

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from audit_competition_update import DATA, read_csv, require, save_json


STATE = ROOT / 'research/history_control_v1'
FOLDER = ROOT / 'runs/HC1_npr_history_s17'
CONFIG = ROOT / 'configs/history_control_v1/npr_history_s17.json'
OUTPUT = STATE / 'delivery'


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def independent_metrics(rows):
    labels = np.asarray([int(row['label']) for row in rows])
    logits = np.asarray([float(row['logit']) for row in rows])
    require(set(labels) == {0, 1} and np.isfinite(logits).all(), 'Both labels and finite logits required')
    predicted = logits >= 0
    ranks = rankdata(logits, method='average')
    positives = int((labels == 1).sum())
    negatives = len(labels) - positives
    positive_rank_sum = float(ranks[labels == 1].sum())
    result = {'accuracy': float(np.mean(predicted == labels)),
              'bce': float(np.mean(np.logaddexp(0, logits) - labels * logits)),
              'auc': (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives),
              'real_recall': float(np.mean(predicted[labels == 0] == 0)),
              'fake_recall': float(np.mean(predicted[labels == 1] == 1)), 'images': len(rows)}
    result['balanced_accuracy'] = (result['real_recall'] + result['fake_recall']) / 2
    result['worst_class_recall'] = min(result['real_recall'], result['fake_recall'])
    return result


def main():
    verification = json.loads((OUTPUT / 'verification.json').read_text(encoding='utf-8'))
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    preflight = json.loads((STATE / 'preflight.json').read_text(encoding='utf-8'))
    require(file_hash(CONFIG) == verification['configuration_sha256'] == preflight['configuration_sha256'], 'Configuration identity differs')
    for relative, expected in config['source_and_dataset_hashes'].items():
        require(file_hash(ROOT / relative) == expected, 'Frozen dependency differs: ' + relative)
    require(file_hash(FOLDER / 'last.pt') == verification['checkpoint_sha256'], 'Fixed-final weight hash differs')
    strict = verification['strict_inference_protocol']
    require(not strict['autocast'] and not strict['cuda_matmul_TF32'] and not strict['cudnn_convolution_TF32'],
            'Strict FP32 inference was not applied')
    for relative, expected in strict['sources'].items():
        require(file_hash(ROOT / relative) == expected, 'Strict inference source changed: ' + relative)
    parent_config = json.loads((ROOT / 'configs/ai_detection_20261125/npr_raw_s17.json').read_text(encoding='utf-8'))
    for relative, expected in parent_config['source_and_dataset_hashes'].items():
        require(file_hash(ROOT / relative) == expected, 'Parent frozen dependency changed: ' + relative)
    parent_logs = [json.loads(line) for line in (ROOT / 'runs/NEW1_npr_raw_s17/metrics.jsonl').read_text(encoding='utf-8').splitlines()]
    candidate_logs = [json.loads(line) for line in (FOLDER / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()]
    require(len(candidate_logs) == len(parent_logs) == 150, 'Wrong epoch budget')
    require(all(first['epoch'] == second['epoch'] and first['sample_order_sha256'] == second['sample_order_sha256']
                and first['train_images'] == second['train_images'] == 5600 for first, second in zip(parent_logs, candidate_logs)),
            'Formal original order or exposure mismatch')
    panels = json.loads((STATE / 'panels.json').read_text(encoding='utf-8'))
    manifest = read_csv(ROOT / 'splits/ai_detection_20261125/manifest.csv')
    by_id = {row['image_id']: row for row in manifest}
    require(all(by_id[identity]['split'] == 'train' for identity in panels['fit']), 'Fit diagnostic role differs')
    require(all(by_id[identity]['split'] == 'dev' for identity in panels['dev']), 'Dev diagnostic role differs')
    conditions = tuple(json.loads((STATE / 'parent_fit_diagnostic.json').read_text(encoding='utf-8'))['conditions'])
    boundaries = ('JPEG85', 'resize_075_then_JPEG85_then_restore')
    comparison = {}
    for name in ('parent_best', 'parent_last', 'HC1_final150'):
        rows = read_csv(OUTPUT / f'{name}_dev_predictions.csv')
        counts = Counter(row['condition'] for row in rows)
        require(counts == {'raw': 1200, **{condition: 256 for condition in (*conditions[1:], *boundaries)}}, 'Unexpected evaluation exposure')
        require(len({(row['image_id'], row['condition']) for row in rows}) == len(rows), 'Duplicate evaluation record')
        require(all(int(row['label']) == int(by_id[row['image_id']]['label']) and by_id[row['image_id']]['split'] == 'dev' for row in rows), 'Evaluation label/ID mismatch')
        require(all(int(row['prediction']) == int(float(row['logit']) >= 0) and abs(float(row['probability']) - expit(float(row['logit']))) < 1e-12 for row in rows), 'Prediction/probability mismatch')
        native = independent_metrics([row for row in rows if row['condition'] == 'raw'])
        saved = verification['local_comparison'][name]
        checkpoint_path = FOLDER / 'last.pt' if name == 'HC1_final150' else ROOT / 'runs/NEW1_npr_raw_s17' / ('best.pt' if name == 'parent_best' else 'last.pt')
        require(file_hash(checkpoint_path) == saved['checkpoint_sha256'], 'Compared checkpoint hash differs')
        require(all(abs(native[key] - saved['native_dev'][key]) <= 1e-10 for key in native), 'Independent native metrics differ')
        processing = {}
        for condition in (*conditions, *boundaries):
            subset = [row for row in rows if row['condition'] == condition and row['image_id'] in panels['dev']]
            require(Counter(row['label'] for row in subset) == {'0': 128, '1': 128}, 'Unbalanced matched panel')
            values = independent_metrics(subset)
            require(all(abs(values[key] - saved['processing_panel'][condition][key]) <= 1e-10 for key in values), 'Independent processing metrics differ')
            processing[condition] = values
        comparison[name] = {'native_dev': native, 'processing_panel': processing,
                            'mean_changed_history_balanced_accuracy': float(np.mean([processing[condition]['balanced_accuracy'] for condition in conditions[1:]])),
                            'minimum_changed_history_class_recall': min(processing[condition]['worst_class_recall'] for condition in conditions[1:]),
                            'boundary_mean_balanced_accuracy': float(np.mean([processing[condition]['balanced_accuracy'] for condition in boundaries]))}
    template = read_csv(DATA / 'sample_submission.csv')
    submission = ROOT / verification['submission']
    submitted = read_csv(submission)
    predictions = read_csv(OUTPUT / 'test_predictions.csv')
    require(len(submitted) == len(predictions) == 1000 and len({row['image_id'] for row in submitted}) == 1000, 'Invalid submission row count')
    require([row['image_id'] for row in submitted] == [row['image_id'] for row in template] == [row['image_id'] for row in predictions], 'Submission official order differs')
    require(all(row['label'] in {'0', '1'} and int(row['label']) == int(float(prediction['logit']) >= 0) for row, prediction in zip(submitted, predictions)), 'Submission threshold or labels differ')
    require(file_hash(submission) == verification['submission_sha256'], 'Submission identity differs')
    test_groups = defaultdict(list)
    test_lookup = {row['image_id']: row for row in predictions}
    for row in read_csv(ROOT / 'research/competition_update_20261125/test_content_lineage.csv'):
        test_groups[row['old_actual_format']].append(test_lookup[row['new_image_id']])
    grouped = {codec: {'images': len(rows), 'predicted_AI': sum(int(row['prediction']) for row in rows),
                        'mean_ai_probability': float(np.mean([float(row['probability']) for row in rows]))}
               for codec, rows in test_groups.items()}
    result = {'passed': True, 'parent_sources_and_weights_preserved': True, 'source_config_identities_verified': True,
              'formal_all150_original_orders_and_exposures_match': True, 'metrics_independently_recomputed': True,
              'final150_not_best_checkpoint_used': verification['epoch'] == 150,
              'submission_rows_order_threshold_and_hash_verified': True, 'local_comparison': comparison,
              'prediction_counts': dict(Counter(row['label'] for row in submitted)),
              'test_prediction_grouping_for_post_freeze_diagnosis_only': grouped,
              'competition_accuracy': None, 'test_labels_read_or_inferred': False,
              'prediction_proportions_used_to_select_or_tune': False,
              'training_wall_seconds': json.loads((FOLDER / 'result.json').read_text(encoding='utf-8'))['wall_seconds']}
    save_json(STATE / 'independent_review.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

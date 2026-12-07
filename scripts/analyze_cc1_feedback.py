import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'research/content_condition_v1/final'
OUT = ROOT / 'research/content_condition_v1/feedback_20261124'
SCORES = {'reference': 0.589, 'candidate': 0.599}
SCREENSHOT = Path('C:/Users/LZX/AppData/Local/Temp/codex-clipboard-35aa3b94-8db8-49c4-95d4-c95a82189326.png')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    require(not OUT.exists(), 'Feedback analysis already exists')
    summary = load_json(BASE / 'summary.json')
    require(load_json(BASE / 'independent_verification.json')['passed'], 'Independent verification incomplete')
    ids = [row['image_id'] for row in read_csv(ROOT / 'data/sample_submission.csv')]
    submissions = {}
    data = {}
    assumptions = 'These local CSV files were uploaded; screenshot scores are exact; all 1000 images are scored. No server-side file hash is available.'
    for name, score in SCORES.items():
        path = BASE / f'submission_{name}.csv'
        rows = read_csv(path)
        require(sha256(path) == summary['receipts'][name]['submission_sha256'], 'Submission hash differs')
        require([row['image_id'] for row in rows] == ids and len(set(ids)) == 1000, 'Submission ordering differs')
        require(all(row['label'] in {'0', '1'} for row in rows), 'Invalid output labels')
        submissions[name] = [int(row['label']) for row in rows]
        correct = round(score * len(rows))
        ai_predictions = sum(submissions[name])
        true_positive_numerator = correct - 500 + ai_predictions
        require(true_positive_numerator % 2 == 0, 'Score and counts are inconsistent with 500/500 balance')
        true_positive = true_positive_numerator // 2
        false_positive = ai_predictions - true_positive
        true_negative = 500 - false_positive
        false_negative = 500 - true_positive
        require(all(0 <= value <= 500 for value in (true_positive, true_negative, false_positive, false_negative)), 'Invalid conditional confusion matrix')
        local = summary['metrics_fp32'][name]['identity']
        data[name] = {'score_from_user_screenshot': score, 'submission_sha256': sha256(path),
                      'checkpoint_sha256': summary['receipts'][name]['checkpoint_sha256'],
                      'conditional_correct': correct, 'conditional_errors': 1000 - correct,
                      'development_identity': local, 'development_test_accuracy_gap_points': 100 * (local['accuracy'] - score),
                      'descriptive_predicted_ai_count': ai_predictions,
                      'conditional_aggregate_confusion_500_per_class': {'TP': true_positive, 'TN': true_negative,
                                                                     'FP': false_positive, 'FN': false_negative,
                                                                     'real_recall': true_negative / 500, 'ai_recall': true_positive / 500}}
    changed = sum(first != second for first, second in zip(submissions['reference'], submissions['candidate']))
    net = data['candidate']['conditional_correct'] - data['reference']['conditional_correct']
    require((changed + net) % 2 == 0, 'Paired scores/counts inconsistent')
    fixed = (changed + net) // 2
    regressed = (changed - net) // 2
    paired_test = {'different_predictions': changed, 'conditional_fixed': fixed, 'conditional_regressed': regressed,
                   'net_correct_change': net, 'historical_ensemble_best': 0.611,
                   'candidate_vs_historical_best_net_correct': round(1000 * (SCORES['candidate'] - 0.611)),
                   'conditional_assumptions': assumptions}
    dev_reference = {row['image_id']: row for row in read_csv(BASE / 'reference_dev_fp32.csv') if row['condition'] == 'identity'}
    dev_candidate = {row['image_id']: row for row in read_csv(BASE / 'candidate_dev_fp32.csv') if row['condition'] == 'identity'}
    require(set(dev_reference) == set(dev_candidate) and len(dev_reference) == 1200, 'Dev ID coverage differs')
    dev_changes = Counter()
    for image_id, parent in dev_reference.items():
        child = dev_candidate[image_id]
        require(parent['label'] == child['label'], 'Dev labels differ')
        parent_correct = parent['prediction'] == parent['label']
        child_correct = child['prediction'] == child['label']
        if parent['prediction'] != child['prediction']:
            dev_changes['different_predictions'] += 1
        if not parent_correct and child_correct:
            dev_changes['fixed'] += 1
        if parent_correct and not child_correct:
            dev_changes['regressed'] += 1
    treatment_summary = {}
    for name in SCORES:
        values = summary['metrics_fp32'][name]
        selection = [value['accuracy'] for condition, value in values.items() if condition != 'identity']
        treatment_summary[name] = sum(selection) / len(selection)
    content_rows = [row for row in read_csv(BASE / 'strata.csv') if row['kind'] == 'content']
    source_metadata = load_json(ROOT / 'analysis/test_distribution_20261123/statistics_summary.json')['groups']
    processing = {name: {'images': group['images'], 'actual_format': group['actual_format'], 'square_images': group['square_images'],
                         'short_edge_median': group['metrics']['short_edge']['quantiles_10_25_50_75_90'][2],
                         'additional_Q75_center_MAE_median_0_to_255': 255 * group['metrics']['Q75_center_MAE']['quantiles_10_25_50_75_90'][2]}
                  for name, group in source_metadata.items()}
    record = {'time_utc': datetime.now(timezone.utc).isoformat(), 'source': 'User-provided Kaggle submission screenshot',
              'screenshot_path': str(SCREENSHOT), 'screenshot_sha256': sha256(SCREENSHOT),
              'competition_feedback': data, 'paired_test': paired_test, 'paired_development': dict(dev_changes),
              'six_treatment_mean_accuracy_fp32': treatment_summary, 'content_strata': content_rows,
              'existing_full_dataset_metadata': processing, 'new_training': False, 'new_image_inference': False,
              'per_image_test_labels_inferred_or_saved': False, 'test_threshold_or_checkpoint_search': False,
              'aggregate_confusion_assumptions': assumptions + ' Additionally assumes the archived official 500 real / 500 AI composition.',
              'leaderboard_high_score': {'user_reported_earlier': 0.78, 'currently_reverified': False, 'other_teams_methods_and_course_compliance_unknown': True}}
    OUT.mkdir(parents=True)
    (OUT / 'feedback_analysis.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'feedback': data, 'paired_test': paired_test, 'paired_dev': dict(dev_changes),
                      'six_treatment_mean_accuracy_fp32': treatment_summary, 'metadata': processing}, ensure_ascii=False))


if __name__ == '__main__':
    main()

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


STATE = ROOT / 'research/full_image_v1'
FOLDER = ROOT / 'runs/FI1_npr_full512_history_s17'
CONFIG = ROOT / 'configs/full_image_v1/npr_full512_history_s17.json'


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def metrics(rows):
    labels = np.asarray([int(row['label']) for row in rows])
    logits = np.asarray([float(row['logit']) for row in rows])
    require(set(labels) == {0, 1} and np.isfinite(logits).all(), 'Both classes and finite logits required')
    positive = int((labels == 1).sum())
    negative = len(labels) - positive
    ranks = rankdata(logits, method='average')
    return {'accuracy': float(np.mean((logits >= 0) == labels)),
            'bce': float(np.mean(np.logaddexp(0, logits) - labels * logits)),
            'real_recall': float(np.mean(logits[labels == 0] < 0)), 'fake_recall': float(np.mean(logits[labels == 1] >= 0)),
            'auc': float((ranks[labels == 1].sum() - positive * (positive + 1) / 2) / (positive * negative)), 'images': len(rows)}


def main():
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    preflight = json.loads((STATE / 'preflight.json').read_text(encoding='utf-8'))
    verification = json.loads((STATE / 'delivery/verification.json').read_text(encoding='utf-8'))
    require(preflight['passed'] and digest(CONFIG) == preflight['configuration_sha256'] == verification['configuration_sha256'], 'Full-image configuration identity differs')
    for relative, expected in config['source_and_dataset_hashes'].items():
        require(digest(ROOT / relative) == expected, 'Frozen source/data/config differs: ' + relative)
    require(config['input_size'] == 512 and config['full_training_batch'] == config['batch_size'] == 32
            and config['normalization_batch_size'] == 32 and config['gradient_accumulation'] == 1, 'Batch/input matching differs')
    require(verification['epoch'] == 150 and not verification['TF32'] and not verification['autocast'], 'Wrong final checkpoint or inference precision')
    require(digest(FOLDER / 'last.pt') == verification['checkpoint_sha256'], 'Full-image weight identity differs')
    parent_folder = ROOT / 'runs/HC1_npr_history_s17'
    parent_log = [json.loads(line) for line in (parent_folder / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()]
    candidate_log = [json.loads(line) for line in (FOLDER / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()]
    require(len(parent_log) == len(candidate_log) == 150, 'Wrong formal epoch count')
    require(all(first['sample_order_sha256'] == second['sample_order_sha256'] and first['train_images'] == second['train_images'] == 5600
                for first, second in zip(parent_log, candidate_log)), 'Formal original order/exposure differs')
    parent_config = json.loads((parent_folder / 'config.json').read_text(encoding='utf-8'))
    for name in ('epochs', 'seed', 'batch_size', 'learning_rate', 'minimum_learning_rate', 'warmup_epochs', 'weight_decay', 'history_mixture'):
        require(config[name] == parent_config[name], 'Matched training option differs: ' + name)
    first_env = json.loads((parent_folder / 'environment.json').read_text(encoding='utf-8'))
    second_env = json.loads((FOLDER / 'environment.json').read_text(encoding='utf-8'))
    require(first_env['initial_weights_sha256'] == second_env['initial_weights_sha256'] == preflight['initialization_sha256'], 'Matched random initialization differs')
    manifest = {row['image_id']: row for row in read_csv(ROOT / 'splits/ai_detection_20261125/manifest.csv')}
    panels = json.loads((ROOT / 'research/history_control_v1/panels.json').read_text(encoding='utf-8'))['dev']
    rows = read_csv(STATE / 'delivery/FI1_final150_dev_predictions.csv')
    counts = Counter(row['condition'] for row in rows)
    require(counts['raw'] == 1200 and all(count == 256 for condition, count in counts.items() if condition != 'raw') and len(counts) == 9,
            'Full-image evaluation exposure differs')
    require(len({(row['image_id'], row['condition']) for row in rows}) == len(rows), 'Duplicate full-image evaluation record')
    require(all(manifest[row['image_id']]['split'] == 'dev' and int(row['label']) == int(manifest[row['image_id']]['label'])
                and int(row['view_count']) == 1 for row in rows), 'Evaluation ID/label/view mismatch')
    require(all(int(row['prediction']) == int(float(row['logit']) >= 0) and abs(float(row['probability']) - expit(float(row['logit']))) < 1e-12
                for row in rows), 'Evaluation prediction mismatch')
    native = metrics([row for row in rows if row['condition'] == 'raw'])
    stored = verification['local_comparison']['candidate_full512']
    require(all(abs(value - stored['native_dev'][key]) <= 1e-10 for key, value in native.items()), 'Independent native metrics differ')
    processing = {}
    for condition in counts:
        selected = [row for row in rows if row['condition'] == condition and row['image_id'] in panels]
        require(Counter(row['label'] for row in selected) == {'0': 128, '1': 128}, 'Full-image processing panel differs')
        result = metrics(selected)
        require(all(abs(value - stored['processing_panel'][condition][key]) <= 1e-10 for key, value in result.items()), 'Independent processing metrics differ')
        processing[condition] = result
    parent_verification = json.loads((ROOT / 'research/history_control_v1/delivery/verification.json').read_text(encoding='utf-8'))
    require(digest(parent_folder / 'last.pt') == parent_verification['checkpoint_sha256'], 'Frozen parent weight changed')
    template = read_csv(DATA / 'sample_submission.csv')
    submitted = read_csv(ROOT / verification['submission'])
    predicted = read_csv(STATE / 'delivery/test_predictions.csv')
    require(len(submitted) == len(predicted) == len({row['image_id'] for row in submitted}) == 1000, 'Submission count differs')
    require([row['image_id'] for row in submitted] == [row['image_id'] for row in template] == [row['image_id'] for row in predicted], 'Submission official order differs')
    require(all(row['label'] in {'0', '1'} and int(row['label']) == int(float(prediction['logit']) >= 0) and int(prediction['view_count']) == 1
                for row, prediction in zip(submitted, predicted)), 'Submission threshold or full-image view differs')
    require(digest(ROOT / verification['submission']) == verification['submission_sha256'], 'Submission hash differs')
    results = {'passed': True, 'original_orders_exposures_and_history_quotas_matched': True,
               'initialization_and_BatchNorm_batch32_matched': True, 'native512_one_view_verified': True,
               'metric_recomputation_passed': True, 'fixed_final150_and_strict_FP32_verified': True,
               'submission_rows_order_threshold_hash_verified': True, 'native_dev': native, 'processing_panel': processing,
               'prediction_counts': dict(Counter(row['label'] for row in submitted)),
               'training_wall_seconds': json.loads((FOLDER / 'result.json').read_text(encoding='utf-8'))['wall_seconds'],
               'competition_accuracy': None, 'game_kept_running_by_user_request': True}
    save_json(STATE / 'independent_review.json', results)
    print(json.dumps(results, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

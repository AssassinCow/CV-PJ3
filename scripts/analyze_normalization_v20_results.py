from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/normalization_v20_20261205'
OUTPUT = STATE / 'deep_review_20261206'
INPUTS = {}
UNSEEN = tuple('U' + str(number) for number in range(1, 7))

def read(path):
    INPUTS[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def save_table(name, rows):
    if not rows:
        return
    path = OUTPUT / (name + '.csv')
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)

def saved(name, block, role, branch='native', conditions=('A_raw',)):
    folder = STATE / 'predictions' / name / ('block%03d' % block) / role / branch
    exact = folder / (hashlib.sha256('|'.join(conditions).encode()).hexdigest()[:12] + '.csv')
    paths = [exact] if exact.exists() else sorted(folder.glob('*.csv'))
    for path in paths:
        rows = read(path)
        if role == 'test1000':
            if len(rows) != 1000 or len({row['image_id'] for row in rows}) != 1000:
                raise ValueError('Unexpected test prediction IDs: ' + str(path))
            if not np.isfinite([float(row['logit']) for row in rows]).all():
                raise ValueError('Nonfinite test scores: ' + str(path))
            return rows
        if set(conditions).issubset({row['condition'] for row in rows}):
            return [row for row in rows if row['condition'] in conditions]
    raise FileNotFoundError(str(folder) + repr(conditions))

def metrics(rows):
    labels = np.array([int(row['label']) for row in rows])
    scores = np.array([float(row['logit']) for row in rows])
    real, ai = labels == 0, labels == 1
    fpr, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    best = int(np.argmax((1 - fpr + tpr) / 2))
    return {'images': len(rows), 'AUC': roc_auc_score(labels, scores),
            'BA': ((scores[real] < 0).mean() + (scores[ai] >= 0).mean()) / 2,
            'real_recall': (scores[real] < 0).mean(), 'AI_recall': (scores[ai] >= 0).mean(),
            'AI_at_FPR5': tpr[fpr <= .05 + 1e-12].max(), 'AI_at_FPR10': tpr[fpr <= .10 + 1e-12].max(),
            'real_median_logit': np.median(scores[real]), 'AI_median_logit': np.median(scores[ai]),
            'optimistic_same_panel_oracle_BA': ((1 - fpr + tpr) / 2)[best],
            'oracle_diagnostic_only_not_deployment': True}

def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    effects = []
    for fold in ('F0', 'F1024', 'F128'):
        role = 'select600' if fold == 'F0' else 'holdout_' + fold + '_600'
        names = ['FS_' + fold, 'GN_' + fold + '_s17', 'AE_' + fold + ('_s17' if fold == 'F128' else '')]
        for name in names:
            branch = 'encoded' if name.startswith('AE_') else 'native'
            for block in (35, 40):
                values = saved(name, block, role, branch, ('A_raw',) + UNSEEN)
                for condition in ('A_raw',) + UNSEEN:
                    effects.append({'name': name, 'fold': fold, 'block': block, 'condition': condition,
                                    **metrics([row for row in values if row['condition'] == condition])})
    save_table('condition_and_lowFPR_metrics', effects)
    full_holdouts = []
    for fold in ('F1024', 'F128'):
        for name in ('FS_' + fold, 'GN_' + fold + '_s17', 'AE_' + fold + ('_s17' if fold == 'F128' else '')):
            branch = 'encoded' if name.startswith('AE_') else 'native'
            try:
                values = saved(name, 40, 'holdout_' + fold + '_854', branch, ('A_raw',) + UNSEEN)
            except FileNotFoundError:
                full_holdouts.append({'name': name, 'fold': fold, 'block': 40, 'available': False})
                continue
            for condition in ('A_raw',) + UNSEEN:
                full_holdouts.append({'name': name, 'fold': fold, 'block': 40, 'available': True, 'condition': condition,
                                      **metrics([row for row in values if row['condition'] == condition])})
    save_table('full854_supplement', full_holdouts)
    drift = []
    for name, branch in (('GN_F0_s17', 'native'), ('AE_F0', 'encoded')):
        for first, second in ((30, 31), (31, 32), (34, 35), (38, 39), (39, 40)):
            earlier = saved(name, first, 'test1000', branch)
            later = saved(name, second, 'test1000', branch)
            left = {row['image_id']: float(row['logit']) for row in earlier}
            before = np.array([left[row['image_id']] for row in later])
            after = np.array([float(row['logit']) for row in later])
            design = np.column_stack((before, np.ones(len(before))))
            slope, intercept = np.linalg.lstsq(design, after, rcond=None)[0]
            residual = after - (slope * before + intercept)
            delta = after - before
            drift.append({'name': name, 'branch': branch, 'from': first, 'to': second,
                          'AI_before': int((before >= 0).sum()), 'AI_after': int((after >= 0).sum()),
                          'flips': int(((before >= 0) != (after >= 0)).sum()),
                          'real_to_AI': int(((before < 0) & (after >= 0)).sum()),
                          'AI_to_real': int(((before >= 0) & (after < 0)).sum()),
                          'spearman': spearmanr(before, after).statistic,
                          'median_logit_delta': float(np.median(delta)), 'mean_logit_delta': float(delta.mean()),
                          'fraction_scores_increased': float((delta > 0).mean()), 'delta_sd': float(delta.std()),
                          'affine_fit_slope': float(slope), 'affine_fit_intercept': float(intercept),
                          'affine_fit_R2': float(1 - np.square(residual).sum() / np.square(after - after.mean()).sum()),
                          'test_labels_used': False, 'affine_fit_description_only': True})
    save_table('unlabeled_test_drift_description', drift)
    groups = []
    metadata = {row['image_id']: row for row in read(STATE / 'roles/select600.csv')}
    historical = [
        ('FS_F128', 'V19_F128_FS_s17'), ('AE_F128', 'V20_AE_F128_s17'),
        ('GN_F128', 'V20_GN_F128_s17'), ('GN_F1024', 'V20_GN_F1024_s17')]
    for name, folder in historical:
        branch = 'encoded' if name == 'AE_F128' else 'native'
        for block in (15, 20, 30, 35, 39, 40):
            path = ROOT / 'runs' / folder / 'select' / branch / ('block%03d.csv' % block)
            rows = read(path)
            for size in ('128x128', '256x256', '512x512', '1024x1024'):
                subset = [row for row in rows if int(row['label']) == 1 and metadata[row['image_id']]['historical_size'] == size]
                groups.append({'name': name, 'block': block, 'size': size, 'images': len(subset),
                               'recall': float(np.mean([int(row['prediction']) for row in subset]))})
    save_table('select600_AI_size_trajectories', groups)
    transfer = []
    for name, folder in historical:
        history_path = ROOT / 'runs' / folder / 'history.json'
        INPUTS[str(history_path.relative_to(ROOT))] = hashlib.sha256(history_path.read_bytes()).hexdigest()
        history = json.loads(history_path.read_text(encoding='utf-8'))
        branch = 'encoded' if name == 'AE_F128' else 'native'
        for block in (15, 20, 30, 35, 39, 40):
            item = history[block - 1]
            branch_metrics = item['branches'][branch]
            entry = {'name': name, 'block': block, 'train_BCE': item['train_BCE'], 'train_accuracy': item['train_accuracy'],
                     'select_BCE': branch_metrics['bce'], 'select_accuracy': branch_metrics['accuracy'], 'select_AUC': branch_metrics['auc']}
            if item['processing']:
                entry['select_U_AUC'] = float(np.mean([item['processing'][branch][condition]['auc'] for condition in UNSEEN]))
            transfer.append(entry)
    save_table('training_select_endpoints', transfer)
    comparison = []
    left_rows = saved('AE_F1024', 40, 'holdout_F1024_600', 'encoded', ('A_raw',) + UNSEEN)
    right_rows = saved('P00_F1024_R_E', 40, 'holdout_F1024_600', 'native', ('A_raw',) + UNSEEN)
    random = np.random.default_rng(20606)
    ids = sorted({row['image_id'] for row in left_rows}, key=lambda identity: next(int(row['label']) for row in left_rows if row['image_id'] == identity))
    if len(ids) != 600 or len(left_rows) != len(right_rows):
        raise ValueError('Unexpected paired panel dimensions')
    samples = np.stack([np.r_[random.integers(0, 300, 300), random.integers(300, 600, 300)] for repeat in range(2000)])
    distributions = []
    for condition in ('A_raw',) + UNSEEN:
        left_lookup = {row['image_id']: row for row in left_rows if row['condition'] == condition}
        right_lookup = {row['image_id']: row for row in right_rows if row['condition'] == condition}
        if set(left_lookup) != set(ids) or set(right_lookup) != set(ids):
            raise ValueError('Paired panel IDs differ')
        labels = [int(left_lookup[identity]['label']) for identity in ids]
        if labels != [0] * 300 + [1] * 300 or labels != [int(right_lookup[identity]['label']) for identity in ids]:
            raise ValueError('Paired panel labels differ')
        left = np.array([float(left_lookup[identity]['logit']) for identity in ids])
        right = np.array([float(right_lookup[identity]['logit']) for identity in ids])
        sampled = (rankdata(left[samples], axis=1)[:, 300:].sum(1) - rankdata(right[samples], axis=1)[:, 300:].sum(1)) / 90000
        row = {'condition': condition, **{'delta_' + key: metrics(list(left_lookup.values()))[key] - metrics(list(right_lookup.values()))[key] for key in ('AUC', 'BA', 'real_recall', 'AI_recall')},
               'AUC_delta_CI95': np.quantile(sampled, [.025, .975]).tolist()}
        comparison.append(row)
        if condition in UNSEEN:
            distributions.append(sampled)
    comparison.append({'condition': 'U_macro', 'delta_AUC': float(np.mean([row['delta_AUC'] for row in comparison[1:]])),
                       'delta_BA': float(np.mean([row['delta_BA'] for row in comparison[1:]])),
                       'AUC_delta_CI95': np.quantile(np.mean(distributions, axis=0), [.025, .975]).tolist()})
    save_table('AE_vs_encoded_recalibration_F1024_b40', comparison)
    result = {'completed': True, 'new_training': False, 'new_model_inference': False, 'test_threshold_fit': False,
              'candidate_selection_changed': False, 'oracle_BA': 'optimistic same-panel descriptive ceiling; never deployed',
              'source_hashes': INPUTS, 'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (OUTPUT / 'analysis_receipt.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'proxy_raw40': [row for row in effects if row['fold'] != 'F0' and row['block'] == 40 and row['condition'] == 'A_raw'],
                      'test_drift': drift, 'AE_vs_recalibration': comparison[-1]}, indent=2))

if __name__ == '__main__':
    main()


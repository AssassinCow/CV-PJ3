import hashlib
import math

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score, roc_curve

import exploration_v11_common as common


ROOT, STATE = common.ROOT, common.STATE


def partition():
    training, development = common.roles()
    membership = {}
    rows = []
    for label in (0, 1):
        chosen = sorted([row for row in development if int(row['label']) == label],
                        key=lambda row: hashlib.sha256(('V11-calibration|' + row['image_id']).encode()).hexdigest())
        for index, row in enumerate(chosen):
            role = 'calibration' if index < 300 else 'diagnostic'
            membership[row['image_id']] = role
            rows.append({**row, 'diagnostic_role': role})
    grouped = {role: {row['group_id'] for row in rows if row['diagnostic_role'] == role}
               for role in ('calibration', 'diagnostic')}
    common.require(not (grouped['calibration'] & grouped['diagnostic']), 'Calibration/diagnosis group overlap')
    common.require(not (set(membership) & {row['image_id'] for row in training}), 'Diagnostic IDs trained by B0')
    common.freeze(STATE / 'diagnosis/partition.json', {'rows': rows, 'role_sizes': {'calibration': 600, 'diagnostic': 600},
                  'history': 'Repeated development data; these parts are not untouched confirmation',
                  'models_gradient_trained_on_these_IDs': False, 'test_IDs': 0})
    return membership


def metrics(labels, logits):
    probability = 1 / (1 + np.exp(-np.clip(logits, -700, 700)))
    predicted = logits >= 0
    rates, recalls, _ = roc_curve(labels, logits)
    return {'images': len(labels), 'accuracy': float(np.mean(predicted == labels)),
            'bce': float(np.mean(np.logaddexp(0, logits) - labels * logits)),
            'auc': float(roc_auc_score(labels, logits)),
            'real_recall': float(np.mean(~predicted[labels == 0])),
            'fake_recall': float(np.mean(predicted[labels == 1])),
            'AI_recall_at_FPR05': float(np.interp(.05, rates, recalls)),
            'AI_recall_at_FPR10': float(np.interp(.10, rates, recalls)),
            'predicted_AI': int(predicted.sum()), 'mean_probability': float(probability.mean())}


def calibrate(labels, logits, affine):
    initial = np.zeros(2 if affine else 1)

    def objective(parameters):
        scale = math.exp(float(parameters[0])) if affine else 1.
        offset = float(parameters[-1])
        values = scale * logits + offset
        return float(np.mean(np.logaddexp(0, values) - labels * values) + 1e-4 * np.dot(parameters, parameters))

    bounds = [(-3, 3), (-20, 20)] if affine else [(-20, 20)]
    result = minimize(objective, initial, bounds=bounds, method='L-BFGS-B')
    common.require(bool(result.success) and np.isfinite(result.fun), 'Calibration optimization failed')
    return (math.exp(float(result.x[0])) if affine else 1.), float(result.x[-1])


def analyze(name, rows, membership, destination):
    output = []
    raw = {row['image_id']: row for row in rows if row['condition'] == 'raw'}
    common.require(rows and all(row['image_id'] in membership and int(row['label']) in (0, 1) for row in rows), 'Non-development calibration data')
    for condition in dict.fromkeys(row['condition'] for row in rows):
        selected = [row for row in rows if row['condition'] == condition]
        calibration = [row for row in selected if membership[row['image_id']] == 'calibration']
        diagnostic = [row for row in selected if membership[row['image_id']] == 'diagnostic']
        common.require(calibration and diagnostic, 'Empty calibration or diagnosis condition')
        fit_labels = np.array([int(row['label']) for row in calibration])
        fit_logits = np.array([float(row['logit']) for row in calibration])
        labels = np.array([int(row['label']) for row in diagnostic])
        logits = np.array([float(row['logit']) for row in diagnostic])
        raw_logits = np.array([float(raw[row['image_id']]['logit']) for row in diagnostic])
        original = metrics(labels, raw_logits)
        native = metrics(labels, logits)
        mean_real = float(np.mean(logits[labels == 0] - raw_logits[labels == 0]))
        mean_fake = float(np.mean(logits[labels == 1] - raw_logits[labels == 1]))
        settings = [('none', 1., 0.)]
        for mode, affine in (('bias_only', False), ('positive_affine', True)):
            scale, offset = calibrate(fit_labels, fit_logits, affine)
            settings.append((mode, scale, offset))
        for mode, scale, offset in settings:
            observed = metrics(labels, scale * logits + offset)
            common.require(abs(observed['auc'] - native['auc']) < 1e-12, 'Monotone calibration changed ranking')
            thresholds = {f'calibrated_FPR{int(rate*100):02d}_threshold': float(np.quantile(fit_logits[fit_labels == 0], 1 - rate, method='higher'))
                          for rate in (.05, .10)}
            operation = {}
            for rate in (.05, .10):
                threshold = thresholds[f'calibrated_FPR{int(rate*100):02d}_threshold']
                operation.update({f'heldout_actual_FPR{int(rate*100):02d}': float(np.mean(logits[labels == 0] > threshold)),
                                  f'heldout_AI_recall_at_cal_FPR{int(rate*100):02d}': float(np.mean(logits[labels == 1] > threshold))})
            output.append({'candidate': name, 'condition': condition, 'calibration': mode,
                           'fit_images': len(calibration), 'fit_real': int((fit_labels == 0).sum()), 'fit_AI': int(fit_labels.sum()),
                           'evaluation_real': int((labels == 0).sum()), 'evaluation_AI': int(labels.sum()),
                           'scale': scale, 'offset': offset, **observed, **operation,
                           'same_ID_raw_auc': original['auc'], 'same_ID_auc_change': native['auc'] - original['auc'],
                           'same_ID_accuracy_change': native['accuracy'] - original['accuracy'],
                           'common_logit_drift': (mean_real + mean_fake) / 2,
                           'class_separation_change': mean_fake - mean_real,
                           'calibration_accuracy_recovery': observed['accuracy'] - native['accuracy'],
                           'test_calibration_allowed': False})
    common.table(destination, output)
    return output


def prepare():
    membership = partition()
    output = []
    origins = []
    for name, path in [('B0_raw40', ROOT / 'research/evidence_v9_20261129/existing/processing/B0.csv'),
                       ('FR18', ROOT / 'research/evidence_v9_20261129/existing/processing/FR18.csv'),
                       ('S784', ROOT / 'research/evidence_v9_20261129/existing/S784/processing_predictions.csv')]:
        rows = common.read_rows(path)
        output.extend(analyze(name, rows, membership, STATE / f'diagnosis/{name}.csv'))
        origins.append({'candidate': name, 'source': str(path.relative_to(ROOT)), 'sha256': common.digest(path),
                        'rows': len(rows), 'unique_images': len({row['image_id'] for row in rows})})
    for name, path in [('B0_raw40_full', ROOT / 'runs/P68_B0_s17/dev/raw/epoch040.csv'),
                       ('FR18_full', ROOT / 'runs/AM1R1_FR_ferretnet_S_median3_native512_J0_s17/dev/epoch018.csv')]:
        rows = common.read_rows(path)
        output.extend(analyze(name, rows, membership, STATE / f'diagnosis/{name}.csv'))
        origins.append({'candidate': name, 'source': str(path.relative_to(ROOT)), 'sha256': common.digest(path),
                        'rows': len(rows), 'unique_images': len({row['image_id'] for row in rows})})
    common.table(STATE / 'diagnosis/baseline_ranking_calibration.csv', output)
    common.save(STATE / 'diagnosis/verification.json', {'passed': True, 'sources': origins,
                'fit_diagnostic_IDs_disjoint': True, 'base_model_training_IDs_disjoint': True,
                'calibration_test_data': 0, 'calibration_for_submission': False,
                'limitations': ['Repeatedly inspected development pool', 'Processed subset has only256 originals',
                               'Condition-specific labeled calibration is a diagnostic upper opportunity, not deployable target calibration',
                               'Processing transfer is not unseen-generator transfer', 'Test ranking and recall remain unknown'],
                'strict_source_holdout_training': 'not_performed_no_reliable_source_labels_or_supported_proxy_domains',
                'decision': 'Keep ranking/calibration diagnosis mandatory; do not treat attention as established cause'})
    common.event('ranking_calibration_diagnosis_completed', rows=len(output), new_detector_training_updates=0)
    return output


if __name__ == '__main__':
    prepare()

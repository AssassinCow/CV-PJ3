import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/mechanism_v8_20261129/D0'


def auc(labels, values):
    order = np.argsort(values, kind='stable')
    ranks = np.empty(len(order), dtype=np.float64)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and values[order[stop]] == values[order[start]]:
            stop += 1
        ranks[order[start:stop]] = (start + 1 + stop) / 2
        start = stop
    positive = int((labels == 1).sum())
    negative = int((labels == 0).sum())
    return float((ranks[labels == 1].sum() - positive * (positive + 1) / 2) / (positive * negative))


def save_rows(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    norm_rows, decomposition, counterfactual = [], [], []
    for source in sorted(STATE.glob('*.npz')):
        saved = np.load(source)
        labels = saved['labels']
        values = np.linalg.norm(saved['features'].astype(np.float64), axis=1)
        norm_rows.append({'state': source.stem, 'images': len(labels), 'AI_higher_norm_AUC': auc(labels, values),
                          'real_mean_norm': float(values[labels == 0].mean()), 'AI_mean_norm': float(values[labels == 1].mean())})
    for variant, kind, first, second in [('B0', 'raw', 30, 31), ('M1', 'raw', 33, 34), ('F1', 'raw', 34, 35), ('F1', 'ema', 34, 35)]:
        radius_source = STATE / f'{variant}_{kind}_block{first:03d}_fit.npz'
        reference_features = np.load(radius_source)['features'].astype(np.float64)
        fixed_radius = float(np.linalg.norm(reference_features, axis=1).mean())
        for role in ('fit', 'dev'):
            saved = [np.load(STATE / f'{variant}_{kind}_block{block:03d}_{role}.npz') for block in (first, second)]
            amplitudes, cosines = [], []
            for block, snapshot in zip((first, second), saved):
                features = snapshot['features'].astype(np.float64)
                weights = snapshot['weight'].astype(np.float64)
                amplitude = np.linalg.norm(features, axis=1) * np.linalg.norm(weights)
                amplitudes.append(amplitude)
                cosines.append((features @ weights) / np.maximum(amplitude, 1e-12))
                original_logits = snapshot['logits'].astype(np.float64)
                original_predictions = original_logits >= 0
                normalized_logits = (features @ weights) * fixed_radius / np.maximum(np.linalg.norm(features, axis=1), 1e-6) + float(snapshot['bias'])
                normalized_predictions = normalized_logits >= 0
                labels = snapshot['labels']
                counterfactual.append({'variant': variant, 'kind': kind, 'role': role, 'block': block,
                                       'fixed_radius': fixed_radius, 'radius_source': radius_source.name,
                                       'images': len(labels), 'changed_predictions': int((original_predictions != normalized_predictions).sum()),
                                       'original_accuracy': float((original_predictions == labels).mean()),
                                       'normalized_accuracy': float((normalized_predictions == labels).mean()),
                                       'original_AUC': auc(labels, original_logits), 'normalized_AUC': auc(labels, normalized_logits),
                                       'maximum_abs_bias': float(np.max(np.abs(snapshot['bias']))),
                                       'original_mean_logit': float(original_logits.mean()),
                                       'normalized_mean_logit': float(normalized_logits.mean())})
            magnitude = (cosines[0] + cosines[1]) * (amplitudes[1] - amplitudes[0]) / 2
            angle = (amplitudes[0] + amplitudes[1]) * (cosines[1] - cosines[0]) / 2
            bias = float(saved[1]['bias'] - saved[0]['bias'])
            delta = saved[1]['logits'] - saved[0]['logits']
            maximum = float(np.max(np.abs(magnitude + angle + bias - delta)))
            if maximum > 1e-4:
                raise ValueError('Magnitude/direction decomposition identity failed')
            labels = saved[0]['labels']
            decomposition.append({'variant': variant, 'kind': kind, 'role': role, 'first_block': first, 'second_block': second,
                                  'mean_logit_change': float(delta.mean()), 'mean_bias_change': bias,
                                  'mean_magnitude_term': float(magnitude.mean()), 'mean_angle_term': float(angle.mean()),
                                  'magnitude_real_mean': float(magnitude[labels == 0].mean()),
                                  'magnitude_AI_mean': float(magnitude[labels == 1].mean()),
                                  'angle_real_mean': float(angle[labels == 0].mean()),
                                  'angle_AI_mean': float(angle[labels == 1].mean()), 'maximum_reconstruction_error': maximum})
    save_rows(STATE / 'norm_only_probe.csv', norm_rows)
    save_rows(STATE / 'magnitude_direction_decomposition.csv', decomposition)
    save_rows(STATE / 'frozen_feature_normalization_counterfactual.csv', counterfactual)
    receipt = {'passed': True, 'new_training_updates': 0, 'new_inference': 0,
               'reuses_saved_fit_and_dev_features_only': True, 'test_features_used': False,
               'positive_norm_orientation_is_not_selected_using_dev': True,
               'counterfactual_radius_uses_first_fit_state_only': True,
               'counterfactual_states': len(counterfactual),
               'counterfactual_changed_predictions': sum(row['changed_predictions'] for row in counterfactual),
               'symmetric_algebra_is_not_unique_causal_attribution': True,
               'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (STATE / 'norm_probe_verification.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()

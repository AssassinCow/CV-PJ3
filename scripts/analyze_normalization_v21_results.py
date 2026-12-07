import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/normalization_v21_20261206'
OUTPUT = STATE / 'deep_review_20261206'
INPUTS = {}
UNSEEN = tuple('U' + str(number) for number in range(1, 7))

def read(relative):
    path = STATE / relative
    INPUTS[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return pd.read_csv(path)

def save(name, rows):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    frame.to_csv(OUTPUT / (name + '.csv'), index=False, encoding='utf-8-sig')

def predictions(name, block, role, conditions=('A_raw',) + UNSEEN):
    folder = Path('predictions') / name / ('block%03d' % block) / role / 'native'
    token = hashlib.sha256('|'.join(conditions).encode()).hexdigest()[:12]
    exact = folder / (token + '.csv')
    paths = [exact] if (STATE / exact).exists() else [path.relative_to(STATE) for path in (STATE / folder).glob('*.csv')]
    for path in paths:
        frame = read(path)
        if set(conditions) <= set(frame.condition):
            selected = frame[frame.condition.isin(conditions)].copy()
            if selected.duplicated(['image_id', 'condition']).any() or not np.isfinite(selected.logit).all():
                raise ValueError('Invalid prediction rows: ' + str(path))
            return selected
    raise FileNotFoundError(str(folder) + str(conditions))

def metrics(frame, score='logit'):
    labels, values = frame.label.to_numpy(), frame[score].to_numpy()
    real, ai = labels == 0, labels == 1
    if set(labels) != {0, 1}:
        raise ValueError('Labeled diagnostics require both classes')
    false_positive, true_positive, unused = roc_curve(labels, values, drop_intermediate=False)
    return {'AUC': roc_auc_score(labels, values), 'BA': ((values[real] < 0).mean() + (values[ai] >= 0).mean()) / 2,
            'real_recall': (values[real] < 0).mean(), 'AI_recall': (values[ai] >= 0).mean(),
            'AI_at_FPR5': true_positive[false_positive <= .05 + 1e-12].max(),
            'AI_at_FPR10': true_positive[false_positive <= .1 + 1e-12].max(),
            'real_logit_median': np.median(values[real]), 'AI_logit_median': np.median(values[ai]),
            'real_images': int(real.sum()), 'AI_images': int(ai.sum())}

def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    comparison = []
    for fold in ('F0', 'F1024', 'F128'):
        role = 'select600' if fold == 'F0' else 'holdout_' + fold + '_600'
        names = ['FS_' + fold, 'GN_' + fold, 'SN_' + fold + '_s17', 'GNE_' + fold + '_s17']
        if fold != 'F0':
            names.append('GNR_' + fold + '_s17')
        if fold == 'F128':
            names.extend(('FS_F128_s29', 'GNE_F128_s29'))
        if fold in ('F0', 'F128'):
            names.append('TC_GNE_' + fold + '_s17')
        if fold == 'F128':
            names.append('TC_SN_F128_s17')
        for name in names:
            blocks = (40,) if name.startswith('TC_') else (35, 40)
            for block in blocks:
                frame = predictions(name, block, role)
                per_condition = []
                for condition in ('A_raw',) + UNSEEN:
                    record = {'name': name, 'fold': fold, 'role': role, 'block': block, 'condition': condition,
                              **metrics(frame[frame.condition == condition])}
                    comparison.append(record)
                    per_condition.append(record)
                comparison.append({'name': name, 'fold': fold, 'role': role, 'block': block, 'condition': 'U_macro',
                                   **{key: np.mean([row[key] for row in per_condition[1:]]) for key in metrics(frame[frame.condition == 'A_raw'])}})
    save('same_panel_lowFPR_and_class_scores', comparison)
    source = read('synthesis/unified_comparison.csv')
    seed = source[source.name.isin(['GNE_F128_s17', 'GNE_F128_s29', 'FS_F128_s29'])].copy()
    baseline = pd.DataFrame([row for row in comparison if row['name'] == 'FS_F128' and row['condition'] == 'U_macro'])
    seed_rows = []
    for name in ('FS_F128', 'GNE_F128_s17', 'FS_F128_s29', 'GNE_F128_s29'):
        records = [row for row in comparison if row['name'] == name and row['condition'] == 'U_macro']
        seed_rows.append({'name': name, 'mean35_40_U_AUC': np.mean([row['AUC'] for row in records]),
                          'mean35_40_U_BA': np.mean([row['BA'] for row in records]),
                          'U_AUC_block35': records[0]['AUC'], 'U_AUC_block40': records[1]['AUC']})
    save('seed_level_absolute_results', seed_rows)
    tail = read('synthesis/tail_paired_changes.csv')
    totals = tail.groupby(['paired_tail', 'name'])[['flips', 'corrected', 'damaged']].sum().reset_index()
    totals['unit'] = 'transition events; an original image may appear repeatedly'
    save('labeled_tail_transition_totals', totals)
    test = read('synthesis/test_distribution.csv')
    test_tail = test[(test.name.isin(['GNE_F0_s17', 'TC_GNE_F0_s17'])) & (test.block >= 36)]
    test_summary = test_tail.groupby('name').agg(total_flip_events=('flips', 'sum'), median_adjacent_spearman=('spearman', 'median'),
                                                median_absolute_logit_drift=('median_logit_change', lambda values: values.abs().median())).reset_index()
    test_summary['labels_used'] = False
    save('unlabeled_test_tail_transition_totals', test_summary)
    epsilon = read('diagnostics/GN_F128_epsilon_probe.csv')
    epsilon_rows = []
    for (gain, module, label), group in epsilon.groupby(['gain', 'module', 'label']):
        epsilon_rows.append({'gain': gain, 'module': module, 'label': label, 'images': len(group),
                             **{key + '_mean': group[key].mean() for key in ('mean_group_variance', 'epsilon_share_mean', 'group_fraction_variance_below_epsilon')},
                             'epsilon_share_per_image_median': group.epsilon_share_mean.median(),
                             'first_layer_equivalent_epsilon': 1e-5 / gain ** 2 if module == 'cbr1.1' else np.nan})
    save('GN_epsilon_by_layer_class_gain', epsilon_rows)
    components = read('diagnostics/energy_components.csv')
    component_rows = []
    for (name, condition), group in components.groupby(['name', 'condition']):
        final, base = metrics(group), metrics(group, 'jointly_trained_base_logit')
        component_rows.append({'name': name, 'condition': condition, 'energy_delta_AUC': roc_auc_score(group.label, group.energy_delta),
                               'combined_AUC': final['AUC'], 'base_AUC': base['AUC'], 'combined_BA': final['BA'], 'base_BA': base['BA'],
                               'energy_mean': group.energy_delta.mean(), 'energy_std': group.energy_delta.std(ddof=0),
                               'delta_median_real': group[group.label == 0].energy_delta.median(),
                               'delta_median_AI': group[group.label == 1].energy_delta.median(),
                               'jointly_trained_not_independent_GN': True})
    save('energy_readout_role', component_rows)
    gains = read('diagnostics/gain_predictions.csv')
    gain_rows = []
    random = np.random.default_rng(21006)
    samples = np.stack([np.r_[random.integers(0, 128, 128), random.integers(128, 256, 128)] for repeat in range(2000)])
    for name in ('FS_F1024', 'GN_F1024', 'FS_F128', 'GN_F128'):
        for block in (35, 40):
            selected = gains[(gains.name == name) & (gains.block == block)]
            reference = selected[selected.gain == 1].sort_values(['label', 'image_id']).reset_index(drop=True)
            for gain in (.25, .5, 1., 2., 4.):
                candidate = selected[selected.gain == gain].sort_values(['label', 'image_id']).reset_index(drop=True)
                if len(candidate) != 256 or candidate.image_id.tolist() != reference.image_id.tolist() or candidate.label.tolist() != [0] * 128 + [1] * 128:
                    raise ValueError('Unmatched registered gain probe')
                values = candidate.logit.to_numpy()
                before = reference.logit.to_numpy()
                differences = (rankdata(values[samples], axis=1)[:, 128:].sum(1) - rankdata(before[samples], axis=1)[:, 128:].sum(1)) / 16384
                gain_rows.append({'name': name, 'block': block, 'gain': gain, **metrics(candidate),
                                  'delta_AUC_gain1': roc_auc_score(candidate.label, values) - roc_auc_score(reference.label, before),
                                  'delta_AUC_CI95_low': np.quantile(differences, .025), 'delta_AUC_CI95_high': np.quantile(differences, .975),
                                  'same_explored_probe_not_external_confirmation': True,
                                  'first_GN_equivalent_epsilon': 1e-5 / gain ** 2 if name.startswith('GN_') else np.nan})
    save('registered_gain_probe_recomputed', gain_rows)
    roles = {name: read('roles/' + name + '.csv') for name in ('holdout_F1024_600', 'holdout_F128_600')}
    shared_real = set(roles['holdout_F1024_600'].query('label==0').image_id) & set(roles['holdout_F128_600'].query('label==0').image_id)
    receipt = {'completed': True, 'new_training': False, 'new_model_inference': False, 'test_labels_used': False,
               'test_threshold_fit': False, 'candidate_changes': False, 'source_hashes': INPUTS,
               'shared_real_controls_between_proxy_folds': len(shared_real),
               'GN_gain_epsilon_equivalence': 'positive gain after residual, bias-free first conv: GN_eps(a*z)=GN_(eps/a^2)(z) in exact arithmetic; no new epsilon model evaluated',
               'bootstrap_unit': 'paired original ID, stratified by class; conditional on trained model and explored probe',
               'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (OUTPUT / 'analysis_receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'seed_results': seed_rows, 'test_tail': test_summary.to_dict('records'), 'shared_real_controls': len(shared_real)}, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()

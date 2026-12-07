from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, roc_curve


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/history_control_v22_20261206'
OUTPUT = STATE / 'synthesis/posthoc_review_20261207'
CORE = ('P2_PRE384', 'P3_MID384', 'P4_MID448', 'P5_MID384_Q85')
UNSEEN = tuple('U' + str(index) for index in range(1, 7))
RUNS = ('V22_M_OLD_s17', 'V22_M_TC_s17', 'V22_M_OLD_s29', 'V22_M_TC_s29', 'V22_NR_s17', 'V22_GE_s17')
CONDITIONS = ('P0_RAW',) + CORE + ('P1_J75', 'V17_R_mid', 'V17_C_mid') + UNSEEN
INPUT_HASHES = {}
FRAMES = {}


def source(path):
    path = Path(path)
    if str(path.relative_to(ROOT)) not in INPUT_HASHES:
        INPUT_HASHES[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def load(path):
    return json.loads(source(path).read_text(encoding='utf-8-sig'))


def write_json(name, value):
    (OUTPUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def frame(run, block, role='select600'):
    key = (run, block, role)
    if key not in FRAMES:
        folder = ROOT / 'runs' / run
        path = folder / 'predictions' / role / f'block{block:03d}.csv'
        if not path.exists():
            config = load(folder / 'config.json')
            assert config.get('parent') and block <= 35
            return frame(config['parent'], block, role)
        FRAMES[key] = pd.read_csv(source(path))
    return FRAMES[key]


def stats(values):
    labels = values.label.to_numpy(dtype=int)
    scores = values.logit.to_numpy(dtype=float)
    assert set(labels) == {0, 1}
    real, generated = labels == 0, labels == 1
    predictions = scores >= 0
    real_recall = float((~predictions[real]).mean())
    ai_recall = float(predictions[generated].mean())
    loss = np.logaddexp(0, scores) - labels * scores
    result = {'images': len(values), 'BA': (real_recall + ai_recall) / 2,
              'AUC': float(roc_auc_score(labels, scores)), 'BCE': float(loss.mean()),
              'real_recall': real_recall, 'AI_recall': ai_recall,
              'TP': int(predictions[generated].sum()), 'FP': int(predictions[real].sum()),
              'TN': int((~predictions[real]).sum()), 'FN': int((~predictions[generated]).sum()),
              'real_BCE': float(loss[real].mean()), 'AI_BCE': float(loss[generated].mean())}
    fpr, tpr, unused = roc_curve(labels, scores, drop_intermediate=False)
    for maximum in (.05, .10):
        result['AI_at_FPR' + str(round(100 * maximum))] = float(tpr[fpr <= maximum + 1e-12].max())
    for label, selected in (('real', real), ('AI', generated)):
        for quantile, value in zip(('p10', 'median', 'p90'), np.quantile(scores[selected], (.1, .5, .9))):
            result[label + '_logit_' + quantile] = float(value)
    return result


def paired(candidate, parent, block, condition, role='select600'):
    current = frame(candidate, block, role)
    reference = frame(parent, block, role)
    current = current[current.condition.eq(condition)].set_index('image_id')
    reference = reference[reference.condition.eq(condition)].set_index('image_id')
    assert set(current.index) == set(reference.index)
    current = current.loc[reference.index]
    assert np.array_equal(current.label, reference.label)
    labels = reference.label.to_numpy(dtype=int)
    new_scores = current.logit.to_numpy(dtype=float)
    old_scores = reference.logit.to_numpy(dtype=float)
    old_predictions, new_predictions = old_scores >= 0, new_scores >= 0
    result = {'candidate': candidate, 'parent': parent, 'role': role, 'block': block, 'condition': condition,
              'spearman': float(spearmanr(new_scores, old_scores).statistic),
              'median_logit_change': float(np.median(new_scores - old_scores)),
              'median_absolute_logit_change': float(np.median(np.abs(new_scores - old_scores))),
              'real_to_AI': int((~old_predictions & new_predictions).sum()),
              'AI_to_real': int((old_predictions & ~new_predictions).sum()),
              'images': len(current)}
    median_shift = np.median(new_scores - old_scores)
    shift_predictions = old_scores + median_shift >= 0
    result['median_shift_only_prediction_agreement'] = float((shift_predictions == new_predictions).mean())
    result['median_abs_change_after_removing_median_shift'] = float(np.median(np.abs(new_scores - old_scores - median_shift)))
    if set(labels) == {0, 1}:
        old_correct, new_correct = old_predictions == labels, new_predictions == labels
        for label, mask in (('real', labels == 0), ('AI', labels == 1)):
            result[label + '_rescued'] = int((mask & ~old_correct & new_correct).sum())
            result[label + '_new_errors'] = int((mask & old_correct & ~new_correct).sum())
            result[label + '_median_logit_change'] = float(np.median((new_scores - old_scores)[mask]))
        result['rescued'] = int((~old_correct & new_correct).sum())
        result['new_errors'] = int((old_correct & ~new_correct).sum())
    else:
        assert set(labels) == {-1}
        result['unlabeled_correctness_unknown'] = True
    return result


def stability(run, role):
    frames = []
    ids = None
    for block in range(35, 41):
        selected = frame(run, block, role)
        selected = selected[selected.condition.eq('P0_RAW')].set_index('image_id')
        if ids is None:
            ids = selected.index
        frames.append(selected.loc[ids].logit.to_numpy(dtype=float))
    scores = np.array(frames)
    changes = (scores[1:] >= 0) != (scores[:-1] >= 0)
    result = {'name': run, 'role': role, 'images': len(ids),
              'events': int(changes.sum()), 'distinct': int(changes.any(0).sum()),
              'repeat_events': int(changes.sum() - changes.any(0).sum()),
              'last_flips': int(changes[-1].sum()),
              'median_abs_adjacent_drift': float(np.median(np.abs(np.diff(scores, axis=0)))),
              'predicted_AI_min': int((scores >= 0).sum(1).min()),
              'predicted_AI_max': int((scores >= 0).sum(1).max())}
    if role == 'select600':
        labels = selected.loc[ids].label.to_numpy()
        ba = ((scores >= 0) == labels).mean(1)
        result.update(BA_min=float(ba.min()), BA_max=float(ba.max()), mean_BA=float(ba.mean()))
    return result


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    assert load(STATE / 'completion.json')['completed']
    results = []
    for run in RUNS:
        for block in (35, 40):
            values = frame(run, block)
            selected = []
            for condition in CONDITIONS:
                subset = values[values.condition.eq(condition)]
                if subset.empty:
                    continue
                item = {'name': run, 'block': block, 'condition': condition, **stats(subset)}
                results.append(item)
                selected.append(item)
            for name, conditions in (('P_core', CORE), ('U_macro', UNSEEN)):
                members = [item for item in selected if item['condition'] in conditions]
                assert len(members) == len(conditions)
                fields = ('BA', 'AUC', 'BCE', 'real_recall', 'AI_recall', 'AI_at_FPR5', 'AI_at_FPR10',
                          'real_BCE', 'AI_BCE', 'real_logit_median', 'AI_logit_median')
                results.append({'name': run, 'block': block, 'condition': name, 'images': 600,
                                **{key: float(np.mean([item[key] for item in members])) for key in fields}})
    endpoints = pd.DataFrame(results)
    endpoints.to_csv(OUTPUT / 'condition_class_endpoints.csv', index=False, encoding='utf-8-sig')
    pairs = (('V22_M_TC_s17', 'V22_M_OLD_s17'), ('V22_M_TC_s29', 'V22_M_OLD_s29'),
             ('V22_NR_s17', 'V22_M_OLD_s17'), ('V22_GE_s17', 'V22_M_OLD_s17'),
             ('V22_M_OLD_s29', 'V22_M_OLD_s17'))
    corrections = []
    for candidate, parent in pairs:
        for block in (35, 40):
            for condition in CONDITIONS:
                corrections.append(paired(candidate, parent, block, condition))
        corrections.append(paired(candidate, parent, 40, 'P0_RAW', 'test1000'))
    pd.DataFrame(corrections).to_csv(OUTPUT / 'paired_changes_and_score_shift.csv', index=False, encoding='utf-8-sig')
    temporal = []
    for run in RUNS:
        history = load(ROOT / 'runs' / run / 'history.json')
        recent = [item for item in history if item['block'] >= 31]
        all_scores = [item['selection']['balanced_accuracy'] for item in recent]
        bces = [item['selection']['bce'] for item in recent]
        temporal.append({'name': run, 'raw_BA_mean31_40': float(np.mean(all_scores)),
                         'raw_BA_min31_40': min(all_scores), 'raw_BA_max31_40': max(all_scores),
                         'raw_BCE_mean31_40': float(np.mean(bces)),
                         'raw_BA_block35': history[34]['selection']['balanced_accuracy'],
                         'raw_BA_block40': history[39]['selection']['balanced_accuracy'],
                         'seed_and_block_reselection_performed': False})
    pd.DataFrame(temporal).to_csv(OUTPUT / 'late_block_development_sensitivity.csv', index=False, encoding='utf-8-sig')
    stability_rows = [stability(run, role) for run in RUNS for role in ('select600', 'test1000')]
    pd.DataFrame(stability_rows).to_csv(OUTPUT / 'full_tail_stability_labeled_and_unlabeled.csv', index=False, encoding='utf-8-sig')
    cal_rows = []
    for run in ('V22_M_OLD_s17', 'V22_GE_s17'):
        for condition in CONDITIONS:
            values = frame(run, 40, 'cal600')
            cal_rows.append({'name': run, 'block': 40, 'role': 'cal600', 'condition': condition,
                             **stats(values[values.condition.eq(condition)])})
    pd.DataFrame(cal_rows).to_csv(OUTPUT / 'delayed_development_class_endpoints.csv', index=False, encoding='utf-8-sig')
    print('ENDPOINTS_B40')
    print(endpoints[endpoints.block.eq(40) & endpoints.condition.isin(('P0_RAW', 'P_core', 'U_macro', 'V17_R_mid'))][
        ['name', 'condition', 'BA', 'AUC', 'real_recall', 'AI_recall', 'AI_at_FPR10', 'BCE']].to_string(index=False))
    print('PAIR_CHANGES_B40')
    print(pd.DataFrame(corrections)[lambda values: values.block.eq(40) & values.condition.isin(('P0_RAW', 'V17_R_mid'))][
        ['candidate', 'parent', 'role', 'condition', 'spearman', 'median_logit_change', 'median_shift_only_prediction_agreement',
         'real_rescued', 'real_new_errors', 'AI_rescued', 'AI_new_errors']].to_string(index=False))
    print('TAIL_STABILITY')
    print(pd.DataFrame(stability_rows).to_string(index=False))
    write_json('analysis_audit.json', {'completed': True, 'scope': 'posthoc descriptive analysis of saved predictions',
                                      'training_updates': 0, 'model_inference': False, 'threshold_fit': False,
                                      'candidate_or_submission_changed': False, 'test_labels_used': False,
                                      'input_hashes': INPUT_HASHES,
                                      'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})


if __name__ == '__main__':
    main()

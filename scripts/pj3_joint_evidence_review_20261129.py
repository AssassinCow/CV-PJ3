import csv
import hashlib
import json
from pathlib import Path

from competition_candidate_b0_fr18 import ROOT, INPUTS, metrics, numeric, read, save_json, save_rows


OUTPUT = ROOT / 'research/competition_feedback_20261129/joint_evidence_analysis'
EXTRA = {
    'M1_dev': 'runs/P68_M1_s17/dev/raw/epoch040.csv',
    'M1_test': 'runs/P68_M1_s17/test/raw/epoch040.csv',
    'AN68_dev': 'runs/V8_AN68_s17/dev/raw/epoch040.csv',
    'AN68_test': 'runs/V8_AN68_s17/test/raw/epoch040.csv',
    'newFusion_dev': 'research/competition_feedback_20261129/B0_40_FR18_equal_probability/dev_predictions.csv',
    'newFusion_test': 'research/competition_feedback_20261129/B0_40_FR18_equal_probability/test_predictions.csv',
}


def extra(name):
    with (ROOT / EXTRA[name]).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def pair_summary(first, second, role, first_name, second_name, fused=None):
    if set(first) != set(second) or (fused is not None and set(first) != set(fused)):
        raise ValueError('Pair identity mismatch')
    identities = list(first)
    if any(first[identity]['label'] != second[identity]['label'] for identity in identities):
        raise ValueError('Pair label mismatch')
    if role == 'test' and any(first[identity]['label'] != -1 for identity in identities):
        raise ValueError('Test labels must remain unavailable')
    disagreement = [identity for identity in identities if first[identity]['prediction'] != second[identity]['prediction']]
    result = {'role': role, 'first': first_name, 'second': second_name, 'images': len(identities),
              'prediction_agreements': len(identities) - len(disagreement), 'prediction_disagreements': len(disagreement)}
    if fused is not None:
        result['fusion_follows_first_on_disagreement'] = sum(fused[identity]['prediction'] == first[identity]['prediction'] for identity in disagreement)
        result['fusion_follows_second_on_disagreement'] = len(disagreement) - result['fusion_follows_first_on_disagreement']
        result['fusion_changes_first_real_to_AI'] = sum(first[identity]['prediction'] == 0 and fused[identity]['prediction'] == 1 for identity in disagreement)
        result['fusion_changes_first_AI_to_real'] = sum(first[identity]['prediction'] == 1 and fused[identity]['prediction'] == 0 for identity in disagreement)
        if any(fused[identity]['prediction'] != first[identity]['prediction'] for identity in identities if identity not in disagreement):
            raise ValueError('Fusion changes an agreed decision')
    if role == 'dev':
        first_errors = {identity for identity in identities if first[identity]['prediction'] != first[identity]['label']}
        second_errors = {identity for identity in identities if second[identity]['prediction'] != second[identity]['label']}
        result.update({'first_errors': len(first_errors), 'second_errors': len(second_errors),
                       'both_wrong': len(first_errors & second_errors), 'first_only_correct': len(second_errors - first_errors),
                       'second_only_correct': len(first_errors - second_errors),
                       'both_correct': len(identities) - len(first_errors | second_errors),
                       'oracle_accuracy_dev_only': 1 - len(first_errors & second_errors) / len(identities)})
        if fused is not None:
            fused_errors = {identity for identity in identities if fused[identity]['prediction'] != fused[identity]['label']}
            result.update({'fusion_errors': len(fused_errors), 'corrected_first_dev_errors': len(first_errors - fused_errors),
                           'introduced_first_dev_errors': len(fused_errors - first_errors),
                           'corrected_second_dev_errors': len(second_errors - fused_errors),
                           'introduced_second_dev_errors': len(fused_errors - second_errors)})
    return result


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summaries, pair_rows, algebra_checks = [], [], []
    for role in ('dev', 'test'):
        inputs = {name: numeric(read(f'{name}_{role}')) for name in ('B0', 'FR', 'GJ', 'F0')}
        inputs.update({name: numeric(extra(f'{name}_{role}')) for name in ('M1', 'AN68', 'newFusion')})
        if any(set(rows) != set(inputs['B0']) for rows in inputs.values()):
            raise ValueError('Shared evaluation identities differ')
        for name, values in inputs.items():
            rows = list(values.values())
            summaries.append({'role': role, 'model': name, 'images': len(rows),
                              'predicted_real': sum(row['prediction'] == 0 for row in rows),
                              'predicted_AI': sum(row['prediction'] for row in rows),
                              **(metrics(rows) if role == 'dev' else {'accuracy': None, 'bce': None, 'real_recall': None, 'AI_recall': None, 'auc': None})})
        pair_rows.append(pair_summary(inputs['B0'], inputs['FR'], role, 'B0', 'FR18', inputs['newFusion']))
        pair_rows.append(pair_summary(inputs['GJ'], inputs['FR'], role, 'GJ34', 'FR18', inputs['F0']))
        pair_rows.append(pair_summary(inputs['B0'], inputs['M1'], role, 'B0', 'M1'))
        pair_rows.append(pair_summary(inputs['B0'], inputs['AN68'], role, 'B0', 'AN68'))
        for name, fusion_name in (('B0', 'newFusion'), ('GJ', 'F0')):
            first_logits = {row['image_id']: float(row['logit']) for row in read(f'{name}_{role}')}
            second_logits = {row['image_id']: float(row['logit']) for row in read(f'FR_{role}')}
            algebra_checks.append({'role': role, 'first': name, 'second': 'FR18',
                                   'images': len(first_logits),
                                   'probability_vs_logit_mean_decision_differences': sum(int(first_logits[identity] + second_logits[identity] >= 0)
                                                                                      != inputs[fusion_name][identity]['prediction'] for identity in first_logits)})
    save_rows(OUTPUT / 'model_summary.csv', summaries)
    fields = list(dict.fromkeys(key for row in pair_rows for key in row))
    save_rows(OUTPUT / 'pair_summary.csv', [{key: row.get(key) for key in fields} for row in pair_rows])
    result = {'passed': True, 'pair_summaries': pair_rows, 'two_classifier_equal_weight_algebra_checks': algebra_checks,
              'reported_competition_scores': {'GJ34': .759, 'B0': .766, 'FR18': .729, 'M1': .729, 'AN68': .761, 'F0': .776, 'newFusion': .784},
              'dev_labels_only_used_for_error_analysis': True, 'test_labels_inferred': False,
              'test_scores_not_used_to_reconstruct_labels': True, 'new_training_updates': 0,
              'new_model_forward_passes': 0, 'new_submissions': 0,
              'oracle_is_development_diagnostic_not_attainable_estimate': True,
              'source_hashes': {name: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
                                for name, path in {**INPUTS, **EXTRA}.items()},
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    save_json(OUTPUT / 'verification.json', result)
    print(json.dumps({'passed': True, 'pairs': pair_rows}, ensure_ascii=False))


if __name__ == '__main__':
    main()

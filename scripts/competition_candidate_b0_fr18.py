import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'research/competition_feedback_20261129/B0_40_FR18_equal_probability'
INPUTS = {
    'B0_dev': 'runs/P68_B0_s17/dev/raw/epoch040.csv',
    'B0_test': 'runs/P68_B0_s17/test/raw/epoch040.csv',
    'B0_checkpoint': 'runs/P68_B0_s17/checkpoints/raw/epoch040.pt',
    'B0_receipt': 'runs/P68_B0_s17/verification/raw/epoch040.json',
    'FR_dev': 'runs/AM1R1_FR_ferretnet_S_median3_native512_J0_s17/dev/epoch018.csv',
    'FR_test': 'research/architecture_methods_v1_20261126/test_distribution_all_epochs/FR/epoch018/test_predictions.csv',
    'FR_checkpoint': 'runs/AM1R1_FR_ferretnet_S_median3_native512_J0_s17/checkpoints/epoch018.pt',
    'FR_receipt': 'research/architecture_methods_v1_20261126/test_distribution_all_epochs/FR/epoch018/verification.json',
    'GJ_dev': 'runs/NX3R1_GJ_nprGN32_native512_J0_micro8_s17/dev/epoch034.csv',
    'GJ_test': 'research/next_round_v3_20261126/delivery/GJ/all_epochs/epoch034/test_predictions.csv',
    'GJ_receipt': 'research/next_round_v3_20261126/delivery/GJ/all_epochs/epoch034/verification.json',
    'F0_dev': 'research/optimization_v4_20261127/F0/development_predictions.csv',
    'F0_test': 'research/optimization_v4_20261127/F0/test_predictions.csv',
    'F0_submission': 'research/optimization_v4_20261127/F0/submission_F0_GJ34_FR18_equal_probability.csv',
    'template': 'data/versions/ai_detection_20261125/sample_submission.csv',
    'new_feedback': 'research/competition_feedback_20261129/reported_scores.csv',
    'old_feedback': 'research/competition_feedback_20261127/reported_scores.csv',
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name):
    with (ROOT / INPUTS[name]).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def save_rows(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def numeric(rows):
    result = {}
    for row in rows:
        identity = row['image_id']
        probability = float(row['probability'])
        require(identity not in result and math.isfinite(probability) and 0 <= probability <= 1, 'Invalid probability or duplicate ID')
        require(row['condition'] == 'raw' and int(row['prediction']) == int(probability >= 0.5), 'Input condition or threshold changed')
        result[identity] = {'image_id': identity, 'label': int(row['label']), 'probability': probability, 'prediction': int(row['prediction'])}
    return result


def metrics(rows):
    positives = [row['probability'] for row in rows if row['label'] == 1]
    negatives = [row['probability'] for row in rows if row['label'] == 0]
    require(len(positives) == len(negatives) == 600, 'Development role or balance differs')
    loss = 0.0
    for row in rows:
        probability = min(max(row['probability'], 1e-15), 1 - 1e-15)
        loss -= math.log(probability if row['label'] else 1 - probability)
    return {'images': len(rows), 'accuracy': sum(row['prediction'] == row['label'] for row in rows) / len(rows),
            'bce': loss / len(rows),
            'real_recall': sum(row['prediction'] == 0 for row in rows if row['label'] == 0) / 600,
            'AI_recall': sum(row['prediction'] == 1 for row in rows if row['label'] == 1) / 600,
            'auc': sum((positive > negative) + 0.5 * (positive == negative) for positive in positives for negative in negatives) / 360000}


def main():
    source_hashes = {name: digest(ROOT / path) for name, path in INPUTS.items()}
    for name in ('B0', 'FR', 'GJ'):
        receipt = json.loads((ROOT / INPUTS[f'{name}_receipt']).read_text(encoding='utf-8'))
        require(source_hashes[f'{name}_test'] == receipt.get('test_predictions_sha256', receipt.get('predictions_sha256')), 'Input prediction hash differs')
        if f'{name}_checkpoint' in INPUTS:
            require(source_hashes[f'{name}_checkpoint'] == receipt['checkpoint_sha256'], 'Input checkpoint hash differs')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    contract_path = OUTPUT / 'contract.json'
    contract = {'model': 'B0_raw_block040_plus_original_FR_epoch018', 'weights': [0.5, 0.5], 'threshold': 0.5,
                'source_hashes': source_hashes, 'inputs': INPUTS, 'source_sha256': digest(Path(__file__)),
                'known_competition_scores': {'F0': 0.776, 'GJ34': 0.759, 'B0_raw40': 0.766, 'M1_raw40': 0.729, 'AN68_raw40': 0.761},
                'selection_reason': 'Keep the FR18 branch and probability averaging of the best tested system; replace GJ34 with the best tested single model B0. One fixed candidate, no combination or weight scan.',
                'new_training_updates': 0, 'new_model_forward_passes': 0, 'test_labels_available': False,
                'automatic_upload': False, 'feedback_guided_exploration': True,
                'test_prediction_balance_used_to_choose_weights': False}
    if contract_path.exists():
        require(json.loads(contract_path.read_text(encoding='utf-8')) == contract, 'Existing candidate contract changed')
    else:
        save_json(contract_path, contract)
    results, comparisons, old_maximum = {}, [], 0.0
    template = [row['image_id'] for row in read('template')]
    for role in ('dev', 'test'):
        inputs = {name: numeric(read(f'{name}_{role}')) for name in ('B0', 'FR', 'GJ', 'F0')}
        identities = list(inputs['B0'])
        require(all(set(rows) == set(identities) for rows in inputs.values()), 'Input identity sets differ')
        require(len(identities) == (1200 if role == 'dev' else 1000), 'Input row count differs')
        if role == 'test':
            require(identities == template, 'Official template order differs')
        fused = []
        for identity in identities:
            labels = {rows[identity]['label'] for rows in inputs.values()}
            require(len(labels) == 1, 'Input labels differ')
            label = labels.pop()
            require(label in (0, 1) if role == 'dev' else label == -1, 'Data role differs')
            old_probability = (inputs['GJ'][identity]['probability'] + inputs['FR'][identity]['probability']) / 2
            old_maximum = max(old_maximum, abs(old_probability - inputs['F0'][identity]['probability']))
            require(int(old_probability >= 0.5) == inputs['F0'][identity]['prediction'], 'Historical fusion replay decision differs')
            probability = (inputs['B0'][identity]['probability'] + inputs['FR'][identity]['probability']) / 2
            clipped = min(max(probability, 1e-15), 1 - 1e-15)
            fused.append({'image_id': identity, 'label': label, 'condition': 'raw', 'probability': probability,
                          'logit': math.log(clipped / (1 - clipped)), 'prediction': int(probability >= 0.5),
                          'B0_probability': inputs['B0'][identity]['probability'], 'FR18_probability': inputs['FR'][identity]['probability']})
        results[role] = fused
        for name, rows in {**{name: list(values.values()) for name, values in inputs.items()}, 'B0_FR18': fused}.items():
            comparisons.append({'role': role, 'model': name, **(metrics(rows) if role == 'dev' else {'images': len(rows), 'accuracy': None, 'bce': None, 'real_recall': None, 'AI_recall': None, 'auc': None}),
                                'predicted_real': sum(row['prediction'] == 0 for row in rows), 'predicted_AI': sum(row['prediction'] for row in rows)})
        save_rows(OUTPUT / f'{role}_predictions.csv', fused)
    require(old_maximum <= 1e-12, 'Historical probability averaging replay differs')
    submission = OUTPUT / 'submission_B0_raw040_FR018_equal_probability_s17.csv'
    save_rows(submission, [{'image_id': row['image_id'], 'label': row['prediction']} for row in results['test']])
    save_rows(OUTPUT / 'comparison.csv', comparisons)
    verified_rows = list(csv.DictReader(submission.open(encoding='utf-8-sig')))
    require([row['image_id'] for row in verified_rows] == template and len(verified_rows) == 1000, 'Final submission identity differs')
    require(set(verified_rows[0]) == {'image_id', 'label'} and all(row['label'] in ('0', '1') for row in verified_rows), 'Final submission columns or labels differ')
    receipt = {'passed': True, 'frozen_local_time': datetime.now().astimezone().isoformat(), 'contract_sha256': digest(contract_path),
               'historical_F0_probability_replay_max_error': old_maximum, 'comparison': comparisons,
               'test_disagreements_vs_F0': sum(row['prediction'] != numeric(read('F0_test'))[row['image_id']]['prediction'] for row in results['test']),
               'submission': submission.relative_to(ROOT).as_posix(), 'submission_sha256': digest(submission),
               'new_training_updates': 0, 'new_model_forward_passes': 0, 'weight_search': False,
               'threshold': 0.5, 'automatic_upload': False, 'competition_accuracy': None}
    save_json(OUTPUT / 'verification.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

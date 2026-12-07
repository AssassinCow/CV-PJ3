import math
from pathlib import Path

import evidence_v9_common as common
from competition_candidate_b0_fr18 import INPUTS, metrics, numeric


ROOT, STATE = common.ROOT, common.STATE
FR = 'runs/AM1R1_FR_ferretnet_S_median3_native512_J0_s17'
SPECS = {
    'B0': ('runs/P68_B0_s17', 'raw', 40),
    'B0_EMA': ('runs/P68_B0_s17', 'ema', 40),
    'M1': ('runs/P68_M1_s17', 'raw', 40),
    'B0_28': ('runs/P68_B0_s17', 'raw', 28),
    'FRB26': ('runs/V8_FRB68_s17', 'raw', 26),
}


def location(name, role):
    if name in ('FR18', 'FR10'):
        epoch = 18 if name == 'FR18' else 10
        if role == 'checkpoint':
            return ROOT / FR / f'checkpoints/epoch{epoch:03d}.pt'
        if role == 'dev':
            return ROOT / FR / f'dev/epoch{epoch:03d}.csv'
        return ROOT / f'research/architecture_methods_v1_20261126/test_distribution_all_epochs/FR/epoch{epoch:03d}/test_predictions.csv'
    folder, kind, block = SPECS[name]
    return ROOT / folder / (f'checkpoints/{kind}/epoch{block:03d}.pt' if role == 'checkpoint' else f'{role}/{kind}/epoch{block:03d}.csv')


def fuse(first, second):
    common.require(set(first) == set(second), 'Fusion ID sets differ')
    result = []
    for identity, item in first.items():
        common.require(item['label'] == second[identity]['label'], 'Fusion labels differ')
        probability = (item['probability'] + second[identity]['probability']) / 2
        clipped = min(max(probability, 1e-15), 1 - 1e-15)
        result.append({**item, 'condition': 'raw', 'probability': probability,
                       'logit': math.log(clipped / (1 - clipped)), 'prediction': int(probability >= .5)})
    return result


def main():
    common.audit_roles()
    weight_receipts = []
    for name in ('B0', 'B0_EMA', 'M1', 'B0_28', 'FRB26', 'FR18', 'FR10'):
        if name.startswith('FR') and name != 'FRB26':
            receipt_path = location(name, 'test').with_name('verification.json')
        else:
            folder, kind, block = SPECS[name]
            receipt_path = ROOT / folder / f'verification/{kind}/epoch{block:03d}.json'
        receipt = common.load(receipt_path)
        observed = common.digest(location(name, 'checkpoint'))
        common.require(observed == receipt['checkpoint_sha256'], 'Existing candidate checkpoint differs from original receipt')
        expected_csv = receipt.get('test_predictions_sha256', receipt.get('predictions_sha256'))
        common.require(common.digest(location(name, 'test')) == expected_csv, 'Existing candidate predictions differ from original receipt')
        weight_receipts.append({'expert': name, 'checkpoint_sha256': observed, 'original_receipt': str(receipt_path.relative_to(ROOT))})
    gj_receipt = common.load(ROOT / INPUTS['GJ_receipt'])
    common.require(common.digest(ROOT / 'runs/NX3R1_GJ_nprGN32_native512_J0_micro8_s17/checkpoints/epoch034.pt') == gj_receipt['checkpoint_sha256'], 'GJ checkpoint differs from original receipt')
    common.save(STATE / 'existing/weight_receipt_audit.json', {'passed': True, 'checks': weight_receipts, 'GJ_checkpoint_verified': True})
    previous_dev = {row['image_id'] for row in common.role_rows('dev')}
    current_dev = {row['image_id'] for row in common.read_rows(common.MANIFEST) if row['split'] == 'dev'}
    common.require(previous_dev == current_dev, 'Current development membership changed')
    template = [row['image_id'] for row in common.read_rows(common.DATA / 'sample_submission.csv')]
    replay = []
    for first, target in (('B0', 'research/competition_feedback_20261129/B0_40_FR18_equal_probability'),
                          ('GJ', 'research/optimization_v4_20261127/F0')):
        for role in ('dev', 'test'):
            left = numeric(common.read_rows(ROOT / INPUTS[f'{first}_{role}']))
            right = numeric(common.read_rows(ROOT / INPUTS[f'FR_{role}']))
            observed = {row['image_id']: row for row in fuse(left, right)}
            file = f'{role}_predictions.csv' if first == 'B0' or role == 'test' else 'development_predictions.csv'
            expected = numeric(common.read_rows(ROOT / target / file))
            maximum = max(abs(observed[identity]['probability'] - row['probability']) for identity, row in expected.items())
            common.require(maximum <= 1e-12 and all(observed[identity]['prediction'] == row['prediction'] for identity, row in expected.items()), 'Incumbent reconstruction differs')
            replay.append({'system': 'S784' if first == 'B0' else 'S776', 'role': role, 'maximum_probability_error': maximum})
    pairs = {'P1': ('B0_EMA', 'FR18'), 'P2': ('B0', 'M1'), 'P3': ('B0', 'FR10'),
             'P4': ('B0', 'FRB26'), 'P5': ('B0_28',)}
    summaries, hashes = [], {}
    for identity, experts in pairs.items():
        output = STATE / 'existing' / identity
        sources = {name: {role: {'path': str(location(name, role).relative_to(ROOT)), 'sha256': common.digest(location(name, role))}
                          for role in ('checkpoint', 'dev', 'test')} for name in experts}
        common.freeze(output / 'freeze.json', {'ID': identity, 'experts': sources, 'weights': [1 / len(experts)] * len(experts),
                      'threshold': .5, 'competition_accuracy': None, 'new_training': False, 'feedback_known_before_freeze': {'S784': .784, 'S776': .776}})
        for role in ('dev', 'test'):
            inputs = [numeric(common.read_rows(location(name, role))) for name in experts]
            rows = fuse(*inputs) if len(inputs) == 2 else [{**row, 'condition': 'raw'} for row in inputs[0].values()]
            common.require(len(rows) == (1200 if role == 'dev' else 1000), 'Candidate row count differs')
            common.require(set(row['image_id'] for row in rows) == (previous_dev if role == 'dev' else set(template)), 'Candidate role differs')
            incumbent = numeric(common.read_rows(ROOT / f'research/competition_feedback_20261129/B0_40_FR18_equal_probability/{role}_predictions.csv'))
            summary = {'candidate': identity, 'experts': '+'.join(experts), 'role': role,
                       'predicted_AI': sum(row['prediction'] for row in rows),
                       'changes_vs_S784': sum(row['prediction'] != incumbent[row['image_id']]['prediction'] for row in rows)}
            if role == 'dev':
                summary.update(metrics(rows))
            else:
                lookup = {row['image_id']: row for row in rows}
                rows = [lookup[item] for item in template]
                common.require(all(row['label'] == -1 for row in rows), 'Test labels must remain unknown')
                file = output / f'submission_V9_{identity}_s17.csv'
                common.table(file, [{'image_id': row['image_id'], 'label': row['prediction']} for row in rows])
                summary['submission'] = str(file.relative_to(ROOT))
                summary['submission_sha256'] = common.digest(file)
                hashes[identity] = summary['submission_sha256']
            common.table(output / f'{role}_predictions.csv', rows)
            summaries.append(summary)
        common.save(output / 'verification.json', {'passed': True, 'prediction_files_sha256': {role: common.digest(output / f'{role}_predictions.csv') for role in ('dev', 'test')},
                    'source_hashes': sources, 'common_processing_panel': 'pending_GPU_evaluation', 'automatic_upload': False})
    common.table(STATE / 'existing/summary.csv', summaries)
    common.save(STATE / 'existing/verification.json', {'passed': True, 'system_replay': replay, 'candidate_submission_hashes': hashes,
                'threshold': .5, 'new_model_forward_passes': 0, 'new_training_updates': 0})
    common.event('existing_candidates_completed', candidates=5, incumbent_probability_replay_passed=True)


if __name__ == '__main__':
    main()

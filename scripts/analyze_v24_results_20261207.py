from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/texture_pooling_v24_20261207'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def area_under_curve(scores, labels):
    real = [score for score, label in zip(scores, labels) if label == 0]
    generated = [score for score, label in zip(scores, labels) if label == 1]
    return sum((fake > original) + 0.5 * (fake == original) for fake in generated for original in real) / (len(real) * len(generated))


def prediction_lookup(name, role, block):
    folder = STATE / 'references' / name if name.startswith('V22_') else ROOT / 'runs' / name
    return {(row['condition'], row['image_id']): row for row in read_csv(folder / 'predictions' / role / f'block{block:03d}.csv')}


def main():
    output = STATE / 'analysis'
    output.mkdir(exist_ok=True)
    intervals, condition_deltas, grouping, tails, correction_counts = [], [], [], [], []
    for role in ('select600', 'cal600'):
        report = read_json(STATE / 'decisions' / role / 'seed17.json')
        candidate = report['candidate']
        candidate_rows = prediction_lookup(candidate, role, 40)
        for observation in report['observations']:
            reference = observation['reference']
            comparison = read_csv(STATE / 'confirmation' / role / f'{candidate}_vs_{reference}.csv')
            intervals.extend({'role': role, 'reference': reference, **row} for row in comparison
                             if row['condition'] in ('P0_RAW', 'P_core', 'U', 'V17_R_mid'))
            reference_rows = prediction_lookup(reference, role, 40)
            for condition, measured in report['measurements'][candidate]['40']['conditions'].items():
                baseline = report['measurements'][reference]['40']['conditions'][condition]
                condition_deltas.append({'role': role, 'reference': reference, 'condition': condition,
                    **{field + '_delta_pp': 100 * (measured[field] - baseline[field])
                       for field in ('balanced_accuracy', 'auc', 'real_recall', 'AI_recall')}})
                repaired, damaged = 0, 0
                for key, current in candidate_rows.items():
                    if key[0] != condition:
                        continue
                    previous = reference_rows[key]
                    label = int(current['label'])
                    correct_now = int(current['prediction']) == label
                    correct_before = int(previous['prediction']) == label
                    repaired += correct_now and not correct_before
                    damaged += correct_before and not correct_now
                correction_counts.append({'role': role, 'reference': reference, 'condition': condition,
                                          'repaired': repaired, 'damaged': damaged, 'net_correct': repaired - damaged})
        for name, blocks in report['measurements'].items():
            tails.append({'role': role, 'run': name, **{key + '_35_to_40_pp': 100 * (blocks['40']['summary'][key] - blocks['35']['summary'][key])
                          for key in ('raw_BA', 'core_AUC', 'U_AUC', 'R_mid_AUC')}})
        batches = defaultdict(list)
        for row in read_csv(STATE / 'mechanism' / (role + '.csv')):
            batches[(row['run'], row['condition'])].append(row)
        for (name, condition), rows in batches.items():
            labels = [int(row['label']) for row in rows]
            base = [float(row['GAP_logit']) for row in rows]
            difference = [float(row['difference_logit']) for row in rows]
            full = [first + second for first, second in zip(base, difference)]
            base_accuracy = statistics.mean((score >= 0) == label for score, label in zip(base, labels))
            full_accuracy = statistics.mean((score >= 0) == label for score, label in zip(full, labels))
            grouping.append({'role': role, 'run': name, 'condition': condition, 'images': len(rows),
                'mean_difference_real': statistics.mean(score for score, label in zip(difference, labels) if label == 0),
                'mean_difference_AI': statistics.mean(score for score, label in zip(difference, labels) if label == 1),
                'median_absolute_difference_logit': statistics.median(abs(score) for score in difference),
                'median_absolute_GAP_logit': statistics.median(abs(score) for score in base),
                'fraction_negative_difference': statistics.mean(score < 0 for score in difference),
                'difference_only_AUC': area_under_curve(difference, labels),
                'GAP_only_AUC': area_under_curve(base, labels), 'full_AUC': area_under_curve(full, labels),
                'GAP_only_accuracy': base_accuracy, 'full_accuracy': full_accuracy,
                'full_minus_GAP_accuracy_pp': 100 * (full_accuracy - base_accuracy),
                'classification_flips': sum((first >= 0) != (second >= 0) for first, second in zip(base, full))})
    stability = []
    for name in ('V22_M_OLD_s17', 'V24_RP_RAND_s17', 'V24_RP_CONTRAST_s17'):
        by_block = []
        for block in range(35, 41):
            rows = read_csv(ROOT / 'runs' / name / 'predictions/select600' / f'block{block:03d}.csv')
            by_block.append({row['image_id']: float(row['logit']) for row in rows if row['condition'] == 'P0_RAW'})
        identities = sorted(by_block[0])
        if not all(set(scores) == set(identities) for scores in by_block):
            raise RuntimeError('Stability pairing mismatch')
        changed = [[(first[identity] >= 0) != (second[identity] >= 0) for identity in identities]
                   for first, second in zip(by_block, by_block[1:])]
        stability.append({'run': name, 'role': 'select600', 'images': len(identities),
            'flip_events': sum(sum(row) for row in changed), 'distinct_images': sum(any(column) for column in zip(*changed)),
            'b39_to_b40_flips': sum(changed[-1]),
            'b39_to_b40_median_absolute_logit_drift': statistics.median(abs(by_block[-1][identity] - by_block[-2][identity]) for identity in identities)})
    result = {'source': 'saved predictions and diagnostics only; no new inference or training',
              'intervals': intervals, 'condition_deltas': condition_deltas, 'mechanism': grouping,
              'tails': tails, 'paired_corrections': correction_counts, 'raw_stability': stability,
              'mechanism_subsample_per_class': 32, 'mechanism_zero_branch_is_sensitivity_not_independent_ablation': True,
              'bootstrap_variance_excludes_seeds_and_multiple_testing': True}
    (output / 'deep_analysis.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for field in ('condition_deltas', 'mechanism', 'tails', 'paired_corrections', 'raw_stability', 'intervals'):
        with (output / (field + '.csv')).open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(result[field][0]))
            writer.writeheader()
            writer.writerows(result[field])
    for field in ('intervals', 'condition_deltas', 'mechanism', 'tails', 'raw_stability'):
        selected = result[field]
        if field == 'intervals':
            selected = [row for row in selected if row['reference'] == 'V22_M_OLD_s17' and row['endpoint'] == 'b40' and row['metric'] == 'AUC']
        if field == 'condition_deltas':
            selected = [row for row in selected if row['reference'] == 'V22_M_OLD_s17']
        if field == 'mechanism':
            selected = [row for row in selected if 'CONTRAST' in row['run']]
        print(json.dumps({field: selected}, ensure_ascii=False))


if __name__ == '__main__':
    main()

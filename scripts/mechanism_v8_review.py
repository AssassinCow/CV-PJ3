import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/mechanism_v8_20261129'
VARIANTS = ('FRB68', 'FN68', 'AN68', 'FGN_FN', 'FGN_AN')


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1048576), b''):
            value.update(block)
    return value.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def write_rows(path, rows):
    if rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def freeze(variant, raw_block, ema_block, reason):
    if not (STATE / f'independent/{variant}/verification.json').exists():
        raise ValueError('Independent trajectory verification missing')
    folder = ROOT / f'runs/V8_{variant}_s17'
    records = [json.loads(line) for line in (folder / 'metrics.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    template = read_rows(ROOT / 'data/versions/ai_detection_20261125/sample_submission.csv')
    official_ids = [row['image_id'] for row in template]
    preliminary = load(STATE / f'delivery/{variant}/verification.json')['candidates']
    result = []
    for kind, block in [('raw', raw_block), ('ema', ema_block)]:
        checkpoint = folder / f'checkpoints/{kind}/epoch{block:03d}.pt'
        predictions = folder / f'test/{kind}/epoch{block:03d}.csv'
        receipt = load(folder / f'verification/{kind}/epoch{block:03d}.json')
        if digest(checkpoint) != receipt['checkpoint_sha256'] or digest(predictions) != receipt['test_predictions_sha256']:
            raise ValueError('Frozen candidate identity differs')
        rows = read_rows(predictions)
        if len(rows) != 1000 or [row['image_id'] for row in rows] != official_ids:
            raise ValueError('Candidate official ordering differs')
        if any(not math.isfinite(float(row['logit'])) or int(row['prediction']) != int(float(row['logit']) >= 0) for row in rows):
            raise ValueError('Candidate numeric or threshold mismatch')
        replayed = any(candidate['kind'] == kind and candidate['epoch'] == block and candidate['dev_replayed_images'] == 1200
                       and candidate['test_replayed_images'] == 1000 for candidate in preliminary)
        destination = STATE / f'primary_pairs/{variant}/submission_V8_{variant}_{kind}_block{block:03d}_s17.csv'
        expected = [{'image_id': row['image_id'], 'label': str(int(row['prediction']))} for row in rows]
        if destination.exists():
            if read_rows(destination) != expected:
                raise ValueError('Existing primary CSV changed')
        else:
            write_rows(destination, expected)
        result.append({'variant': variant, 'kind': kind, 'evaluation_block': block, 'global_step': block * 175,
                       **records[block - 1]['weights'][kind]['dev'],
                       'boundary_bce': records[block - 1]['weights'][kind]['boundary_bce'],
                       'predicted_real': sum(int(row['prediction']) == 0 for row in rows),
                       'predicted_AI': sum(int(row['prediction']) for row in rows),
                       'checkpoint': checkpoint.relative_to(ROOT).as_posix(), 'checkpoint_sha256': digest(checkpoint),
                       'submission': destination.relative_to(ROOT).as_posix(), 'submission_sha256': digest(destination),
                       'full_FP32_replay_already_passed': replayed, 'competition_accuracy': None})
    value = {'passed': True, 'candidates': result, 'reason': reason, 'threshold': 0.5,
             'test_statistics_used_for_selection': True, 'automatic_upload': False,
             'same_block_raw_EMA': raw_block == ema_block,
             'known_feedback_sha256': digest(STATE.parent / 'competition_feedback_20261127/reported_scores.csv')}
    path = STATE / f'primary_pairs/{variant}/selection_freeze.json'
    if path.exists() and load(path) != value:
        raise ValueError('Existing primary freeze differs')
    write_json(path, value)
    print(json.dumps(value, ensure_ascii=False))


def late_summary():
    results = []
    for variant in ('P68_B0', 'P68_F1', *VARIANTS):
        folder = ROOT / f'runs/{variant}_s17' if variant.startswith('P68_') else ROOT / f'runs/V8_{variant}_s17'
        if not (folder / 'result.json').exists():
            continue
        distribution = read_rows(folder / 'test_epoch_distribution.csv')
        records = [json.loads(line) for line in (folder / 'metrics.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
        kinds = ('raw', 'ema', 'raw_originalBN', 'ema_originalBN') if variant == 'FRB68' else ('raw', 'ema')
        for kind in kinds:
            selected = [row for row in distribution if row['kind'] == kind and int(row['epoch']) >= 31]
            dev_changes, dev_flips = [], []
            for block in range(31, 41):
                before = {row['image_id']: row for row in read_rows(folder / f'dev/{kind}/epoch{block - 1:03d}.csv')}
                after = {row['image_id']: row for row in read_rows(folder / f'dev/{kind}/epoch{block:03d}.csv')}
                means = [statistics.mean(float(after[identity]['logit']) - float(row['logit'])
                                         for identity, row in before.items() if int(row['label']) == label) for label in (0, 1)]
                dev_changes.append(abs(sum(means) / 2))
                dev_flips.append(sum(before[identity]['prediction'] != row['prediction'] for identity, row in after.items()))
            values = [row['weights'][kind]['dev'] for row in records[30:]]
            processing = [row['weights'][kind] for row in records[30:] if row['weights'][kind]['boundary_bce'] is not None]
            boundary_names = ('JPEG85', 'resize_075_then_JPEG85_then_restore')
            processing_conditions = [row['conditions'][name] for row in processing for name in boundary_names]
            results.append({'variant': variant, 'kind': kind, 'window': '31-40',
                            'mean_dev_accuracy': statistics.mean(row['accuracy'] for row in values),
                            'mean_dev_AUC': statistics.mean(row['auc'] for row in values),
                            'mean_dev_BCE': statistics.mean(row['bce'] for row in values),
                            'mean_dev_real_recall': statistics.mean(row['real_recall'] for row in values),
                            'mean_dev_AI_recall': statistics.mean(row['fake_recall'] for row in values),
                            'mean_processing_BCE': statistics.mean(row['boundary_bce'] for row in processing),
                            'mean_processing_AUC': statistics.mean(row['auc'] for row in processing_conditions),
                            'mean_processing_worst_class_recall': statistics.mean(min(row['real_recall'], row['fake_recall']) for row in processing_conditions),
                            'median_dev_adjacent_flips': statistics.median(dev_flips),
                            'median_abs_dev_common_drift': statistics.median(dev_changes),
                            'median_test_adjacent_flips': statistics.median(float(row['adjacent_flips']) for row in selected),
                            'median_abs_test_common_drift': statistics.median(abs(float(row['adjacent_mean_logit_change'])) for row in selected),
                            'test_AI_count_min': min(int(row['predicted_AI']) for row in selected),
                            'test_AI_count_max': max(int(row['predicted_AI']) for row in selected)})
    write_rows(STATE / 'late_window_summary.csv', results)
    print(json.dumps(results, ensure_ascii=False))


def fusion():
    freeze = load(STATE / 'primary_pairs/FRB68/selection_freeze.json')
    gj_test_path = ROOT / 'research/next_round_v3_20261126/delivery/GJ/all_epochs/epoch034/test_predictions.csv'
    gj_dev_path = ROOT / 'runs/NX3R1_GJ_nprGN32_native512_J0_micro8_s17/dev/epoch034.csv'
    gj = {role: {row['image_id']: row for row in read_rows(path)} for role, path in [('test', gj_test_path), ('dev', gj_dev_path)]}
    template_ids = [row['image_id'] for row in read_rows(ROOT / 'data/versions/ai_detection_20261125/sample_submission.csv')]
    receipts = []
    for candidate in freeze['candidates']:
        kind, block = candidate['kind'], candidate['evaluation_block']
        destination = STATE / f'fixed_fusion/GJ34_FRB68_{kind}_block{block:03d}'
        for role in ('dev', 'test'):
            rows = read_rows(ROOT / f'runs/V8_FRB68_s17/{role}/{kind}/epoch{block:03d}.csv')
            if {row['image_id'] for row in rows} != set(gj[role]):
                raise ValueError('Fixed fusion identity mismatch')
            result = []
            for row in rows:
                probability = (float(row['probability']) + float(gj[role][row['image_id']]['probability'])) / 2
                clipped = min(max(probability, 1e-15), 1 - 1e-15)
                result.append({'image_id': row['image_id'], 'label': row['label'], 'condition': 'raw',
                               'probability': probability, 'logit': math.log(clipped / (1 - clipped)),
                               'prediction': int(probability >= 0.5)})
            write_rows(destination / f'{role}_predictions.csv', result)
            if role == 'test':
                if [row['image_id'] for row in result] != template_ids:
                    raise ValueError('Fixed fusion official order mismatch')
                submission = destination / f'submission_V8_GJ34_FRB68_{kind}_block{block:03d}_equal_probability.csv'
                write_rows(submission, [{'image_id': row['image_id'], 'label': row['prediction']} for row in result])
                receipts.append({'kind': kind, 'FRB68_block': block, 'predicted_AI': sum(row['prediction'] for row in result),
                                 'predicted_real': sum(row['prediction'] == 0 for row in result),
                                 'FRB68_checkpoint_sha256': candidate['checkpoint_sha256'],
                                 'GJ34_test_predictions_sha256': digest(gj_test_path),
                                 'submission': submission.relative_to(ROOT).as_posix(), 'submission_sha256': digest(submission),
                                 'competition_accuracy': None})
    report = {'passed': True, 'candidates': receipts, 'weights': [0.5, 0.5], 'threshold': 0.5,
              'fusion_weight_search': False, 'automatic_upload': False,
              'known_feedback_sha256': digest(STATE.parent / 'competition_feedback_20261127/reported_scores.csv')}
    path = STATE / 'fixed_fusion/selection_freeze.json'
    if path.exists() and load(path) != report:
        raise ValueError('Fixed fusion freeze changed')
    write_json(path, report)
    print(json.dumps(report, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('freeze', 'summary', 'fusion'))
    parser.add_argument('--variant', choices=VARIANTS)
    parser.add_argument('--raw-block', type=int)
    parser.add_argument('--ema-block', type=int)
    parser.add_argument('--reason')
    arguments = parser.parse_args()
    if arguments.command == 'freeze':
        freeze(arguments.variant, arguments.raw_block, arguments.ema_block, arguments.reason)
    elif arguments.command == 'fusion':
        fusion()
    else:
        late_summary()


if __name__ == '__main__':
    main()

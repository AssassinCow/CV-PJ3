import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/training_pool_v7_20261128'


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1048576), b''):
            value.update(block)
    return value.hexdigest()


def metrics(rows):
    labels = [int(row['label']) for row in rows]
    logits = [float(row['logit']) for row in rows]
    predictions = [int(value >= 0) for value in logits]
    loss = sum(max(value, 0) - value * label + math.log1p(math.exp(-abs(value)))
               for value, label in zip(logits, labels)) / len(rows)
    return {'accuracy': sum(first == second for first, second in zip(labels, predictions)) / len(rows),
            'bce': loss,
            'real_recall': sum(label == 0 and prediction == 0 for label, prediction in zip(labels, predictions)) / labels.count(0),
            'fake_recall': sum(label == 1 and prediction == 1 for label, prediction in zip(labels, predictions)) / labels.count(1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', required=True)
    parser.add_argument('--raw-block', type=int, required=True)
    parser.add_argument('--ema-block', type=int, required=True)
    parser.add_argument('--reason', required=True)
    arguments = parser.parse_args()
    run = ROOT / f'runs/P68_{arguments.variant}_s17'
    if not (STATE / f'independent/{arguments.variant}/verification.json').exists():
        raise ValueError('Independent trajectory verification missing')
    records = [json.loads(line) for line in (run / 'metrics.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    template = read_rows(ROOT / 'data/versions/ai_detection_20261125/sample_submission.csv')
    template_ids = [row['image_id'] for row in template]
    manifest = read_rows(ROOT / 'splits/ai_detection_pool6800_20261128/manifest.csv')
    development = {row['image_id']: int(row['label']) for row in manifest if row['split'] == 'dev'}
    output = STATE / f'primary_pairs/{arguments.variant}'
    output.mkdir(parents=True, exist_ok=True)
    candidates = []
    for kind, block in [('raw', arguments.raw_block), ('ema', arguments.ema_block)]:
        record = records[block - 1]
        if record['epoch'] != block or (kind == 'ema' and block <= 5):
            raise ValueError('Candidate block is invalid')
        receipt = json.loads((run / f'verification/{kind}/epoch{block:03d}.json').read_text(encoding='utf-8'))
        checkpoint = run / f'checkpoints/{kind}/epoch{block:03d}.pt'
        prediction_path = run / f'test/{kind}/epoch{block:03d}.csv'
        if digest(checkpoint) != receipt['checkpoint_sha256'] or digest(prediction_path) != receipt['test_predictions_sha256']:
            raise ValueError('Candidate identity changed')
        rows = read_rows(prediction_path)
        if len(rows) != 1000 or [row['image_id'] for row in rows] != template_ids or len(set(template_ids)) != 1000:
            raise ValueError('Official test row order or count differs')
        labels = []
        for row in rows:
            logit, probability = float(row['logit']), float(row['probability'])
            expected = math.exp(-max(-logit, 0)) / (1 + math.exp(-abs(logit)))
            if not math.isfinite(logit) or not math.isfinite(probability) or abs(expected - probability) > 1e-7:
                raise ValueError('Invalid probability or logit')
            if int(row['label']) != -1 or int(row['prediction']) != int(logit >= 0):
                raise ValueError('Test labels or threshold differ')
            labels.append(int(logit >= 0))
        native = read_rows(run / f'dev/{kind}/epoch{block:03d}.csv')
        if len(native) != 1200 or {row['image_id']: int(row['label']) for row in native} != development:
            raise ValueError('Development identity mismatch')
        recomputed = metrics(native)
        if any(abs(value - record['weights'][kind]['dev'][name]) > 1e-9 for name, value in recomputed.items()):
            raise ValueError('Recomputed development metric differs')
        submission = output / f'submission_P68_{arguments.variant}_{kind}_block{block:03d}_s17.csv'
        expected_rows = [{'image_id': identity, 'label': str(label)} for identity, label in zip(template_ids, labels)]
        if submission.exists():
            if read_rows(submission) != expected_rows:
                raise ValueError('Existing frozen CSV changed')
        else:
            with submission.open('w', encoding='utf-8', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=['image_id', 'label'])
                writer.writeheader()
                writer.writerows(expected_rows)
        if read_rows(submission) != expected_rows:
            raise ValueError('Written CSV differs')
        candidates.append({'variant': arguments.variant, 'kind': kind, 'evaluation_block': block,
                           'global_step': record['global_step'], 'actual_data_passes_by_exposure': record['global_step'] * 32 / 6800,
                           **recomputed, 'auc': record['weights'][kind]['dev']['auc'],
                           'boundary_bce': record['weights'][kind]['boundary_bce'],
                           'predicted_real': labels.count(0), 'predicted_AI': labels.count(1),
                           'checkpoint': checkpoint.relative_to(ROOT).as_posix(),
                           'checkpoint_sha256': receipt['checkpoint_sha256'],
                           'submission': submission.relative_to(ROOT).as_posix(), 'submission_sha256': digest(submission),
                           'competition_accuracy': None})
    report = {'passed': True, 'candidates': candidates, 'reason': arguments.reason,
              'same_block_raw_EMA': arguments.raw_block == arguments.ema_block, 'threshold': 0.5,
              'test_statistics_used_for_selection': True, 'automatic_upload': False,
              'new_training_updates': 0, 'new_inference_images': 0,
              'known_feedback_sha256': digest(STATE.parent / 'competition_feedback_20261127/reported_scores.csv'),
              'analysis_source_sha256': digest(Path(__file__))}
    destination = output / 'selection_freeze.json'
    if destination.exists() and json.loads(destination.read_text(encoding='utf-8')) != report:
        raise ValueError('Existing primary freeze differs')
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

from collections import Counter
from datetime import datetime
import gc
import json
import os
from pathlib import Path
import sys
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import numpy as np
from scipy.special import expit
import torch
from torch.utils.data import DataLoader

import full_image_v1 as experiment
from audit_competition_update import read_csv, require, save_json, write_csv
from src.data import RGB_MEAN, RGB_STD, file_sha256
from src.models import build_model


STATE = ROOT / 'research/full512_epoch_comparison_20261125'
OUTPUT = STATE / 'epoch056_immediate'
CHECKPOINT = STATE / 'checkpoints/epoch056_original.pt'


def status(phase, **values):
    save_json(OUTPUT / 'status.json', {'at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
              'phase': phase, 'pid': os.getpid(), **values})


def predict(model, rows, batch_size):
    loader = DataLoader(experiment.FullTest(rows), batch_size=batch_size, shuffle=False,
                        num_workers=1, prefetch_factor=1, persistent_workers=True,
                        pin_memory=True, collate_fn=experiment.parent.collate,
                        generator=torch.Generator().manual_seed(1756))
    mean = torch.tensor(RGB_MEAN, device='cuda').reshape(1, 3, 1, 1)
    std = torch.tensor(RGB_STD, device='cuda').reshape(1, 3, 1, 1)
    predictions = []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            require(all(value == -1 for value in batch['labels'].tolist()), 'Unexpected test labels')
            images = batch['images'].cuda(non_blocking=True)
            require(tuple(images.shape[1:]) == (3, 512, 512), 'Test input geometry differs')
            values = model((images - mean) / std).float().flatten().cpu().tolist()
            for identity, value in zip(batch['image_ids'], values):
                require(bool(np.isfinite(value)), 'Nonfinite test logit')
                predictions.append({'image_id': identity, 'label': -1, 'condition': 'raw', 'logit': value,
                                    'probability': float(expit(value)), 'prediction': int(value >= 0), 'view_count': 1})
            if len(predictions) % 100 == 0:
                status('predicting_test', batch_size=batch_size, completed_images=len(predictions), total_images=len(rows))
    del loader
    gc.collect()
    return predictions


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if (OUTPUT / 'verification.json').exists():
        print((OUTPUT / 'verification.json').read_text(encoding='utf-8'), flush=True)
        return
    original = json.loads((STATE / 'original_epoch56_identity.json').read_text(encoding='utf-8'))
    require(file_sha256(CHECKPOINT) == original['checkpoint_sha256'], 'Archived epoch56 checkpoint differs')
    saved = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    require(saved['best']['epoch'] == 56, 'Checkpoint is not epoch56')
    config = saved['config']
    require(config['input_size'] == 512 and config['input_mode'] == 'native_full', 'Expected the full-image model')
    for path, expected in saved['source_hashes'].items():
        require(file_sha256(ROOT / path) == expected, f'Model source differs: {path}')
    require(file_sha256(experiment.current.MANIFEST) == saved['split_sha256'], 'Training split differs')
    template = read_csv(experiment.DATA / 'sample_submission.csv')
    rows = read_csv(experiment.current.STATE / 'test_manifest.csv')
    require(len(rows) == len(template) == 1000 and [row['image_id'] for row in rows] == [row['image_id'] for row in template],
            'Test manifest and official template differ')
    freeze = {'epoch': 56, 'checkpoint': str(CHECKPOINT.relative_to(ROOT)), 'checkpoint_sha256': file_sha256(CHECKPOINT),
              'development_metrics_at_training': saved['best'], 'threshold': 0.5,
              'inference': 'Full original RGB512 image; strict FP32; no inference JPEG, crop, resizing or augmentation',
              'TF32': False, 'autocast': False, 'small_batch_limit': 2,
              'maximum_allocator_fraction': 0.12, 'pretrained_weights': False,
              'test_template_sha256': file_sha256(experiment.DATA / 'sample_submission.csv'),
              'frozen_before_test_predictions': True, 'parent_training_modified': False}
    save_json(OUTPUT / 'freeze_before_test.json', freeze)
    experiment.strict_setup()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.12)
    torch.cuda.reset_peak_memory_stats()
    model = build_model('npr').cuda()
    model.load_state_dict(saved['model'], strict=True)
    del saved
    status('predicting_test', epoch=56, total_images=1000, batch_size=2)
    predictions = predict(model, rows, 2)
    repeated = predict(model, rows, 1)
    require([row['image_id'] for row in predictions] == [row['image_id'] for row in template], 'Prediction IDs or order differ')
    require([row['image_id'] for row in predictions] == [row['image_id'] for row in repeated], 'Replay IDs differ')
    difference = max(abs(first['logit'] - second['logit']) for first, second in zip(predictions, repeated))
    require(difference <= 1e-4 and [row['prediction'] for row in predictions] == [row['prediction'] for row in repeated],
            'Strict FP32 test replay differs')
    write_csv(OUTPUT / 'test_predictions.csv', predictions)
    submission = OUTPUT / 'submission_full512_epoch056_s17.csv'
    write_csv(submission, [{'image_id': row['image_id'], 'label': row['prediction']} for row in predictions])
    exported = read_csv(submission)
    require(len(exported) == len({row['image_id'] for row in exported}) == 1000
            and all(row['label'] in {'0', '1'} for row in exported), 'Invalid submission CSV')
    probabilities = np.asarray([row['probability'] for row in predictions])
    counts = Counter(row['prediction'] for row in predictions)
    distribution = {'predicted_real_count': counts[0], 'predicted_AI_count': counts[1],
                    'predicted_real_fraction': counts[0] / 1000, 'predicted_AI_fraction': counts[1] / 1000,
                    'mean_AI_probability': float(probabilities.mean()), 'median_AI_probability': float(np.median(probabilities)),
                    'probability_0_4_to_0_6': int(((probabilities >= 0.4) & (probabilities <= 0.6)).sum()),
                    'probability_below_0_1': int((probabilities < 0.1).sum()),
                    'probability_at_least_0_9': int((probabilities >= 0.9).sum())}
    histogram, edges = np.histogram(probabilities, bins=np.linspace(0, 1, 11))
    write_csv(OUTPUT / 'probability_histogram.csv', [{'lower_probability': float(edges[index]),
              'upper_probability': float(edges[index + 1]), 'upper_inclusive': index == 9,
              'count': int(count)} for index, count in enumerate(histogram)])
    comparisons = []
    for name, path in [('raw_crop128_epoch132', experiment.current.STATE / 'delivery/test_predictions.csv'),
                       ('raw_crop128_epoch25', experiment.current.STATE / 'epoch25_reference/test_predictions.csv'),
                       ('history_crop128_final150', experiment.parent.STATE / 'delivery/test_predictions.csv')]:
        if not path.exists():
            continue
        reference = read_csv(path)
        require([row['image_id'] for row in reference] == [row['image_id'] for row in predictions], 'Reference test order differs')
        real_to_ai = sum(int(first['prediction']) == 0 and second['prediction'] == 1 for first, second in zip(reference, predictions))
        ai_to_real = sum(int(first['prediction']) == 1 and second['prediction'] == 0 for first, second in zip(reference, predictions))
        reference_counts = Counter(int(row['prediction']) for row in reference)
        comparisons.append({'reference': name, 'reference_predicted_real': reference_counts[0],
                            'reference_predicted_AI': reference_counts[1], 'different_predictions': real_to_ai + ai_to_real,
                            'reference_real_to_epoch56_AI': real_to_ai, 'reference_AI_to_epoch56_real': ai_to_real})
    if comparisons:
        write_csv(OUTPUT / 'reference_comparison.csv', comparisons)
    report = {**freeze, 'distribution': distribution, 'reference_comparisons': comparisons,
              'test_replay_max_logit_difference': difference, 'test_rows': len(exported),
              'peak_allocated_gpu_mib': torch.cuda.max_memory_allocated() / 1024 ** 2,
              'submission': str(submission.relative_to(ROOT)), 'submission_sha256': file_sha256(submission),
              'competition': 'https://www.kaggle.com/competitions/ai-generated-image-detection',
              'competition_accuracy': None, 'prediction_distribution_used_for_selection': False, 'automatic_upload': False}
    save_json(OUTPUT / 'verification.json', report)
    status('completed_ready_for_manual_submission', **report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        status('failed', error=repr(error), no_automatic_retry=True)
        raise

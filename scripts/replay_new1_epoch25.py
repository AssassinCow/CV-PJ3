import copy
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import psutil
import torch

import updated_competition as current
from audit_competition_update import read_csv, require, save_json, write_csv
from canonical95 import run_lock
from src import train as legacy
from src.data import file_sha256
from src.models import build_model


PARENT = ROOT / 'runs/NEW1_npr_raw_s17'
FOLDER = ROOT / 'runs/NEW1_npr_raw_s17_replay_epoch25'
OUTPUT = ROOT / 'research/competition_update_20261125/epoch25_reference'
EPOCH = 25
BASE_ATOMIC_JSON = legacy.atomic_json


class ReplayComplete(Exception):
    pass


def status(phase, **values):
    save_json(OUTPUT / 'status.json', {'phase': phase, 'at': legacy.now(), 'pid': os.getpid(), **values})


def active_project_jobs():
    result = []
    for process in psutil.process_iter(['pid', 'name']):
        if process.pid == os.getpid() or 'python' not in (process.info['name'] or '').lower():
            continue
        try:
            command = process.cmdline()
            if '--multiprocessing-fork' in command:
                continue
            joined = ' '.join(command).lower()
            if any(token in joined for token in ('history_control_v1.py', 'updated_competition.py', 'src.train', 'replay_new1_epoch25.py')):
                result.append({'pid': process.pid, 'command': joined})
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            continue
    return result


def wait_for_idle():
    while True:
        active = active_project_jobs()
        if not active:
            return
        status('waiting_for_existing_project_jobs', active_jobs=active)
        print(json.dumps({'phase': 'waiting_for_existing_project_jobs', 'pids': [item['pid'] for item in active]}), flush=True)
        time.sleep(30)


def stop_after_epoch(path, value):
    BASE_ATOMIC_JSON(path, value)
    if Path(path) == FOLDER / 'status.json' and value.get('phase') == 'epoch_complete' and value.get('epoch') == EPOCH:
        raise ReplayComplete()


def verify_parent():
    configuration = json.loads((PARENT / 'config.json').read_text(encoding='utf-8'))
    require(configuration['epochs'] == 150 and configuration['seed'] == 17, 'Parent schedule or seed differs')
    for path, expected in configuration['source_and_dataset_hashes'].items():
        require(file_sha256(ROOT / path) == expected, f'Frozen dependency changed: {path}')
    cache = json.loads((current.STATE / 'rgb_cache.json').read_text(encoding='utf-8'))
    require(file_sha256(current.CACHE) == cache['cache_sha256'], 'Lossless RGB cache changed')
    environment = json.loads((PARENT / 'environment.json').read_text(encoding='utf-8'))
    require(environment['torch'] == torch.__version__ and environment['python'] == sys.version, 'Replay runtime differs')
    return configuration


def train_to_epoch25(parent_config):
    if (FOLDER / 'epoch25.pt').exists():
        return
    require(not (FOLDER / 'config.json').exists(), 'An incomplete replay exists; inspect it before restarting')
    configuration = copy.deepcopy(parent_config)
    configuration['run_id'] = FOLDER.name
    legacy.ImageDataset = current.VersionedImages
    legacy.read_split = current.read_split
    legacy.evaluate = current.evaluate_fp32
    legacy.atomic_json = stop_after_epoch
    status('replaying_first25_epochs', learning_rate_schedule_epochs=150, target_epoch=EPOCH)
    try:
        with run_lock(FOLDER):
            legacy.run(configuration, ROOT, False)
    except ReplayComplete:
        pass
    finally:
        legacy.atomic_json = BASE_ATOMIC_JSON
    saved = torch.load(FOLDER / 'last.pt', map_location='cpu', weights_only=False)
    require(saved['epoch'] == EPOCH and saved['global_step'] == 4375, 'Replay stopped at the wrong update')
    legacy.atomic_checkpoint(FOLDER / 'epoch25.pt', {'model': saved['model'], 'epoch': EPOCH,
                             'global_step': saved['global_step'], 'parent_config': parent_config,
                             'parent_run': PARENT.name, 'reconstructed_from_random_initialization': True,
                             'learning_rate_schedule_epochs': 150})


def verify_trace():
    original = [json.loads(line) for line in (PARENT / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()][:EPOCH]
    replay = [json.loads(line) for line in (FOLDER / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()]
    require(len(original) == EPOCH and len(replay) == EPOCH, 'Replay epoch trace count differs')
    differences = []
    for expected, actual in zip(original, replay):
        require(expected['epoch'] == actual['epoch'] and expected['sample_order_sha256'] == actual['sample_order_sha256'], 'Replay exposure order differs')
        require(expected['train_images'] == actual['train_images'], 'Replay image count differs')
        values = {}
        for key in ('train_bce', 'train_loss', 'train_accuracy', 'learning_rate'):
            values[key] = abs(expected[key] - actual[key])
            require(math.isclose(expected[key], actual[key], rel_tol=1e-6, abs_tol=1e-7), f'Replay training trace differs at epoch {actual["epoch"]}: {key}')
        for key in ('accuracy', 'bce', 'real_recall', 'fake_recall', 'auc'):
            values['dev_' + key] = abs(expected['dev'][key] - actual['dev'][key])
            require(math.isclose(expected['dev'][key], actual['dev'][key], rel_tol=1e-6, abs_tol=1e-7), f'Replay development trace differs at epoch {actual["epoch"]}: {key}')
        differences.append({'epoch': actual['epoch'], **values})
    environment = json.loads((FOLDER / 'environment.json').read_text(encoding='utf-8'))
    original_environment = json.loads((PARENT / 'environment.json').read_text(encoding='utf-8'))
    require(environment['initial_weights_sha256'] == original_environment['initial_weights_sha256'], 'Replay random initialization differs')
    write_csv(OUTPUT / 'per_epoch_replay_differences.csv', differences)
    report = {'passed': True, 'epochs_compared': EPOCH, 'same_random_initialization': True,
              'same_sample_order': True, 'learning_rate_schedule_epochs': 150,
              'max_metric_difference': max(value for row in differences for key, value in row.items() if key != 'epoch'),
              'last_training_record': replay[-1],
              'limitation': 'The original epoch25 checkpoint was not archived. This is a replay whose per-epoch metrics, initialization and exposure order match; original intermediate tensors are unavailable for a direct weight hash comparison.'}
    save_json(OUTPUT / 'trace_verification.json', report)
    return report


def deliver(trace):
    status('evaluating_epoch25_checkpoint')
    current.setup()
    model = build_model('npr').cuda()
    saved = torch.load(FOLDER / 'epoch25.pt', map_location='cpu', weights_only=False)
    require(saved['epoch'] == EPOCH, 'Not an epoch25 checkpoint')
    model.load_state_dict(saved['model'], strict=True)
    development = current.read_split(current.MANIFEST, 'dev')
    predictions = current.predict(model, current.VersionedImages(current.DATA, development, 'native', 128, 17, False))
    metrics = legacy.metric_values([row['label'] for row in predictions], [row['logit'] for row in predictions])
    original = trace['last_training_record']['dev']
    require(all(math.isclose(metrics[key], original[key], rel_tol=1e-6, abs_tol=1e-7) for key in original), 'Epoch25 independent development replay differs')
    write_csv(OUTPUT / 'dev_predictions.csv', predictions)
    freeze = {'epoch': EPOCH, 'global_step': saved['global_step'], 'checkpoint_sha256': file_sha256(FOLDER / 'epoch25.pt'),
              'checkpoint': str((FOLDER / 'epoch25.pt').relative_to(ROOT)), 'development_metrics': metrics,
              'threshold': 0.5, 'reconstructed_checkpoint': True, 'per_epoch_trace_verified': True,
              'chosen_epoch': 'User requested epoch25 before observing its test predictions or competition feedback',
              'inference': 'FP32 native128 center plus four corners; mean logits; no forced JPEG, resizing, or JS'}
    save_json(OUTPUT / 'freeze_before_test.json', freeze)
    test_rows = read_csv(current.STATE / 'test_manifest.csv')
    testing = current.TestImages(test_rows)
    test = current.predict(model, testing)
    replay = current.predict(model, testing, forward_batch=64)
    require([row['image_id'] for row in test] == [row['image_id'] for row in replay], 'Test replay order differs')
    difference = max(abs(first['logit'] - second['logit']) for first, second in zip(test, replay))
    require(difference <= 1e-4 and [row['prediction'] for row in test] == [row['prediction'] for row in replay], 'Test replay differs')
    template = read_csv(current.DATA / 'sample_submission.csv')
    require([row['image_id'] for row in template] == [row['image_id'] for row in test], 'New competition template order differs')
    require(len(test) == 1000 and len({row['image_id'] for row in test}) == 1000, 'Invalid test row count')
    write_csv(OUTPUT / 'test_predictions.csv', test)
    submission = OUTPUT / 'submission_new_competition_npr_raw_s17_epoch25.csv'
    write_csv(submission, [{'image_id': row['image_id'], 'label': row['prediction']} for row in test])
    exported = read_csv(submission)
    require(list(exported[0]) == ['image_id', 'label'] and all(row['label'] in {'0', '1'} for row in exported), 'Submission labels or columns differ')
    previous = read_csv(current.STATE / 'delivery/test_predictions.csv')
    require([row['image_id'] for row in previous] == [row['image_id'] for row in test], 'Epoch132 comparison order differs')
    report = {**freeze, 'test_replay_max_logit_difference': difference, 'submission': str(submission.relative_to(ROOT)),
              'submission_sha256': file_sha256(submission),
              'prediction_disagreements_vs_epoch132': sum(int(first['prediction']) != second['prediction'] for first, second in zip(previous, test)),
              'competition': 'https://www.kaggle.com/competitions/ai-generated-image-detection',
              'competition_accuracy': None, 'automatically_uploaded': False, 'parent_artifacts_preserved': True}
    save_json(OUTPUT / 'verification.json', report)
    save_json(FOLDER / 'result.json', {'state': 'completed_epoch25_replay', **report})
    status('completed_ready_for_manual_submission', **report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    require(not (OUTPUT / 'verification.json').exists(), 'Verified epoch25 deliverable already exists')
    try:
        wait_for_idle()
        configuration = verify_parent()
        train_to_epoch25(configuration)
        trace = verify_trace()
        deliver(trace)
    except Exception as error:
        status('failed', error=repr(error), traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()

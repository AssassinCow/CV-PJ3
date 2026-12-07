import copy
from collections import Counter
from datetime import datetime
import gc
import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
import traceback
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import numpy as np
import psutil
import torch

import full_image_v1_memory as memory
from audit_competition_update import read_csv, require, save_json, write_csv
from canonical95 import run_lock
from src import train as legacy
from src.data import file_sha256
from src.models import build_model


PARENT = ROOT / 'runs/FI1R1_npr_full512_history_s17'
STATE = ROOT / 'research/full512_epoch_comparison_20261125'
FOLDER = ROOT / 'runs/FI1R1_epoch_replay_031_046_056_096_s17'
TARGETS = (31, 46, 56, 96)
MAXIMUM = max(TARGETS)
CURVE = ROOT / 'analysis/training_curves_FI1R1_20261125/epoch096_223034/metrics_snapshot.jsonl'
BASE_ATOMIC_JSON = legacy.atomic_json
BASE_ATOMIC_CHECKPOINT = legacy.atomic_checkpoint
EXPECTED = {}


class ReplayComplete(Exception):
    pass


def timestamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def status(phase, **values):
    record = {'at': timestamp(), 'phase': phase, 'pid': os.getpid(), **values}
    save_json(STATE / 'status.json', record)
    return record


def event(name, **values):
    record = {'at': timestamp(), 'event': name, **values}
    with (STATE / 'events.jsonl').open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + '\n')
    print(json.dumps(record, ensure_ascii=False), flush=True)


def state_digest(state):
    checksum = hashlib.sha256()
    for name, value in state.items():
        checksum.update(name.encode())
        checksum.update(value.detach().cpu().contiguous().numpy().tobytes())
    return checksum.hexdigest()


def active_project_jobs():
    jobs = []
    for process in psutil.process_iter(['pid', 'name']):
        if process.pid == os.getpid() or 'python' not in (process.info['name'] or '').lower():
            continue
        try:
            command = process.cmdline()
            if '--multiprocessing-fork' in command:
                continue
            joined = ' '.join(command).replace('\\', '/').lower()
            project_script = Path(process.cwd()).resolve() == ROOT and any('scripts/' in part.replace('\\', '/').lower() for part in command)
            known_job = any(name in joined for name in ('full_image_v1', 'history_control_v1', 'replay_new1_epoch25',
                                                       'updated_competition.py', 'compare_full512_candidate_epochs', 'src.train'))
            if project_script or known_job:
                jobs.append({'pid': process.pid, 'command': joined})
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            continue
    return jobs


def wait_for_idle():
    previous = None
    started = time.monotonic()
    while True:
        jobs = active_project_jobs()
        if not jobs:
            event('project_gpu_jobs_finished', waited_seconds=time.monotonic() - started)
            return
        identity = tuple(sorted(job['pid'] for job in jobs))
        status('waiting_for_parent_gpu_jobs', active_jobs=jobs, target_epochs=list(TARGETS))
        if identity != previous:
            event('waiting_for_parent_gpu_jobs', active_pids=list(identity))
            previous = identity
        time.sleep(30)


def prepare():
    STATE.mkdir(parents=True, exist_ok=True)
    (STATE / 'checkpoints').mkdir(parents=True, exist_ok=True)
    contract = {'parent_run': PARENT.name, 'requested_epochs': list(TARGETS), 'model_seed': 17,
                'target_selection': 'User requested predictions for the already selected 31/46/56/96 checkpoints before their test distributions were inspected.',
                'original_learning_rate_schedule_epochs': 150, 'replay_stops_at_epoch': MAXIMUM,
                'test_labels_available': False, 'threshold_probability': 0.5,
                'training_images_only': True, 'test_training_or_pseudolabeling': False,
                'pretrained_or_external_training_data': False, 'tune_using_test_distribution': False,
                'inference': 'One original RGB512 image, strict FP32, autocast disabled, TF32 disabled, logit>=0 means AI.',
                'parent_files_modified': False, 'main_thread_message_sent': False,
                'recovery': 'Reuse original epoch56 if archived; recover missing epochs using one replay of the first96 epochs, with original initialization, data order, augmentation quota and optimizer schedule.',
                'replay_checks': 'Compare every epoch training metrics, sample order and development metrics; directly compare replay epoch56 tensor state with the archived original when available.',
                'comparison_outputs': ['class counts and fractions', 'AI probability histogram and summary', 'pairwise disagreements', 'per-image predictions', 'four submission CSVs'],
                'competition_accuracy': None, 'automatic_upload': False}
    path = STATE / 'contract.json'
    require(not path.exists() or json.loads(path.read_text(encoding='utf-8')) == contract, 'Epoch comparison contract differs')
    save_json(path, contract)
    curve_payload = CURVE.read_bytes()
    snapshot = STATE / 'original_metrics_through96.jsonl'
    require(not snapshot.exists() or snapshot.read_bytes() == curve_payload, 'Original metric snapshot differs')
    snapshot.write_bytes(curve_payload)
    for name in ('best.pt', 'best_previous.pt'):
        payload = (PARENT / name).read_bytes()
        saved = torch.load(io.BytesIO(payload), map_location='cpu', weights_only=False)
        if saved.get('best', {}).get('epoch') != 56:
            continue
        archived = STATE / 'checkpoints/epoch056_original.pt'
        require(not archived.exists() or archived.read_bytes() == payload, 'Archived epoch56 identity differs')
        archived.write_bytes(payload)
        save_json(STATE / 'original_epoch56_identity.json', {'source': str((PARENT / name).relative_to(ROOT)),
                  'checkpoint_sha256': hashlib.sha256(payload).hexdigest(), 'model_state_sha256': state_digest(saved['model']),
                  'epoch': 56, 'archived_before_parent_completes': True})
        event('original_epoch56_archived', checkpoint_sha256=file_sha256(archived))
        break
    return contract


def verify_sources():
    configuration = json.loads((PARENT / 'config.json').read_text(encoding='utf-8'))
    require(configuration['epochs'] == 150 and configuration['seed'] == 17 and configuration['input_size'] == 512,
            'Original schedule, seed or geometry differs')
    for path, expected in configuration['source_and_dataset_hashes'].items():
        require(file_sha256(ROOT / path) == expected, f'Original source/data changed: {path}')
    environment = json.loads((PARENT / 'environment.json').read_text(encoding='utf-8'))
    require(environment['python'] == sys.version and environment['torch'] == torch.__version__, 'Replay Python or PyTorch differs')
    cache = json.loads((memory.experiment.current.STATE / 'rgb_cache.json').read_text(encoding='utf-8'))
    require(file_sha256(memory.experiment.current.CACHE) == cache['cache_sha256'], 'Original lossless RGB cache changed')
    save_json(STATE / 'source_verification.json', {'passed': True, 'parent_config_sha256': file_sha256(PARENT / 'config.json'),
              'source_and_data_hashes': configuration['source_and_dataset_hashes'],
              'replay_script_sha256': file_sha256(Path(__file__)), 'original_cache_verified': True})
    return configuration


def compare_record(record):
    expected = EXPECTED[record['epoch']]
    require(record['sample_order_sha256'] == expected['sample_order_sha256'], 'Replay exposure order differs')
    require(record['train_images'] == expected['train_images'], 'Replay image count differs')
    differences = {'epoch': record['epoch']}
    for key in ('train_accuracy', 'train_bce', 'train_loss', 'learning_rate'):
        differences[key] = abs(record[key] - expected[key])
        require(math.isclose(record[key], expected[key], rel_tol=1e-6, abs_tol=1e-7), f'Training replay differs: epoch{record["epoch"]} {key}')
    for key in ('accuracy', 'bce', 'real_recall', 'fake_recall', 'auc'):
        differences['dev_' + key] = abs(record['dev'][key] - expected['dev'][key])
        require(math.isclose(record['dev'][key], expected['dev'][key], rel_tol=1e-6, abs_tol=1e-7), f'Development replay differs: epoch{record["epoch"]} {key}')
    return differences


def archive_checkpoint(path, value):
    BASE_ATOMIC_CHECKPOINT(path, value)
    if Path(path) != FOLDER / 'last.pt':
        return
    epoch = value['epoch']
    compare_record(value['record'])
    if epoch not in TARGETS:
        return
    target = STATE / f'checkpoints/epoch{epoch:03d}_replay.pt'
    BASE_ATOMIC_CHECKPOINT(target, {'model': value['model'], 'epoch': epoch, 'global_step': value['global_step'],
                           'parent_run': PARENT.name, 'original_schedule_epochs': 150,
                           'recovered_from_random_initialization': True, 'record': value['record']})
    saved = torch.load(target, map_location='cpu', weights_only=False)
    model_hash = state_digest(saved['model'])
    matched_original = None
    if epoch == 56 and (STATE / 'original_epoch56_identity.json').exists():
        original = json.loads((STATE / 'original_epoch56_identity.json').read_text(encoding='utf-8'))
        matched_original = original['model_state_sha256'] == model_hash
        require(matched_original, 'Replay epoch56 tensors differ from the archived original checkpoint')
    save_json(STATE / f'checkpoints/epoch{epoch:03d}_verification.json', {'epoch': epoch,
              'checkpoint_sha256': file_sha256(target), 'model_state_sha256': model_hash,
              'original_epoch56_tensor_hash_matches': matched_original})
    event('candidate_checkpoint_recovered', epoch=epoch, model_state_sha256=model_hash,
          original_epoch56_tensor_hash_matches=matched_original)


def epoch_status(path, value):
    BASE_ATOMIC_JSON(path, value)
    if Path(path) != FOLDER / 'status.json' or value.get('phase') != 'epoch_complete':
        return
    status('replaying_original_training', epoch=value['epoch'], target_epoch=MAXIMUM,
           original_schedule_epochs=150, selected_epochs=list(TARGETS))
    if value['epoch'] == MAXIMUM:
        raise ReplayComplete()


def monitor(stop):
    while not stop.wait(1200):
        try:
            record = json.loads((STATE / 'status.json').read_text(encoding='utf-8'))
            with (STATE / 'monitor_20min.jsonl').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps({'at': timestamp(), 'status': record}) + '\n')
        except Exception as error:
            event('monitor_error', error=str(error))


def recover_checkpoints(configuration):
    global EXPECTED
    recorded = [json.loads(line) for line in (STATE / 'original_metrics_through96.jsonl').read_text(encoding='utf-8').splitlines()]
    EXPECTED = {record['epoch']: record for record in recorded}
    require(list(EXPECTED) == list(range(1, MAXIMUM + 1)), 'Original metric snapshot does not cover all96 epochs')
    completed = STATE / 'replay_verification.json'
    if completed.exists():
        require(json.loads(completed.read_text(encoding='utf-8'))['passed'], 'Existing replay did not pass')
        return
    require(not (FOLDER / 'config.json').exists(), 'Partial replay exists; inspect before an explicit recovery')
    config = copy.deepcopy(configuration)
    config['run_id'] = FOLDER.name
    experiment = memory.experiment
    legacy.ImageDataset = experiment.FullImages
    legacy.BalancedBatchSampler = experiment.parent.HistorySampler
    legacy.read_split = experiment.current.read_split
    legacy.evaluate = experiment.current.evaluate_fp32
    legacy.atomic_checkpoint = archive_checkpoint
    legacy.atomic_json = epoch_status
    status('replaying_original_training', epoch=0, target_epoch=MAXIMUM, original_schedule_epochs=150)
    event('single_replay_started', targets=list(TARGETS), schedule_epochs=150, stop_epoch=MAXIMUM)
    try:
        with run_lock(FOLDER):
            legacy.run(config, ROOT, False)
    except ReplayComplete:
        pass
    finally:
        legacy.atomic_checkpoint = BASE_ATOMIC_CHECKPOINT
        legacy.atomic_json = BASE_ATOMIC_JSON
    actual = [json.loads(line) for line in (FOLDER / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()]
    require(len(actual) == MAXIMUM, 'Replay length differs')
    differences = [compare_record(record) for record in actual]
    write_csv(STATE / 'per_epoch_replay_differences.csv', differences)
    original_environment = json.loads((PARENT / 'environment.json').read_text(encoding='utf-8'))
    replay_environment = json.loads((FOLDER / 'environment.json').read_text(encoding='utf-8'))
    require(original_environment['initial_weights_sha256'] == replay_environment['initial_weights_sha256'], 'Replay initialization differs')
    save_json(completed, {'passed': True, 'epochs_compared': MAXIMUM, 'initialization_identical': True,
              'sample_order_identical': True, 'optimizer_and_150epoch_schedule_unchanged': True,
              'max_metric_difference': max(value for row in differences for key, value in row.items() if key != 'epoch'),
              'available_original_epoch56_tensor_comparison': (STATE / 'original_epoch56_identity.json').exists(),
              'original_tensors_for_other_epochs_were_not_archived': True})
    BASE_ATOMIC_JSON(FOLDER / 'status.json', {'state': 'completed_requested96epoch_replay', 'epoch': MAXIMUM,
                     'original_schedule_epochs': 150, 'targets': list(TARGETS), 'at': timestamp()})
    gc.collect()
    torch.cuda.empty_cache()


def predict_candidates():
    experiment = memory.experiment
    tests = read_csv(experiment.current.STATE / 'test_manifest.csv')
    template = read_csv(experiment.DATA / 'sample_submission.csv')
    require(len(tests) == len(template) == 1000 and [row['image_id'] for row in tests] == [row['image_id'] for row in template], 'Test manifest/template mismatch')
    selected = {}
    for epoch in TARGETS:
        original = STATE / 'checkpoints/epoch056_original.pt'
        checkpoint = original if epoch == 56 and original.exists() else STATE / f'checkpoints/epoch{epoch:03d}_replay.pt'
        require(checkpoint.exists(), f'Missing requested checkpoint: {epoch}')
        selected[str(epoch)] = {'checkpoint': str(checkpoint.relative_to(ROOT)), 'checkpoint_sha256': file_sha256(checkpoint),
                                'origin': 'archived original' if checkpoint == original else 'verified training replay'}
    freeze = {'epochs': list(TARGETS), 'checkpoints': selected, 'threshold': 0.5,
              'test_template_sha256': file_sha256(experiment.DATA / 'sample_submission.csv'),
              'selection_frozen_before_predictions': True, 'use_distribution_for_model_or_threshold_selection': False,
              'full_native512': True, 'strict_FP32': True, 'TF32': False, 'autocast': False}
    freeze_path = STATE / 'freeze_before_test.json'
    require(not freeze_path.exists() or json.loads(freeze_path.read_text(encoding='utf-8')) == freeze, 'Candidate freeze differs')
    save_json(freeze_path, freeze)
    outputs = {}
    for epoch in TARGETS:
        status('predicting_test', epoch=epoch, selected_epochs=list(TARGETS))
        checkpoint = ROOT / selected[str(epoch)]['checkpoint']
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        stored_epoch = saved.get('epoch', saved.get('best', {}).get('epoch'))
        require(stored_epoch == epoch, 'Checkpoint epoch mismatch')
        experiment.strict_setup()
        model = build_model('npr').cuda()
        model.load_state_dict(saved['model'], strict=True)
        predictions = experiment.predict(model, experiment.FullTest(tests), forward_batch=16)
        repeat = experiment.predict(model, experiment.FullTest(tests), forward_batch=8)
        require([row['image_id'] for row in predictions] == [row['image_id'] for row in template], 'Prediction order differs')
        require([row['image_id'] for row in predictions] == [row['image_id'] for row in repeat], 'Inference replay order differs')
        difference = max(abs(first['logit'] - second['logit']) for first, second in zip(predictions, repeat))
        require(difference <= 1e-4 and [row['prediction'] for row in predictions] == [row['prediction'] for row in repeat], 'Test prediction replay differs')
        require(all(row['label'] == -1 and row['view_count'] == 1 for row in predictions), 'Unexpected test labels or views')
        destination = STATE / f'epoch{epoch:03d}'
        destination.mkdir(parents=True, exist_ok=True)
        write_csv(destination / 'test_predictions.csv', predictions)
        submission = destination / f'submission_full512_epoch{epoch:03d}_s17.csv'
        write_csv(submission, [{'image_id': row['image_id'], 'label': row['prediction']} for row in predictions])
        exported = read_csv(submission)
        require(len(exported) == len({row['image_id'] for row in exported}) == 1000 and all(row['label'] in {'0', '1'} for row in exported), 'Invalid submission')
        save_json(destination / 'verification.json', {**selected[str(epoch)], 'epoch': epoch,
                  'max_inference_replay_logit_difference': difference, 'threshold': 0.5,
                  'submission': str(submission.relative_to(ROOT)), 'submission_sha256': file_sha256(submission),
                  'rows': len(exported), 'competition_accuracy': None, 'automatic_upload': False})
        outputs[epoch] = predictions
        event('candidate_predictions_verified', epoch=epoch, max_replay_logit_difference=difference)
        del model, saved
        gc.collect()
        torch.cuda.empty_cache()
    return outputs


def summarize(outputs):
    summary = []
    histograms = []
    for epoch, predictions in outputs.items():
        probabilities = np.asarray([row['probability'] for row in predictions], dtype=np.float64)
        counts = Counter(row['prediction'] for row in predictions)
        summary.append({'epoch': epoch, 'dev_accuracy': EXPECTED[epoch]['dev']['accuracy'],
                        'dev_bce': EXPECTED[epoch]['dev']['bce'], 'test_images': len(predictions),
                        'predicted_real_count': counts[0], 'predicted_AI_count': counts[1],
                        'predicted_AI_fraction': counts[1] / len(predictions),
                        'mean_AI_probability': float(probabilities.mean()),
                        'median_AI_probability': float(np.median(probabilities)),
                        'std_AI_probability': float(probabilities.std()),
                        'probability_below_0_1': int((probabilities < 0.1).sum()),
                        'probability_at_least_0_9': int((probabilities >= 0.9).sum()),
                        'probability_0_4_to_0_6': int(((probabilities >= 0.4) & (probabilities <= 0.6)).sum())})
        counts, edges = np.histogram(probabilities, bins=np.linspace(0, 1, 11))
        histograms.extend({'epoch': epoch, 'lower_probability': float(edges[index]), 'upper_probability': float(edges[index + 1]),
                           'upper_inclusive': index == len(counts) - 1, 'count': int(count)} for index, count in enumerate(counts))
    pairwise = []
    for first_epoch, second_epoch in itertools.combinations(TARGETS, 2):
        first, second = outputs[first_epoch], outputs[second_epoch]
        require([row['image_id'] for row in first] == [row['image_id'] for row in second], 'Candidate comparison IDs differ')
        real_to_ai = sum(before['prediction'] == 0 and after['prediction'] == 1 for before, after in zip(first, second))
        ai_to_real = sum(before['prediction'] == 1 and after['prediction'] == 0 for before, after in zip(first, second))
        pairwise.append({'first_epoch': first_epoch, 'second_epoch': second_epoch, 'different_predictions': real_to_ai + ai_to_real,
                         'different_fraction': (real_to_ai + ai_to_real) / 1000, 'real_to_AI': real_to_ai, 'AI_to_real': ai_to_real,
                         'mean_absolute_probability_change': float(np.mean([abs(before['probability'] - after['probability']) for before, after in zip(first, second)]))})
    comparisons = []
    for index, row in enumerate(outputs[TARGETS[0]]):
        comparison = {'image_id': row['image_id']}
        labels = []
        for epoch in TARGETS:
            prediction = outputs[epoch][index]
            comparison[f'epoch{epoch}_prediction'] = prediction['prediction']
            comparison[f'epoch{epoch}_AI_probability'] = prediction['probability']
            labels.append(prediction['prediction'])
        comparison['all_checkpoints_agree'] = len(set(labels)) == 1
        comparison['AI_vote_count_of4'] = sum(labels)
        comparisons.append(comparison)
    write_csv(STATE / 'prediction_distribution.csv', summary)
    write_csv(STATE / 'probability_histograms.csv', histograms)
    write_csv(STATE / 'pairwise_prediction_changes.csv', pairwise)
    write_csv(STATE / 'per_image_comparison.csv', comparisons)
    disagreement = [row for row in comparisons if not row['all_checkpoints_agree']]
    if disagreement:
        write_csv(STATE / 'disagreement_images.csv', disagreement)
    result = {'phase': 'completed', 'epochs': list(TARGETS), 'prediction_summary': summary,
              'pairwise_comparison': pairwise, 'all4_agree_count': len(comparisons) - len(disagreement),
              'any_disagreement_count': len(disagreement), 'test_accuracy_known': False,
              'threshold': 0.5, 'distribution_used_to_select_models_or_thresholds': False,
              'original_parent_training_undisturbed': True, 'automatic_upload': False,
              'competition': 'https://www.kaggle.com/competitions/ai-generated-image-detection'}
    save_json(STATE / 'comparison.json', result)
    lines = ['# 原生512模型：31 / 46 / 56 / 96轮测试预测分布', '',
             '候选点按用户请求固定；测试仅推理，无真实标签，无自动上传。第56轮使用原始存档，其余通过一次原150轮计划的前96轮重放恢复。', '',
             '| 轮次 | 原开发准确率 | 预测真实 | 预测AI | AI比例 | 平均AI概率 | 0.4–0.6概率图数 |', '|---|---:|---:|---:|---:|---:|---:|']
    for row in summary:
        lines.append(f"| {row['epoch']} | {row['dev_accuracy']:.2%} | {row['predicted_real_count']} | {row['predicted_AI_count']} | {row['predicted_AI_fraction']:.1%} | {row['mean_AI_probability']:.4f} | {row['probability_0_4_to_0_6']} |")
    lines.extend(['', '| 轮次对 | 不同预测数 | 真实→AI | AI→真实 |', '|---|---:|---:|---:|'])
    for row in pairwise:
        lines.append(f"| {row['first_epoch']} vs {row['second_epoch']} | {row['different_predictions']} | {row['real_to_AI']} | {row['AI_to_real']} |")
    lines.extend(['', f"四个点完全一致：{result['all4_agree_count']}张；存在分歧：{result['any_disagreement_count']}张。", '',
                  '这些是预测分布，不是测试准确率。不能因为预测类别接近某一比例，就判断模型更好或据此调阈值。',
                  '恢复真实性：replay_verification.json与逐轮差异表；第56轮另比较原始和重放模型张量哈希。缺失的原始早期权重不能直接做原始权重哈希比较。',
                  '每个epoch目录包含逐图logit/概率、独立重放记录和可手动提交的CSV。'])
    (STATE / '预测分布对比.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    save_json(FOLDER / 'result.json', {'state': 'completed_requested_checkpoint_recovery_and_prediction', 'comparison': str((STATE / 'comparison.json').relative_to(ROOT))})
    status('completed', **{key: value for key, value in result.items() if key != 'phase'})
    event('all_requested_predictions_completed', distribution=summary, all4_agree_count=result['all4_agree_count'])


def main():
    prepare()
    if (STATE / 'comparison.json').exists():
        event('comparison_already_complete')
        return
    stop = threading.Event()
    thread = threading.Thread(target=monitor, args=(stop,), daemon=True)
    thread.start()
    try:
        wait_for_idle()
        memory.configure()
        configuration = verify_sources()
        recover_checkpoints(configuration)
        predictions = predict_candidates()
        summarize(predictions)
    except Exception as error:
        status('failed', error=repr(error), traceback=traceback.format_exc(), no_automatic_retry=True)
        event('failed', error=repr(error))
        raise
    finally:
        stop.set()
        thread.join(timeout=2)


if __name__ == '__main__':
    main()

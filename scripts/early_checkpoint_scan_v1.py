import argparse
from collections import Counter
from contextlib import redirect_stdout
from datetime import datetime
import gc
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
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
from scipy.special import expit
import torch

import full_image_v1_memory as runtime
from audit_competition_update import read_csv, require, save_json, write_csv
from canonical95 import run_lock
from src import train as legacy
from src.data import file_sha256
from src.models import build_model


STATE = ROOT / 'research/early_checkpoint_scan_v1_20261126'
RUN = ROOT / 'runs/FI1R1_early015_030_s17'
PARENT = ROOT / 'runs/FI1R1_npr_full512_history_s17'
EPOCHS = tuple(range(15, 31))
BASE_CHECKPOINT = legacy.atomic_checkpoint
BASE_JSON = legacy.atomic_json
EXPECTED = {}


class RequestedTrainingComplete(Exception):
    pass


def timestamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def status(phase, **values):
    save_json(STATE / 'status.json', {'phase': phase, 'at': timestamp(), 'pid': os.getpid(), **values})


def event(name, **values):
    record = {'event': name, 'at': timestamp(), **values}
    with (STATE / 'events.jsonl').open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + '\n')
    print(json.dumps(record, ensure_ascii=False), flush=True)


def state_digest(state):
    digest = hashlib.sha256()
    for name, value in state.items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def prepare():
    global EXPECTED
    contract = json.loads((STATE / 'contract.json').read_text(encoding='utf-8'))
    require(contract['stop_epoch'] == 30 and contract['saved_epochs'] == list(EPOCHS)
            and contract['learning_rate_horizon_epochs'] == 150, 'Registered training scope differs')
    records = [json.loads(line) for line in (PARENT / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()]
    EXPECTED = {row['epoch']: row for row in records if row['epoch'] <= 30}
    require(list(EXPECTED) == list(range(1, 31)), 'Original early metric records missing')
    parent_config = json.loads((PARENT / 'config.json').read_text(encoding='utf-8'))
    for relative, expected in parent_config['source_and_dataset_hashes'].items():
        require(file_sha256(ROOT / relative) == expected, 'Original source or data changed: ' + relative)
    environment = json.loads((PARENT / 'environment.json').read_text(encoding='utf-8'))
    require(environment['python'] == sys.version and environment['torch'] == torch.__version__, 'Training runtime differs')
    cache_receipt = json.loads((runtime.experiment.current.STATE / 'rgb_cache.json').read_text(encoding='utf-8'))
    require(file_sha256(runtime.experiment.current.CACHE) == cache_receipt['cache_sha256'], 'Lossless RGB cache changed')
    configuration = {**parent_config, 'run_id': RUN.name, 'execution_stop_epoch': 30, 'archive_epochs': list(EPOCHS)}
    configuration['source_and_dataset_hashes'] = {**parent_config['source_and_dataset_hashes'],
        str(Path(__file__).relative_to(ROOT)): file_sha256(Path(__file__)),
        str((STATE / 'contract.json').relative_to(ROOT)): file_sha256(STATE / 'contract.json')}
    config_path = STATE / 'configuration.json'
    require(not config_path.exists() or json.loads(config_path.read_text(encoding='utf-8')) == configuration,
            'Existing early-scan configuration differs')
    save_json(config_path, configuration)
    (STATE / 'checkpoints').mkdir(exist_ok=True)
    save_json(STATE / 'preflight.json', {'passed': True, 'configuration_sha256': file_sha256(config_path),
              'original_initialization_sha256': environment['initial_weights_sha256'],
              'source_and_data_verified': True, 'RGB_cache_verified': True, 'split': parent_config['manifest'],
              'original150epoch_learning_rate_unchanged': True, 'actual_stop_epoch': 30,
              'save_epochs': list(EPOCHS), 'batch32_and_input512_unchanged': True,
              'no_pretrained_or_existing_model_initialization': True,
              'scope': 'One deterministic random-initialized prefix rerun to recover early checkpoints; not an independent replication'})
    return configuration


def compare_record(record):
    expected = EXPECTED[record['epoch']]
    require(record['sample_order_sha256'] == expected['sample_order_sha256'] and
            record['train_images'] == expected['train_images'] == 5600, 'Original order or exposure differs')
    differences = {'epoch': record['epoch']}
    for name in ('train_accuracy', 'train_bce', 'train_loss', 'learning_rate'):
        differences[name] = abs(record[name] - expected[name])
        require(math.isclose(record[name], expected[name], rel_tol=1e-6, abs_tol=1e-7), 'Training prefix differs: ' + name)
    for name in ('accuracy', 'bce', 'real_recall', 'fake_recall', 'auc'):
        differences['dev_' + name] = abs(record['dev'][name] - expected['dev'][name])
        require(math.isclose(record['dev'][name], expected['dev'][name], rel_tol=1e-6, abs_tol=1e-7), 'Development prefix differs: ' + name)
    return differences


def checkpoint_hook(path, saved):
    BASE_CHECKPOINT(path, saved)
    if Path(path) != RUN / 'last.pt':
        return
    epoch = saved['epoch']
    compare_record(saved['record'])
    require(saved['global_step'] == epoch * 175, 'Optimizer update count differs')
    if epoch == 1:
        require(all(bool(torch.isfinite(value).all()) for value in saved['model'].values()), 'Nonfinite first-epoch weights')
        save_json(STATE / 'first_epoch_review.json', {'passed': True, 'epoch': 1, 'updates': saved['global_step'],
                  'finite_weights': True, 'training_originals': saved['record']['train_images'],
                  'dev_originals': saved['record']['dev']['images'], 'metrics_match_original': True,
                  'first_epoch_seconds': saved['record']['epoch_seconds']})
    if epoch not in EPOCHS:
        return
    target = STATE / f'checkpoints/epoch{epoch:03d}.pt'
    require(not target.exists(), 'Refusing to replace an already archived epoch')
    BASE_CHECKPOINT(target, {'model': saved['model'], 'epoch': epoch, 'global_step': saved['global_step'],
                    'record': saved['record'], 'config': json.loads((STATE / 'configuration.json').read_text(encoding='utf-8')),
                    'split_sha256': saved['split_sha256'], 'source_hashes': saved['source_hashes'],
                    'original_learning_rate_horizon_epochs': 150, 'actual_requested_stop_epoch': 30})
    save_json(STATE / f'checkpoints/epoch{epoch:03d}_verification.json', {'epoch': epoch,
              'checkpoint_sha256': file_sha256(target), 'model_state_sha256': state_digest(saved['model']),
              'record_matches_original': True, 'original_epoch_tensor_comparison_available': False})


def status_hook(path, value):
    BASE_JSON(path, value)
    if Path(path) != RUN / 'status.json':
        return
    status('training', training_status=value, requested_stop_epoch=30)
    if value.get('phase') == 'epoch_complete' and value['epoch'] == 30:
        raise RequestedTrainingComplete()


def train(configuration, resume):
    if (STATE / 'training_verification.json').exists():
        require(json.loads((STATE / 'training_verification.json').read_text(encoding='utf-8'))['passed'], 'Previous training did not pass')
        return
    existing = (RUN / 'config.json').exists()
    require(not existing or resume, 'Partial run exists; explicit --resume required')
    experiment = runtime.experiment
    legacy.ImageDataset = experiment.FullImages
    legacy.BalancedBatchSampler = experiment.parent.HistorySampler
    legacy.read_split = experiment.current.read_split
    legacy.evaluate = experiment.current.evaluate_fp32
    legacy.atomic_checkpoint = checkpoint_hook
    legacy.atomic_json = status_hook
    event('training_started', stop_epoch=30, learning_rate_horizon=150, saved_epochs=list(EPOCHS), resume=resume)
    try:
        with run_lock(RUN), (STATE / 'training_console.log').open('a', encoding='utf-8') as console, redirect_stdout(console):
            try:
                legacy.run(configuration, ROOT, resume)
            except RequestedTrainingComplete:
                pass
    finally:
        legacy.atomic_checkpoint = BASE_CHECKPOINT
        legacy.atomic_json = BASE_JSON
    records = [json.loads(line) for line in (RUN / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()]
    require(len(records) == 30, 'Requested thirty-epoch budget not completed')
    differences = [compare_record(record) for record in records]
    write_csv(STATE / 'per_epoch_replay_differences.csv', differences)
    first = json.loads((PARENT / 'environment.json').read_text(encoding='utf-8'))
    second = json.loads((RUN / 'environment.json').read_text(encoding='utf-8'))
    require(first['initial_weights_sha256'] == second['initial_weights_sha256'], 'Random initialization changed')
    require(all((STATE / f'checkpoints/epoch{epoch:03d}.pt').exists() for epoch in EPOCHS), 'Requested snapshot missing')
    save_json(STATE / 'training_verification.json', {'passed': True, 'actual_epochs': 30, 'updates': 5250,
              'schedule_horizon_epochs': 150, 'initialization_identical': True, 'original_orders_and_metrics_verified': True,
              'max_metric_difference': max(value for row in differences for key, value in row.items() if key != 'epoch'),
              'original_early_tensors_not_archived': True, 'saved_epochs': list(EPOCHS),
              'training_wall_seconds': records[-1]['wall_seconds'], 'first_epoch_seconds': records[0]['epoch_seconds']})
    BASE_JSON(RUN / 'result.json', {'state': 'completed_requested30epoch_prefix', 'epochs': 30, 'updates': 5250,
              'learning_rate_horizon_epochs': 150, 'training_verification': str((STATE / 'training_verification.json').relative_to(ROOT))})
    BASE_JSON(RUN / 'status.json', {'state': 'completed_requested30epoch_prefix', 'epoch': 30, 'at': timestamp()})
    gc.collect()
    torch.cuda.empty_cache()
    event('training_completed', actual_epochs=30, checkpoint_count=16)


def predict_all():
    experiment = runtime.experiment
    parent = experiment.parent
    dev = experiment.current.read_split(experiment.current.MANIFEST, 'dev')
    by_id = {row['image_id']: row for row in dev}
    panel_ids = json.loads((parent.STATE / 'panels.json').read_text(encoding='utf-8'))['dev']
    panel = [by_id[identity] for identity in panel_ids]
    require(Counter(int(row['label']) for row in panel) == {0: 128, 1: 128}, 'Labeled panel changed')
    conditions = ('raw', *parent.BOUNDARIES)
    requests = [(row, condition) for condition in conditions for row in panel]
    tests = read_csv(experiment.current.STATE / 'test_manifest.csv')
    template = read_csv(experiment.DATA / 'sample_submission.csv')
    require(len(template) == len(tests) == 1000 and [row['image_id'] for row in tests] ==
            [row['image_id'] for row in template], 'Official test template differs')
    freeze = {'epochs': list(EPOCHS), 'checkpoints': {
              str(epoch): {'path': str((STATE / f'checkpoints/epoch{epoch:03d}.pt').relative_to(ROOT)),
                           'sha256': file_sha256(STATE / f'checkpoints/epoch{epoch:03d}.pt')} for epoch in EPOCHS},
              'threshold': 0.5, 'geometry': 'One original RGB512 image', 'strict_FP32': True, 'TF32': False,
              'test_template_sha256': file_sha256(experiment.DATA / 'sample_submission.csv'),
              'one_full_test_pass_per_checkpoint': True, 'prediction_distribution_used_for_selection': False}
    freeze_path = STATE / 'freeze_before_test.json'
    require(not freeze_path.exists() or json.loads(freeze_path.read_text(encoding='utf-8')) == freeze, 'Frozen candidates changed')
    save_json(freeze_path, freeze)
    summaries = []
    outputs = {}
    for epoch in EPOCHS:
        status('evaluation_and_test_inference', epoch=epoch, completed_candidates=len(summaries), total_candidates=16)
        directory = STATE / f'epoch{epoch:03d}'
        directory.mkdir(exist_ok=True)
        if (directory / 'verification.json').exists():
            receipt = json.loads((directory / 'verification.json').read_text(encoding='utf-8'))
            require(receipt['checkpoint_sha256'] == freeze['checkpoints'][str(epoch)]['sha256'], 'Existing inference checkpoint differs')
            summaries.append(receipt['summary'])
            outputs[epoch] = read_csv(directory / 'test_predictions.csv')
            continue
        experiment.strict_setup()
        saved = torch.load(STATE / f'checkpoints/epoch{epoch:03d}.pt', map_location='cpu', weights_only=False)
        require(saved['epoch'] == epoch, 'Checkpoint epoch mismatch')
        model = build_model('npr').cuda()
        model.load_state_dict(saved['model'], strict=True)
        labeled = experiment.predict(model, experiment.FullEvaluation(requests))
        repeat = experiment.predict(model, experiment.FullEvaluation(requests[:16]), forward_batch=8)
        difference = max(abs(first['logit'] - second['logit']) for first, second in zip(labeled[:16], repeat))
        require(difference <= 1e-4 and [row['prediction'] for row in labeled[:16]] ==
                [row['prediction'] for row in repeat], 'Labeled precision replay differs')
        require([(row['image_id'], row['condition']) for row in labeled] ==
                [(row['image_id'], condition) for row, condition in requests], 'Dev aggregation/order differs')
        metrics = parent.summarize(labeled)
        write_csv(directory / 'dev_diagnostic_predictions.csv', labeled)
        predictions = experiment.predict(model, experiment.FullTest(tests))
        require([row['image_id'] for row in predictions] == [row['image_id'] for row in template] and
                len({row['image_id'] for row in predictions}) == 1000, 'Test ID/order/count differs')
        require(all(row['label'] == -1 and row['view_count'] == 1 and np.isfinite(row['logit']) for row in predictions),
                'Unexpected label, geometry or nonfinite output')
        write_csv(directory / 'test_predictions.csv', predictions)
        submission = directory / f'submission_early_full512_epoch{epoch:03d}_s17.csv'
        write_csv(submission, [{'image_id': row['image_id'], 'label': row['prediction']} for row in predictions])
        counts = Counter(int(row['prediction']) for row in predictions)
        probabilities = np.asarray([row['probability'] for row in predictions])
        summary = {'epoch': epoch, 'train_accuracy': saved['record']['train_accuracy'],
                   'native_dev_accuracy': saved['record']['dev']['accuracy'], 'native_dev_bce': saved['record']['dev']['bce'],
                   'boundary_mean_accuracy': float(np.mean([metrics[name]['accuracy'] for name in parent.BOUNDARIES])),
                   'boundary_mean_bce': float(np.mean([metrics[name]['bce'] for name in parent.BOUNDARIES])),
                   'boundary_worst_class_recall': min(metrics[name][key] for name in parent.BOUNDARIES for key in ('real_recall', 'fake_recall')),
                   'predicted_real': counts[0], 'predicted_AI': counts[1], 'mean_AI_probability': float(probabilities.mean()),
                   'median_AI_probability': float(np.median(probabilities)), 'submission': str(submission.relative_to(ROOT))}
        save_json(directory / 'verification.json', {'passed': True, 'epoch': epoch,
                  'checkpoint_sha256': freeze['checkpoints'][str(epoch)]['sha256'],
                  'submission': str(submission.relative_to(ROOT)), 'submission_sha256': file_sha256(submission),
                  'test_predictions_sha256': file_sha256(directory / 'test_predictions.csv'),
                  'dev_predictions_sha256': file_sha256(directory / 'dev_diagnostic_predictions.csv'),
                  'rows': 1000, 'threshold': 0.5, 'one_full_test_pass': True,
                  'labeled_small_forward_replay_max_difference': difference, 'development_conditions': metrics,
                  'summary': summary, 'competition_accuracy': None, 'automatic_upload': False})
        summaries.append(summary)
        outputs[epoch] = predictions
        del model, saved
        gc.collect()
        torch.cuda.empty_cache()
    write_csv(STATE / 'candidate_summary.csv', summaries)
    comparisons = []
    for index, reference in enumerate(outputs[15]):
        row = {'image_id': reference['image_id']}
        labels = []
        for epoch in EPOCHS:
            prediction = outputs[epoch][index]
            labels.append(int(prediction['prediction']))
            row[f'epoch{epoch:03d}_prediction'] = int(prediction['prediction'])
            row[f'epoch{epoch:03d}_AI_probability'] = float(prediction['probability'])
        row['all16_agree'] = len(set(labels)) == 1
        comparisons.append(row)
    write_csv(STATE / 'per_image_comparison.csv', comparisons)
    shortlist = dict.fromkeys([min(summaries, key=lambda row: (row['native_dev_bce'], row['epoch']))['epoch'],
                              min(summaries, key=lambda row: (row['boundary_mean_bce'], row['epoch']))['epoch'], 20])
    save_json(STATE / 'local_shortlist.json', {'epochs': list(shortlist),
              'native_dev_minBCE_epoch': min(summaries, key=lambda row: (row['native_dev_bce'], row['epoch']))['epoch'],
              'boundary_minBCE_epoch': min(summaries, key=lambda row: (row['boundary_mean_bce'], row['epoch']))['epoch'],
              'registered_epoch20_control': True, 'uses_test_predictions_or_balance': False,
              'purpose': 'Exploratory labeled-development shortlist plus a preregistered early control; not a known best test checkpoint',
              'test_accuracy_known': False, 'existing_epoch31_0_669_reference_unchanged': True})
    return summaries, comparisons


def review_and_report(summaries, comparisons):
    manifest = {row['image_id']: row for row in read_csv(runtime.experiment.current.MANIFEST)}
    template = read_csv(runtime.experiment.DATA / 'sample_submission.csv')
    for epoch in EPOCHS:
        directory = STATE / f'epoch{epoch:03d}'
        receipt = json.loads((directory / 'verification.json').read_text(encoding='utf-8'))
        submitted = read_csv(ROOT / receipt['submission'])
        predicted = read_csv(directory / 'test_predictions.csv')
        require(file_sha256(ROOT / receipt['submission']) == receipt['submission_sha256'] and
                file_sha256(directory / 'test_predictions.csv') == receipt['test_predictions_sha256'], 'Export identity mismatch')
        require(len(submitted) == len(predicted) == 1000 and [row['image_id'] for row in submitted] ==
                [row['image_id'] for row in template] == [row['image_id'] for row in predicted], 'Export order/count mismatch')
        require(all(row['label'] in {'0', '1'} and int(row['label']) == int(float(prediction['logit']) >= 0) and
                    abs(float(prediction['probability']) - expit(float(prediction['logit']))) < 1e-12 and
                    int(prediction['label']) == -1 for row, prediction in zip(submitted, predicted)), 'Export threshold/probability mismatch')
        labeled = read_csv(directory / 'dev_diagnostic_predictions.csv')
        require(file_sha256(directory / 'dev_diagnostic_predictions.csv') == receipt['dev_predictions_sha256'] and
                all(manifest[row['image_id']]['split'] == 'dev' and manifest[row['image_id']]['label'] == row['label']
                    for row in labeled), 'Dev identity or role mismatch')
        for condition, stored in receipt['development_conditions'].items():
            selected = [row for row in labeled if row['condition'] == condition]
            logits = np.asarray([float(row['logit']) for row in selected])
            labels = np.asarray([int(row['label']) for row in selected])
            require(len(selected) == 256 and np.isfinite(logits).all(), 'Dev panel count or finite check failed')
            require(abs(float(np.mean((logits >= 0) == labels)) - stored['accuracy']) < 1e-12 and
                    abs(float(np.mean(np.logaddexp(0, logits) - labels * logits)) - stored['bce']) < 1e-10,
                    'Independent dev metric recomputation failed')
    training = json.loads((STATE / 'training_verification.json').read_text(encoding='utf-8'))
    shortlist = json.loads((STATE / 'local_shortlist.json').read_text(encoding='utf-8'))
    storage = sum(path.stat().st_size for path in (STATE / 'checkpoints').glob('*.pt'))
    save_json(STATE / 'independent_review.json', {'passed': True, 'candidate_count': 16, 'submission_rows_each': 1000,
              'all_requested_epochs_present': True, 'checkpoint_hashes': {str(epoch): file_sha256(STATE / f'checkpoints/epoch{epoch:03d}.pt') for epoch in EPOCHS},
              'independent_CSV_order_threshold_probability_and_dev_metric_checks_passed': True,
              'test_read_for_inference_only': True, 'test_passes_per_checkpoint': 1,
              'snapshot_storage_bytes': storage, 'all16_agree': sum(row['all16_agree'] for row in comparisons),
              'competition_accuracy_known': False, 'incumbent_epoch31_accuracy': 0.669,
              'no_automatic_submission': True, 'B1_started': False})
    lines = ['# 早期15—30轮权重与预测', '',
             '按原seed17、骨干、处理配额、原图顺序、batch32和150轮学习率轨迹重新初始化运行前30轮；保存15—30轮16份轻量快照。不是把余弦学习率压缩为30轮，不作为独立复现实验。', '',
             f"30轮逐轮指标与原记录核对通过；训练计时{training['training_wall_seconds'] / 60:.2f}分钟。快照总计{storage / 1024 ** 2:.2f}MiB，最新完整恢复点另存于runs/{RUN.name}/last.pt。", '',
             '| 轮次 | 原图开发Acc | 原图开发BCE | 两边界平均BCE | 预测真实 | 预测AI |', '|---|---:|---:|---:|---:|---:|']
    lines.extend(f"| {row['epoch']} | {row['native_dev_accuracy']:.2%} | {row['native_dev_bce']:.4f} | {row['boundary_mean_bce']:.4f} | {row['predicted_real']} | {row['predicted_AI']} |" for row in summaries)
    lines.extend(['', f"本地短名单：{shortlist['epochs']}。原图最低BCE对应{shortlist['native_dev_minBCE_epoch']}轮，边界最低BCE对应{shortlist['boundary_minBCE_epoch']}轮；20轮是提前固定的早期对照。短名单仅来自标注开发指标和预先指定对照，没有用测试预测比例或标签。", '',
                  '16份测试CSV均完成1000行、模板顺序、阈值0.5和概率核验。每份权重只做一遍完整测试推理；数值分批重放使用开发图片，不重复全测试。', '',
                  '测试没有标签，这些预测不能决定哪一轮准确率最高。所有测试准确率未知，已反馈第31轮0.669仍作为当前参照；不自动上传16次，不通过相邻排行榜分数搜索权重或按50/50预测比例筛选。', '',
                  f"全部16轮判断一致的图片数为{sum(row['all16_agree'] for row in comparisons)}。逐图预测差异仅作冻结后描述，不推断逐图测试标签。", '',
                  '开发及原始来源已被反复讨论，不能称独立外部验证。15—30轮原始张量未曾归档，因此本次验证包括初始化、原图顺序、逐轮训练/开发指标一致，不能声称与不存在的原始快照逐字节比对。', '',
                  '各epoch目录内有权重验证、开发诊断、测试预测和submission_early_full512_epochXXX_s17.csv；总表candidate_summary.csv、local_shortlist.json、independent_review.json。旧模型、旧源码、全部旧提交保留；没有B1、多种子、外部图像、预训练或测试训练。'])
    (STATE / '早期权重与预测汇总.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    save_json(STATE / 'handoff.json', {'state': 'completed_16_early_checkpoints_and_predictions_verified',
              'report': str((STATE / '早期权重与预测汇总.md').relative_to(ROOT)), 'shortlist': shortlist,
              'next_action': 'Review labeled-development shortlist and curve; no automatic uploads or further training. Competition scores remain unknown.',
              'current_reference_epoch31_score': 0.669, 'B1_paused': True})
    status('completed', saved_checkpoints=16, verified_test_submissions=16, local_shortlist=shortlist['epochs'])
    event('completed', saved_checkpoints=16, local_shortlist=shortlist['epochs'], report=str(STATE / '早期权重与预测汇总.md'))


def monitor(stop):
    while not stop.wait(1200):
        try:
            gpu = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader'],
                                 capture_output=True, text=True, timeout=10).stdout.strip()
            record = {'at': timestamp(), 'status': json.loads((STATE / 'status.json').read_text(encoding='utf-8')),
                      'gpu': gpu, 'free_RAM_GiB': psutil.virtual_memory().available / 1024 ** 3}
            with (STATE / 'monitor_20min.jsonl').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + '\n')
        except Exception as error:
            event('monitor_error', error=repr(error))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true')
    arguments = parser.parse_args()
    runtime.configure()
    with run_lock(STATE / 'queue'):
        stop = threading.Event()
        monitor_thread = threading.Thread(target=monitor, args=(stop,), daemon=True)
        monitor_thread.start()
        try:
            if (STATE / 'independent_review.json').exists():
                require(json.loads((STATE / 'independent_review.json').read_text(encoding='utf-8'))['passed'], 'Prior review failed')
                event('already_completed')
                return
            configuration = prepare()
            train(configuration, arguments.resume)
            summaries, comparisons = predict_all()
            review_and_report(summaries, comparisons)
        except Exception as error:
            status('failed', error=repr(error), traceback=traceback.format_exc(), no_automatic_retry=True)
            raise
        finally:
            stop.set()
            monitor_thread.join(timeout=2)


if __name__ == '__main__':
    main()

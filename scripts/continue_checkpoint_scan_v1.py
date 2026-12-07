from collections import Counter
from contextlib import redirect_stdout
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import traceback


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import numpy as np
from scipy.special import expit
import torch

import early_checkpoint_scan_v1 as previous
from audit_competition_update import read_csv, require, save_json, write_csv
from canonical95 import run_lock
from src import train as legacy
from src.data import file_sha256
from src.models import build_model


STATE = ROOT / 'research/continue_checkpoint_scan_v1_20261126'
RUN = ROOT / 'runs/FI1R1_continue031_040_s17'
PARENT = ROOT / 'runs/FI1R1_early015_030_s17'
ORIGINAL = ROOT / 'runs/FI1R1_npr_full512_history_s17'
KNOWN31 = ROOT / 'research/full512_epoch_comparison_20261125'
EPOCHS = tuple(range(31, 41))
BASE_CHECKPOINT = legacy.atomic_checkpoint
BASE_JSON = legacy.atomic_json


class RequestedContinuationComplete(Exception):
    pass


def training_state_digest(saved):
    digest = hashlib.sha256()

    def visit(value):
        digest.update(type(value).__name__.encode())
        if isinstance(value, torch.Tensor):
            digest.update(str(value.dtype).encode())
            digest.update(str(tuple(value.shape)).encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(value, np.ndarray):
            digest.update(str(value.dtype).encode())
            digest.update(str(value.shape).encode())
            digest.update(value.tobytes())
        elif isinstance(value, dict):
            for key, entry in value.items():
                visit(key)
                visit(entry)
        elif isinstance(value, (list, tuple)):
            for entry in value:
                visit(entry)
        else:
            digest.update(repr(value).encode())

    for name in ('model', 'optimizer', 'scaler', 'epoch', 'global_step', 'best', 'rng', 'loader_rng', 'record', 'wall_seconds'):
        visit(name)
        visit(saved[name])
    return digest.hexdigest()


def prepare():
    contract = json.loads((STATE / 'contract.json').read_text(encoding='utf-8'))
    require(contract['saved_epochs'] == list(EPOCHS) and contract['resume_epoch'] == 30 and
            contract['stop_epoch'] == 40 and contract['learning_rate_horizon_epochs'] == 150, 'Continuation scope differs')
    parent_config = json.loads((PARENT / 'config.json').read_text(encoding='utf-8'))
    for relative, expected in parent_config['source_and_dataset_hashes'].items():
        require(file_sha256(ROOT / relative) == expected, 'Frozen parent dependency changed: ' + relative)
    environment = json.loads((PARENT / 'environment.json').read_text(encoding='utf-8'))
    require(environment['python'] == sys.version and environment['torch'] == torch.__version__, 'Resume runtime differs')
    cache_receipt = json.loads((previous.runtime.experiment.current.STATE / 'rgb_cache.json').read_text(encoding='utf-8'))
    require(file_sha256(previous.runtime.experiment.current.CACHE) == cache_receipt['cache_sha256'], 'RGB cache identity differs')
    previous.EXPECTED = {row['epoch']: row for row in [json.loads(line) for line in
                         (ORIGINAL / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()] if row['epoch'] <= 40}
    require(list(previous.EXPECTED) == list(range(1, 41)), 'Original40epoch records missing')
    configuration = {**parent_config, 'run_id': RUN.name, 'execution_stop_epoch': 40,
                     'archive_epochs': list(EPOCHS), 'continuation_from_epoch': 30}
    configuration['source_and_dataset_hashes'] = {**parent_config['source_and_dataset_hashes'],
        str(Path(__file__).relative_to(ROOT)): file_sha256(Path(__file__)),
        str((STATE / 'contract.json').relative_to(ROOT)): file_sha256(STATE / 'contract.json'),
        str((PARENT / 'last.pt').relative_to(ROOT)): file_sha256(PARENT / 'last.pt')}
    path = STATE / 'configuration.json'
    require(not path.exists() or json.loads(path.read_text(encoding='utf-8')) == configuration, 'Continuation configuration changed')
    save_json(path, configuration)
    (STATE / 'checkpoints').mkdir(exist_ok=True)
    if not (STATE / 'resume_bridge.json').exists():
        require(not (RUN / 'last.pt').exists(), 'Unregistered continuation checkpoint already exists')
        saved = torch.load(PARENT / 'last.pt', map_location='cpu', weights_only=False)
        require(saved['epoch'] == 30 and saved['global_step'] == 5250, 'Expected complete epoch30 state')
        parent_config_hash = hashlib.sha256(json.dumps(parent_config, sort_keys=True).encode()).hexdigest()
        require(saved['config_sha256'] == parent_config_hash, 'Parent checkpoint/config identity differs')
        snapshot = json.loads((ROOT / 'research/early_checkpoint_scan_v1_20261126/checkpoints/epoch030_verification.json').read_text(encoding='utf-8'))
        require(previous.state_digest(saved['model']) == snapshot['model_state_sha256'], 'Resume model differs from frozen epoch30 snapshot')
        require(all(key in saved for key in ('optimizer', 'scaler', 'rng', 'loader_rng')), 'Incomplete training state')
        state_hash = training_state_digest(saved)
        bridge = copy.deepcopy(saved)
        bridge['config_sha256'] = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
        require(training_state_digest(bridge) == state_hash, 'Training state changed while rebinding run identity')
        RUN.mkdir(parents=True, exist_ok=True)
        BASE_CHECKPOINT(RUN / 'last.pt', bridge)
        restored = torch.load(RUN / 'last.pt', map_location='cpu', weights_only=False)
        require(training_state_digest(restored) == state_hash, 'Serialized resume state changed')
        parent_log = [json.loads(line) for line in (PARENT / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()]
        require(len(parent_log) == 30, 'Parent log is not complete30epochs')
        (RUN / 'metrics.jsonl').write_text('\n'.join(json.dumps(row, ensure_ascii=False) for row in parent_log) + '\n', encoding='utf-8')
        if (PARENT / 'best.pt').exists():
            BASE_CHECKPOINT(RUN / 'best.pt', torch.load(PARENT / 'best.pt', map_location='cpu', weights_only=False))
        save_json(STATE / 'resume_bridge.json', {'passed': True, 'source_checkpoint': str((PARENT / 'last.pt').relative_to(ROOT)),
                  'source_checkpoint_sha256': file_sha256(PARENT / 'last.pt'),
                  'bridge_checkpoint_sha256_before_training': file_sha256(RUN / 'last.pt'),
                  'training_state_sha256': state_hash, 'resumed_epoch': 30, 'resumed_updates': 5250,
                  'optimizer_scaler_model_RNG_loader_RNG_identical': True,
                  'only_checkpoint_field_changed': 'config_sha256 for explicit new output-directory/run metadata',
                  'inherited_30epoch_log_preserved': True, 'new_optimizer_updates_requested': 1750})
    return configuration


def checkpoint_hook(path, saved):
    BASE_CHECKPOINT(path, saved)
    if Path(path) != RUN / 'last.pt':
        return
    epoch = saved['epoch']
    require(epoch in EPOCHS and saved['global_step'] == 175 * epoch, 'Continuation epoch/update budget differs')
    previous.compare_record(saved['record'])
    digest = previous.state_digest(saved['model'])
    if epoch == 31:
        known = json.loads((KNOWN31 / 'checkpoints/epoch031_verification.json').read_text(encoding='utf-8'))
        require(digest == known['model_state_sha256'], 'Resumed31 tensors differ from known31 checkpoint')
        save_json(STATE / 'first_resumed_epoch_review.json', {'passed': True, 'epoch': 31,
                  'global_step': 5425, 'new_updates': 175, 'metrics_match_original': True,
                  'model_tensors_match_known31': True, 'model_state_sha256': digest})
    target = STATE / f'checkpoints/epoch{epoch:03d}.pt'
    require(not target.exists(), 'Refusing to overwrite an archived continuation epoch')
    BASE_CHECKPOINT(target, {'model': saved['model'], 'epoch': epoch, 'global_step': saved['global_step'],
                    'record': saved['record'], 'config': json.loads((STATE / 'configuration.json').read_text(encoding='utf-8')),
                    'split_sha256': saved['split_sha256'], 'source_hashes': saved['source_hashes'],
                    'original_learning_rate_horizon_epochs': 150, 'actual_requested_stop_epoch': 40})
    save_json(STATE / f'checkpoints/epoch{epoch:03d}_verification.json', {'epoch': epoch,
              'checkpoint_sha256': file_sha256(target), 'model_state_sha256': digest,
              'record_matches_original': True, 'known31_tensor_comparison_passed': True if epoch == 31 else None})


def status_hook(path, value):
    BASE_JSON(path, value)
    if Path(path) != RUN / 'status.json':
        return
    previous.status('continuation_training', training_status=value, requested_stop_epoch=40)
    if value.get('phase') == 'epoch_complete' and value['epoch'] == 40:
        raise RequestedContinuationComplete()


def train(configuration):
    if (STATE / 'training_verification.json').exists():
        require(json.loads((STATE / 'training_verification.json').read_text(encoding='utf-8'))['passed'], 'Existing continuation verification failed')
        return
    experiment = previous.runtime.experiment
    legacy.ImageDataset = experiment.FullImages
    legacy.BalancedBatchSampler = experiment.parent.HistorySampler
    legacy.read_split = experiment.current.read_split
    legacy.evaluate = experiment.current.evaluate_fp32
    legacy.atomic_checkpoint = checkpoint_hook
    legacy.atomic_json = status_hook
    previous.event('continuation_started', start_epoch=31, stop_epoch=40, learning_rate_horizon=150)
    try:
        with run_lock(RUN), (STATE / 'training_console.log').open('a', encoding='utf-8') as console, redirect_stdout(console):
            try:
                legacy.run(configuration, ROOT, True)
            except RequestedContinuationComplete:
                pass
    finally:
        legacy.atomic_checkpoint = BASE_CHECKPOINT
        legacy.atomic_json = BASE_JSON
    records = [json.loads(line) for line in (RUN / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()]
    require([row['epoch'] for row in records] == list(range(1, 41)), 'Continuation log has wrong epochs')
    differences = [previous.compare_record(row) for row in records]
    write_csv(STATE / 'per_epoch_replay_differences.csv', differences)
    require(all((STATE / f'checkpoints/epoch{epoch:03d}.pt').exists() for epoch in EPOCHS), 'Continuation snapshot missing')
    parent_wall = json.loads((ROOT / 'research/early_checkpoint_scan_v1_20261126/training_verification.json').read_text(encoding='utf-8'))['training_wall_seconds']
    save_json(STATE / 'training_verification.json', {'passed': True, 'new_epochs': 10, 'start_epoch': 31, 'stop_epoch': 40,
              'new_updates': 1750, 'total_updates': 7000, 'learning_rate_horizon_epochs': 150,
              'new_training_wall_seconds': records[-1]['wall_seconds'] - parent_wall,
              'max_metric_difference': max(value for row in differences for key, value in row.items() if key != 'epoch'),
              'known31_tensors_identical': True, 'all40_order_and_metric_records_verified': True})
    BASE_JSON(RUN / 'result.json', {'state': 'completed_requested31to40_continuation', 'epoch': 40,
              'total_updates': 7000, 'new_updates': 1750, 'verification': str((STATE / 'training_verification.json').relative_to(ROOT))})
    BASE_JSON(RUN / 'status.json', {'state': 'completed_requested31to40_continuation', 'epoch': 40, 'at': previous.timestamp()})
    gc.collect()
    torch.cuda.empty_cache()
    previous.event('continuation_training_complete', new_epochs=10, saved_snapshots=10)


def infer():
    experiment = previous.runtime.experiment
    parent = experiment.parent
    dev = experiment.current.read_split(experiment.current.MANIFEST, 'dev')
    by_id = {row['image_id']: row for row in dev}
    panel_ids = json.loads((parent.STATE / 'panels.json').read_text(encoding='utf-8'))['dev']
    panel = [by_id[identity] for identity in panel_ids]
    require(Counter(int(row['label']) for row in panel) == {0: 128, 1: 128}, 'Fixed dev panel differs')
    conditions = ('raw', *parent.BOUNDARIES)
    requests = [(row, condition) for condition in conditions for row in panel]
    tests = read_csv(experiment.current.STATE / 'test_manifest.csv')
    template = read_csv(experiment.DATA / 'sample_submission.csv')
    require(len(tests) == len(template) == 1000 and [row['image_id'] for row in tests] ==
            [row['image_id'] for row in template], 'Test/template order mismatch')
    freeze = {'epochs': list(EPOCHS), 'threshold': 0.5, 'strict_FP32': True, 'TF32': False,
              'one_full_test_pass_per_checkpoint': True, 'test_template_sha256': file_sha256(experiment.DATA / 'sample_submission.csv'),
              'checkpoint_sha256': {str(epoch): file_sha256(STATE / f'checkpoints/epoch{epoch:03d}.pt') for epoch in EPOCHS},
              'no_selection_by_test_prediction_ratio': True}
    freeze_path = STATE / 'freeze_before_test.json'
    require(not freeze_path.exists() or json.loads(freeze_path.read_text(encoding='utf-8')) == freeze, 'Frozen inference identity differs')
    save_json(freeze_path, freeze)
    summaries = []
    outputs = {}
    for epoch in EPOCHS:
        previous.status('evaluation_and_test_inference', epoch=epoch, completed_candidates=len(summaries), total_candidates=10)
        directory = STATE / f'epoch{epoch:03d}'
        directory.mkdir(exist_ok=True)
        if (directory / 'verification.json').exists():
            receipt = json.loads((directory / 'verification.json').read_text(encoding='utf-8'))
            require(receipt['checkpoint_sha256'] == freeze['checkpoint_sha256'][str(epoch)], 'Existing export has wrong checkpoint')
            summaries.append(receipt['summary'])
            outputs[epoch] = read_csv(directory / 'test_predictions.csv')
            continue
        experiment.strict_setup()
        model, saved = parent.load_model(STATE / f'checkpoints/epoch{epoch:03d}.pt')
        require(saved['epoch'] == epoch, 'Loaded epoch differs')
        labeled = experiment.predict(model, experiment.FullEvaluation(requests))
        repeat = experiment.predict(model, experiment.FullEvaluation(requests[:16]), forward_batch=8)
        difference = max(abs(first['logit'] - second['logit']) for first, second in zip(labeled[:16], repeat))
        require(difference <= 1e-4 and [row['prediction'] for row in labeled[:16]] ==
                [row['prediction'] for row in repeat], 'Labeled numerical replay failed')
        metrics = parent.summarize(labeled)
        write_csv(directory / 'dev_diagnostic_predictions.csv', labeled)
        predictions = experiment.predict(model, experiment.FullTest(tests))
        require(len(predictions) == 1000 and [row['image_id'] for row in predictions] == [row['image_id'] for row in template]
                and all(row['label'] == -1 and row['view_count'] == 1 and np.isfinite(row['logit']) for row in predictions),
                'Invalid test prediction role, count or order')
        write_csv(directory / 'test_predictions.csv', predictions)
        submission = directory / f'submission_continue_full512_epoch{epoch:03d}_s17.csv'
        write_csv(submission, [{'image_id': row['image_id'], 'label': row['prediction']} for row in predictions])
        known_score = None
        if epoch == 31:
            known = json.loads((KNOWN31 / 'epoch031/verification.json').read_text(encoding='utf-8'))
            require(file_sha256(submission) == known['submission_sha256'], 'Resumed31 CSV differs from known31 submission')
            known_score = 0.669
        counts = Counter(int(row['prediction']) for row in predictions)
        summary = {'epoch': epoch, 'native_dev_accuracy': saved['record']['dev']['accuracy'],
                   'native_dev_bce': saved['record']['dev']['bce'],
                   'boundary_mean_accuracy': float(np.mean([metrics[name]['accuracy'] for name in parent.BOUNDARIES])),
                   'boundary_mean_bce': float(np.mean([metrics[name]['bce'] for name in parent.BOUNDARIES])),
                   'boundary_worst_class_recall': min(metrics[name][key] for name in parent.BOUNDARIES for key in ('real_recall', 'fake_recall')),
                   'predicted_real': counts[0], 'predicted_AI': counts[1],
                   'mean_AI_probability': float(np.mean([row['probability'] for row in predictions])),
                   'known_user_reported_competition_accuracy': known_score,
                   'submission': str(submission.relative_to(ROOT))}
        save_json(directory / 'verification.json', {'passed': True, 'epoch': epoch,
                  'checkpoint_sha256': freeze['checkpoint_sha256'][str(epoch)],
                  'submission': str(submission.relative_to(ROOT)), 'submission_sha256': file_sha256(submission),
                  'test_predictions_sha256': file_sha256(directory / 'test_predictions.csv'),
                  'dev_predictions_sha256': file_sha256(directory / 'dev_diagnostic_predictions.csv'),
                  'labeled_numerical_replay_max_difference': difference, 'development_conditions': metrics,
                  'known31_submission_identical': True if epoch == 31 else None,
                  'one_full_test_pass': True, 'summary': summary, 'automatic_upload': False})
        summaries.append(summary)
        outputs[epoch] = predictions
        del model, saved
        gc.collect()
        torch.cuda.empty_cache()
    write_csv(STATE / 'candidate_summary.csv', summaries)
    comparisons = []
    for index, reference in enumerate(outputs[31]):
        row = {'image_id': reference['image_id']}
        labels = []
        for epoch in EPOCHS:
            prediction = outputs[epoch][index]
            row[f'epoch{epoch:03d}_prediction'] = int(prediction['prediction'])
            row[f'epoch{epoch:03d}_AI_probability'] = float(prediction['probability'])
            labels.append(int(prediction['prediction']))
        row['all10_agree'] = len(set(labels)) == 1
        comparisons.append(row)
    write_csv(STATE / 'per_image_comparison.csv', comparisons)
    shortlist = list(dict.fromkeys([min(summaries, key=lambda row: (row['native_dev_bce'], row['epoch']))['epoch'],
                                    min(summaries, key=lambda row: (row['boundary_mean_bce'], row['epoch']))['epoch'], 31]))
    save_json(STATE / 'local_shortlist.json', {'epochs': shortlist, 'uses_test_predictions_or_balance': False,
              'native_dev_minBCE_epoch': min(summaries, key=lambda row: (row['native_dev_bce'], row['epoch']))['epoch'],
              'boundary_minBCE_epoch': min(summaries, key=lambda row: (row['boundary_mean_bce'], row['epoch']))['epoch'],
              'epoch31_is_known_reference': True, 'new_competition_scores_unknown': True})
    return summaries, comparisons


def review(summaries, comparisons):
    experiment = previous.runtime.experiment
    manifest = {row['image_id']: row for row in read_csv(experiment.current.MANIFEST)}
    template = read_csv(experiment.DATA / 'sample_submission.csv')
    freeze = json.loads((STATE / 'freeze_before_test.json').read_text(encoding='utf-8'))
    for epoch in EPOCHS:
        directory = STATE / f'epoch{epoch:03d}'
        receipt = json.loads((directory / 'verification.json').read_text(encoding='utf-8'))
        checkpoint = STATE / f'checkpoints/epoch{epoch:03d}.pt'
        require(file_sha256(checkpoint) == receipt['checkpoint_sha256'] == freeze['checkpoint_sha256'][str(epoch)], 'Snapshot hash mismatch')
        submitted = read_csv(ROOT / receipt['submission'])
        predicted = read_csv(directory / 'test_predictions.csv')
        require(file_sha256(ROOT / receipt['submission']) == receipt['submission_sha256'] and
                file_sha256(directory / 'test_predictions.csv') == receipt['test_predictions_sha256'], 'Prediction/export hash mismatch')
        require(len(submitted) == len(predicted) == len({row['image_id'] for row in submitted}) == 1000 and
                [row['image_id'] for row in submitted] == [row['image_id'] for row in predicted] ==
                [row['image_id'] for row in template], 'Submission ID/order/count mismatch')
        require(all(row['label'] in {'0', '1'} and int(row['label']) == int(float(prediction['logit']) >= 0)
                    and int(prediction['label']) == -1 and np.isfinite(float(prediction['logit']))
                    and abs(float(prediction['probability']) - expit(float(prediction['logit']))) <= 1e-12
                    for row, prediction in zip(submitted, predicted)), 'Submission label/threshold/probability mismatch')
        labeled = read_csv(directory / 'dev_diagnostic_predictions.csv')
        require(file_sha256(directory / 'dev_diagnostic_predictions.csv') == receipt['dev_predictions_sha256']
                and len({(row['image_id'], row['condition']) for row in labeled}) == 768
                and all(manifest[row['image_id']]['split'] == 'dev' and manifest[row['image_id']]['label'] == row['label']
                        for row in labeled), 'Dev data role or aggregation mismatch')
        for condition, stored in receipt['development_conditions'].items():
            selected = [row for row in labeled if row['condition'] == condition]
            labels = np.asarray([int(row['label']) for row in selected])
            logits = np.asarray([float(row['logit']) for row in selected])
            require(len(selected) == 256 and Counter(labels.tolist()) == {0: 128, 1: 128}, 'Dev condition class/count mismatch')
            require(abs(float(np.mean((logits >= 0) == labels)) - stored['accuracy']) < 1e-12 and
                    abs(float(np.mean(np.logaddexp(0, logits) - labels * logits)) - stored['bce']) < 1e-10,
                    'Independent dev metrics differ')
    configuration = json.loads((STATE / 'configuration.json').read_text(encoding='utf-8'))
    require(all(file_sha256(ROOT / relative) == expected for relative, expected in
                configuration['source_and_dataset_hashes'].items()), 'Frozen continuation source/input identity changed')
    training = json.loads((STATE / 'training_verification.json').read_text(encoding='utf-8'))
    shortlist = json.loads((STATE / 'local_shortlist.json').read_text(encoding='utf-8'))
    save_json(STATE / 'independent_review.json', {'passed': True, 'snapshot_count': 10, 'test_CSV_count': 10,
              'test_passes_per_snapshot': 1, 'full_resume_state_restored': True, 'known31_tensors_and_CSV_identical': True,
              'actual_new_epochs': 10, 'new_optimizer_updates': 1750, 'total_updates_at40': 7000,
              'all40_training_metrics_and_orders_verified': True, 'independent_CSV_and_dev_metric_checks_passed': True,
              'all10_agree': sum(row['all10_agree'] for row in comparisons),
              'known31_accuracy_provenance': 'Existing user-reported0.669; identical CSV, no repeat upload needed',
              'new32to40_competition_scores': None, 'no_automatic_upload': True, 'B1_started': False})
    lines = ['# 31—40轮续训与预测', '',
             '从前一轮完整epoch30状态续训，只新增10轮/1750次更新，保留原150轮学习率轨迹、优化器与随机状态。旧run和15—30权重/提交保持不变。', '',
             f"新增训练计时{training['new_training_wall_seconds'] / 60:.2f}分钟。第31轮模型张量哈希、CSV哈希与此前0.669对应文件完全一致；无需重复提交31轮。全部40轮训练/验证记录与原轨迹核对通过。", '',
             '| 轮次 | 原图开发Acc | 原图开发BCE | 两边界平均BCE | 预测真实 | 预测AI |', '|---|---:|---:|---:|---:|---:|']
    lines.extend(f"| {row['epoch']} | {row['native_dev_accuracy']:.2%} | {row['native_dev_bce']:.4f} | {row['boundary_mean_bce']:.4f} | {row['predicted_real']} | {row['predicted_AI']} |" for row in summaries)
    lines.extend(['', f"本窗口本地短名单：{shortlist['epochs']}。原图BCE最低为{shortlist['native_dev_minBCE_epoch']}轮，边界BCE最低为{shortlist['boundary_minBCE_epoch']}轮，31轮保留为已知参照。短名单只使用标注开发指标，未按测试预测比例筛选或调阈值。", '',
                  '每个权重完整测试只推理一次，数值分批重放使用开发图。10份CSV均核对1000行、唯一ID、官方模板顺序、阈值0.5和概率；推理为原生512整图、严格FP32，不加推理JPEG、裁块或缩放。', '',
                  '32—40轮的实际比赛成绩仍未知，0.669仍是已有反馈参照。没有自动上传、多种子、额外重训、预训练或测试训练；不自动进行相邻轮次排行榜搜索。', '',
                  f"全部10轮预测一致的图片为{sum(row['all10_agree'] for row in comparisons)}张。预测差异仅作描述，没有推断逐图测试标签。", '',
                  '目录epochXXX内包含提交CSV、逐图测试预测、开发诊断和验证收据；candidate_summary.csv汇总，local_shortlist.json记录本地筛选，resume_bridge.json证明恢复状态完整，independent_review.json记录独立核验。'])
    (STATE / '续训权重与预测汇总.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    save_json(STATE / 'handoff.json', {'state': 'completed31to40_and10predictions_verified',
              'report': str((STATE / '续训权重与预测汇总.md').relative_to(ROOT)), 'shortlist': shortlist,
              'known31_accuracy': 0.669, 'known31_exact_CSV_duplicate': True, 'new_scores_known': False,
              'next_action': 'Review existing labeled-development shortlist; no repeat31 submission, automatic uploads or new training.',
              'B1_paused': True})
    previous.status('completed', saved_checkpoints=10, verified_submissions=10, local_shortlist=shortlist['epochs'])
    previous.event('continuation_complete', saved_checkpoints=10, local_shortlist=shortlist['epochs'])


def main():
    previous.runtime.configure()
    previous.STATE = STATE
    with run_lock(STATE / 'queue'):
        stop = threading.Event()
        monitor = threading.Thread(target=previous.monitor, args=(stop,), daemon=True)
        monitor.start()
        try:
            if (STATE / 'independent_review.json').exists():
                require(json.loads((STATE / 'independent_review.json').read_text(encoding='utf-8'))['passed'], 'Previous review failed')
                previous.event('already_completed')
                return
            configuration = prepare()
            train(configuration)
            summaries, comparisons = infer()
            review(summaries, comparisons)
        except Exception as error:
            previous.status('failed', error=repr(error), traceback=traceback.format_exc(), no_automatic_retry=True)
            raise
        finally:
            stop.set()
            monitor.join(timeout=2)


if __name__ == '__main__':
    main()

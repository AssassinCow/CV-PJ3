import argparse
import bisect
import csv
import hashlib
import json
import math
import os
from pathlib import Path

os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import numpy as np
import torch
import joblib

import restart_v1_core as core
import restart_v1 as engine
import restart_v1_features as features


common = core.common


def recount(records):
    labels = [int(record['label']) for record in records]
    logits = [float(record['logit']) for record in records]
    common.require(all(math.isfinite(logit) for logit in logits), 'Nonfinite diagnostic score')
    expected = [int(logit >= 0) for logit in logits]
    common.require(expected == [int(record['prediction']) for record in records], 'Stored decisions differ from logits')
    negatives = sorted(logit for logit, label in zip(logits, labels) if label == 0)
    positives = [logit for logit, label in zip(logits, labels) if label == 1]
    auc = None
    if negatives and positives:
        wins = sum(bisect.bisect_left(negatives, logit) + .5 * (bisect.bisect_right(negatives, logit) - bisect.bisect_left(negatives, logit)) for logit in positives)
        auc = wins / (len(negatives) * len(positives))
    return {'n': len(records), 'accuracy': sum(prediction == label for prediction, label in zip(expected, labels)) / len(labels),
            'real_recall': sum(prediction == 0 and label == 0 for prediction, label in zip(expected, labels)) / len(negatives) if negatives else None,
            'fake_recall': sum(prediction == 1 and label == 1 for prediction, label in zip(expected, labels)) / len(positives) if positives else None,
            'auc': auc, 'bce': sum(max(logit, 0) - label * logit + math.log1p(math.exp(-abs(logit))) for logit, label in zip(logits, labels)) / len(labels)}


def replay_attention():
    core.setup()
    model = core.AttentionDetector().cuda().eval()
    engine.read_checkpoint(core.run_folder('A1') / 'last.pt', model)
    metrics = {}
    for purpose, rows in (('dev', common.split_rows('dev')), ('test', engine.test_rows())):
        original_path = core.run_folder('A1') / 'diagnostics/identity.csv' if purpose == 'dev' else core.STATE / 'submissions/A1_test_logits.csv'
        original = common.read_csv(original_path)
        replay = engine.evaluate_attention(model, engine.evaluation_loader(rows, purpose=purpose))
        common.require([record['image_id'] for record in original] == [record['image_id'] for record in replay], 'A1 replay IDs differ')
        difference = max(abs(float(record['logit']) - repeated['logit']) for record, repeated in zip(original, replay))
        common.require(difference <= 1e-6, 'Fresh A1 replay differs')
        metrics[purpose] = {'rows': len(rows), 'max_logit_error': difference, 'source': 'fresh FP32 model and frozen checkpoint'}
    common.save_json(core.run_folder('A1') / 'independent_replay.json', metrics)
    print(json.dumps({'A1_fresh_replay': metrics}), flush=True)


def replay_predictor():
    core.setup()
    model = core.ConditionalPredictor().cuda().eval()
    engine.read_checkpoint(core.run_folder('B1') / 'last.pt', model)
    classifier = joblib.load(core.STATE / 'classifiers/B1.joblib')
    replay_metrics = {}
    for purpose, rows in (('dev', common.split_rows('dev')), ('test', engine.test_rows())):
        cache = core.ensure_cache(rows, purpose)
        pixels = np.load(cache / 'images.npy', mmap_mode='r')
        original_path = core.run_folder('B1') / 'diagnostics/B1/identity.csv' if purpose == 'dev' else core.STATE / 'submissions/B1_test_logits.csv'
        original = common.read_csv(original_path)
        values = []
        with torch.inference_mode():
            for index in range(0, len(rows), 4):
                images = torch.from_numpy(pixels[index:index + 4].copy()).flatten(0, 1).cuda().float() / 255
                mean, sigma = features.prediction(model, images)
                statistics, _ = features.patch_features(images, mean, sigma)
                shaped = statistics.reshape(-1, 9, 21)
                pooled = torch.cat((shaped.mean(1), shaped.std(1, correction=0)), dim=1).cpu().numpy()
                values.extend(classifier.decision_function(pooled).tolist())
        common.require([record['image_id'] for record in original] == [row['image_id'] for row in rows], 'Replay ID mismatch')
        difference = max(abs(logit - float(record['logit'])) for logit, record in zip(values, original))
        common.require(difference <= 1e-6, 'B1 recomputed pixel features do not replay final scores')
        replay_metrics[purpose] = {'rows': len(rows), 'max_logit_error': difference, 'source': 'fresh FP32 predictor, no saved feature reuse'}
    common.save_json(core.run_folder('B1') / 'independent_replay.json', replay_metrics)
    print(json.dumps({'B1_fresh_replay': replay_metrics}), flush=True)


def verify(experiments=('A1', 'B1')):
    core.validate()
    common.validate_sources()
    results = {'at': common.now(), 'protocol': common.load_json(core.STATE / 'protocol.json'), 'runs': {},
               'competition_scores': 'unknown; manual upload required', 'new_competition_improvement_proven': False, 'uploads_performed': 0}
    for experiment in experiments:
        folder = core.run_folder(experiment)
        common.require((folder / 'completed.json').exists(), f'{experiment} incomplete')
        frozen = common.load_json(folder / 'freeze.json')
        common.require(frozen['checkpoint_sha256'] == common.file_hash(folder / 'last.pt'), 'Frozen checkpoint changed')
        common.require(frozen['sources'] == core.sources(), 'Frozen source mismatch')
        common.require((folder / 'independent_replay.json').exists(), 'Fresh model replay missing')
        prediction_path = folder / ('diagnostics/identity.csv' if experiment == 'A1' else 'diagnostics/B1/identity.csv')
        predictions = common.read_csv(prediction_path)
        expected = common.load_json(folder / 'completed.json')['dev']
        measured = recount(predictions)
        for key in ('accuracy', 'auc', 'real_recall', 'fake_recall', 'bce'):
            common.require(abs(measured[key] - expected[key]) < 1e-12, f'Independent metric mismatch: {experiment}/{key}')
        template = common.read_csv(core.ROOT / 'data/sample_submission.csv')
        submission = common.read_csv(core.STATE / 'submissions' / f'submission_{experiment}.csv')
        scores = common.read_csv(core.STATE / 'submissions' / f'{experiment}_test_logits.csv')
        common.require(len(submission) == len(scores) == len(template) == 1000, 'Row count mismatch')
        common.require([record['image_id'] for record in submission] == [record['image_id'] for record in scores] == [record['image_id'] for record in template], 'ID/template order mismatch')
        common.require(all(int(record['label']) == int(float(score['logit']) >= 0) for record, score in zip(submission, scores)), 'Submission threshold mismatch')
        with (core.STATE / 'submissions' / f'submission_{experiment}.csv').open(encoding='utf-8-sig', newline='') as handle:
            common.require(csv.DictReader(handle).fieldnames == ['image_id', 'label'], 'Submission column mismatch')
        result = {'experiment': experiment, 'dev': measured, 'submission_sha256': common.file_hash(core.STATE / 'submissions' / f'submission_{experiment}.csv'),
                  'checkpoint_sha256': frozen['checkpoint_sha256'], 'configuration': frozen['configuration'], 'submission_rows': 1000,
                  'CSV_and_metric_checks_passed': True, 'competition_accuracy': None, 'verdict': 'await actual competition feedback'}
        if experiment == 'B1':
            classifier = common.load_json(core.STATE / 'classifiers/B1.json')
            common.require(not set(classifier['fit_ids']).intersection(results['protocol']['predictor_R']), 'R in-sample error leakage')
            common.require(classifier['sha256'] == frozen['classifier_sha256'] == common.file_hash(core.STATE / 'classifiers/B1.joblib'), 'Frozen classifier mismatch')
            common.require((folder / 'independent_replay.json').exists(), 'Fresh B1 replay missing')
            result['B0_control'] = recount(common.read_csv(folder / 'diagnostics/B0/identity.csv'))
        results['runs'][experiment] = result
    only_attention = experiments == ('A1',)
    common.save_json(core.STATE / ('independent_review_A1.json' if only_attention else 'independent_review.json'), results)
    common.save_json(core.STATE / 'handoff.json', {'at': common.now(), 'status': 'paused_after_A1_by_user' if only_attention else 'two_candidates_frozen_wait_manual_scores', 'incumbent_competition_accuracy': .611,
                                               'completed': list(experiments), 'manual_upload_order_after_quota_recovery': list(experiments),
                                               'B1_started': not only_attention, 'B1_paused_by_user': only_attention,
                                               'A2_started': False, 'A2_requires_A1_competition_greater_than': .611,
                                               'new_competition_improvement_proven': False,
                                               'review': 'independent_review_A1.json' if only_attention else 'independent_review.json',
                                               'next_action': 'Wait for user direction; do not start B1' if only_attention else 'Wait for manual competition feedback'})
    records = []
    for experiment, result in results['runs'].items():
        records.append({'experiment': experiment, **result['dev'], 'competition_accuracy': '', 'verdict': result['verdict']})
    common.write_csv(core.STATE / ('comparison_A1.csv' if only_attention else 'comparison.csv'), records)
    print(json.dumps({'independent_review_passed': True, 'runs': {key: value['dev'] for key, value in results['runs'].items()}}), flush=True)


def report(only_attention=False):
    results = common.load_json(core.STATE / ('independent_review_A1.json' if only_attention else 'independent_review.json'))
    lines = ['# 新一轮实验交付', '', '状态：两份冻结候选已生成；比赛成绩未知，历史最好仍为0.611。', '',
             '| 实验 | 开发Accuracy | AUC | 真实召回 | AI召回 | 比赛Accuracy |', '|---|---:|---:|---:|---:|---|']
    if only_attention:
        lines[2] = '状态：A1已完成并冻结；按用户要求暂停，B1未启动。比赛成绩未知，历史最好仍为0.611。'
    for experiment, result in results['runs'].items():
        measured = result['dev']
        lines.append(f'| {experiment} | {measured["accuracy"]:.2%} | {measured["auc"]:.4f} | {measured["real_recall"]:.2%} | {measured["fake_recall"]:.2%} | 待手动提交 |')
    if not only_attention:
        control = results['runs']['B1']['B0_control']
        lines += ['', f'B0固定邻域预测控制：开发Accuracy {control["accuracy"]:.2%}，AUC {control["auc"]:.4f}。']
    lines += ['', 'A1使用图像级多实例BCE。其与历史NPR比较是完整系统比较，不能把差异归为纯架构或单一机制。',
              '开发集与历史confirm反复使用；这些是开发诊断，不是独立外部验证，也不估计比赛分数。', '',
              '## 提交文件', '', '- `submissions/submission_A1.csv`：额度恢复后先上传一次。',
              '- B1未启动、未生成提交。' if only_attention else '- `submissions/submission_B1.csv`：第二份预定探索提交。',
              '- 1000行，官方模板顺序，0真实/1AI，固定阈值0.5。没有自动上传。', '',
              '## 证据与边界', '', '- `independent_review_A1.json`：独立指标、文件、数据隔离和权重身份核验。' if only_attention else '- `independent_review.json`：独立指标、文件、数据隔离和权重身份核验。',
              '- `monitor_20min.jsonl`：训练状态与GPU记录。', '- `comparison_A1.csv`：核心结果。' if only_attention else '- `comparison.csv`：核心结果。',
              '- `runs/RST1_A1_s17/diagnostics/summary.json`：处理与分组诊断（相对项目根目录）。',
              '- 只有真实比赛超过0.611才记新最好；A2尚未启动。']
    common.atomic_bytes(core.STATE / ('A1_交付与结果.md' if only_attention else '交付与结果.md'), ('\n'.join(lines) + '\n').encode('utf-8'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('replay_A1', 'replay_B1', 'verify', 'report', 'all', 'A1_only'))
    args = parser.parse_args()
    if args.command == 'A1_only':
        replay_attention()
        verify(('A1',))
        report(only_attention=True)
        return
    if args.command in ('replay_A1', 'all'):
        replay_attention()
    if args.command in ('replay_B1', 'all'):
        replay_predictor()
    if args.command in ('verify', 'all'):
        verify()
    if args.command in ('report', 'all'):
        report()


if __name__ == '__main__':
    main()

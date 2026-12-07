import csv
import json
import math
from collections import defaultdict

import numpy as np
import torch
from torch.nn import functional

import content_condition_v1 as experiment


core = experiment.core
ROOT = experiment.ROOT
OUT = experiment.OUT
FINAL = OUT / 'final'


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def independent_metrics(rows, logit_key='logit'):
    labels = np.array([int(row['label']) for row in rows], dtype=np.int64)
    logits = np.array([float(row[logit_key]) for row in rows], dtype=np.float64)
    core.require(np.isfinite(logits).all(), 'Nonfinite saved logits')
    core.require(set(labels.tolist()) == {0, 1}, 'Both classes required for this metric table')
    predicted = logits >= 0
    real = np.sort(logits[labels == 0])
    fake = logits[labels == 1]
    lower = np.searchsorted(real, fake, side='left')
    upper = np.searchsorted(real, fake, side='right')
    return {'images': len(rows), 'accuracy': float(np.mean(predicted == labels)),
            'bce': float(np.mean(np.logaddexp(0, logits) - labels * logits)),
            'auc': float(np.sum(lower + 0.5 * (upper - lower)) / (len(real) * len(fake))),
            'real_recall': float(np.mean(~predicted[labels == 0])),
            'fake_recall': float(np.mean(predicted[labels == 1]))}


def compare_rows(actual, expected):
    expected_map = {(row['condition'], row['image_id']): row for row in expected}
    core.require(len(actual) == len(expected) == len(expected_map), 'Replay coverage differs')
    core.require({(row['condition'], row['image_id']) for row in actual} == set(expected_map), 'Replay identifiers differ')
    maximum = 0.0
    for row in actual:
        saved = expected_map[(row['condition'], row['image_id'])]
        for field in ('label', 'prediction', 'view_count'):
            core.require(int(row[field]) == int(saved[field]), f'Replay {field} differs')
        core.require(row['group_id'] == saved['group_id'], 'Replay group differs')
        delta = abs(float(row['logit']) - float(saved['logit']))
        maximum = max(maximum, delta)
        core.require(np.isclose(float(row['logit']), float(saved['logit']), atol=2e-5, rtol=5e-5), 'FP32 replay differs')
    return {'passed': True, 'rows': len(actual), 'maximum_absolute_logit_difference': maximum}


def main():
    core.require((FINAL / 'summary.json').is_file(), 'Finalization has not completed')
    core.require(not (FINAL / 'independent_verification.json').exists(), 'Verification already exists')
    summary = core.load_json(FINAL / 'summary.json')
    protocol = core.load_json(OUT / 'protocol.json')
    config = core.load_json(ROOT / 'runs' / experiment.RUN / 'config.json')
    core.validate_config(config)
    result = core.load_json(ROOT / 'runs' / experiment.RUN / 'result.json')
    core.require(result['state'] == 'completed' and result['epochs'] == 150, 'Incomplete training')
    for name, checksum in config['dependencies'].items():
        core.require(core.file_sha256(ROOT / name) == checksum, f'Candidate source differs: {name}')
    ref_config = core.load_json(ROOT / 'runs' / experiment.REFERENCE / 'config.json')
    for name, checksum in ref_config['dependencies'].items():
        core.require(core.file_sha256(ROOT / name) == checksum, f'Reference implementation differs: {name}')
    with (ROOT / 'runs' / experiment.RUN / 'metrics.jsonl').open(encoding='utf-8') as handle:
        history = [json.loads(line) for line in handle if line.strip()]
    with (ROOT / 'runs' / experiment.REFERENCE / 'metrics.jsonl').open(encoding='utf-8') as handle:
        old_history = {row['epoch']: row for row in map(json.loads, handle)}
    core.require([row['epoch'] for row in history] == list(range(1, 151)), 'Training history incomplete')
    for row in history:
        core.require(row['train_images'] == 5600 and row['train_views'] == 11200, 'Training exposures differ')
        core.require(all(math.isfinite(row[key]) for key in ('train_bce', 'train_js', 'train_loss')), 'Nonfinite training history')
        reference_row = old_history[row['epoch']]
        for key in ('sample_order_sha256', 'treatment_sha256'):
            core.require(row[key] == reference_row[key], f'{key} differs at epoch {row["epoch"]}')
        core.require(row['js_weight'] == reference_row['js_weight'], 'JS schedule differs')
        core.require(np.isclose(row['learning_rate'], reference_row['learning_rate'], atol=1e-15, rtol=0), 'LR schedule differs')
    evaluations = [row for row in history if row['selection'] is not None]
    core.require([row['epoch'] for row in evaluations] == list(range(5, 151, 5)), 'Evaluation schedule differs')
    selected = min(evaluations, key=lambda row: (-row['selection']['robust_accuracy'], row['selection']['robust_bce'], row['epoch']))
    core.require(selected['epoch'] == result['best']['epoch'], 'Independent checkpoint selection differs')
    metrics = {}
    candidate_rows = read_csv(FINAL / 'candidate_dev_fp32.csv')
    parent_rows = read_csv(FINAL / 'reference_dev_fp32.csv')
    dev = core.split_rows('dev', config)
    dev_labels = {row['image_id']: int(row['label']) for row in dev}
    dev_groups = {row['image_id']: row['group_id'] for row in dev}
    for name, rows, key in (('reference', parent_rows, 'logit'), ('candidate', candidate_rows, 'logit'),
                            ('shuffled', candidate_rows, 'shuffled_logit'), ('zero', candidate_rows, 'zero_logit')):
        metrics[name] = {}
        for condition in experiment.CONDITIONS:
            subset = [row for row in rows if row['condition'] == condition]
            core.require(len(subset) == len({row['image_id'] for row in subset}) == 1200, 'Development coverage mismatch')
            core.require({row['image_id'] for row in subset} == set(dev_labels), 'Development IDs mismatch')
            core.require(all(int(row['label']) == dev_labels[row['image_id']] and row['group_id'] == dev_groups[row['image_id']] for row in subset), 'Development label/group mismatch')
            values = independent_metrics(subset, key)
            metrics[name][condition] = values
            for metric, value in values.items():
                core.require(np.isclose(value, summary['metrics_fp32'][name][condition][metric], atol=1e-10, rtol=1e-10), f'Independent {name}/{condition}/{metric} differs')
    shuffle_groups = defaultdict(list)
    for row in candidate_rows:
        shuffle_groups[(row['condition'], int(row['label']))].append(row)
    assignments = []
    for (condition, label), group in sorted(shuffle_groups.items()):
        group.sort(key=lambda row: row['image_id'])
        for index, row in enumerate(group):
            donor = group[(index + 1) % len(group)]
            core.require(row['image_id'] != donor['image_id'], 'Shuffle has self-pairs')
            assignments.append({'condition': condition, 'label': label, 'image_id': row['image_id'],
                                'donor_id': donor['image_id'], 'recipient_patches': row['view_count'], 'donor_patches': donor['view_count']})
    experiment.csv_write(FINAL / 'shuffle_assignments.csv', ['condition', 'label', 'image_id', 'donor_id', 'recipient_patches', 'donor_patches'], assignments)
    initialization_hashes = {}
    for name, run, constructor in (('reference', experiment.REFERENCE, experiment.BASE_BUILD),
                                    ('candidate', experiment.RUN, experiment.build)):
        core.setup(17)
        initial_model = constructor(config)
        checksum = core.legacy.state_hash(initial_model)
        environment = core.load_json(ROOT / 'runs' / run / 'environment.json')
        core.require(checksum == environment['initial_weights_sha256'], 'Historical random initialization differs')
        initialization_hashes[name] = checksum
        del initial_model
    core.setup(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    replay = {}
    template_ids = [row['image_id'] for row in read_csv(ROOT / 'data/sample_submission.csv')]
    test_rows = [{'image_id': item, 'group_id': item, 'image_path': 'dataset/test/' + item, 'split': 'test', 'label': -1} for item in template_ids]
    historical_check = None
    branch_gradients = None
    for name, run in (('reference', experiment.REFERENCE), ('candidate', experiment.RUN)):
        checkpoint_path, checkpoint, model = experiment.read_checkpoint(run)
        core.require(core.file_sha256(checkpoint_path) == summary['receipts'][name]['checkpoint_sha256'], 'Checkpoint hash mismatch')
        if name == 'reference':
            core.require(core.file_sha256(checkpoint_path) == protocol['reference_checkpoint_sha256'], 'Historical reference was modified')
        replay_dev = experiment.infer(model, dev, checkpoint['config'], 'dev')
        replay[name + '_dev_fp32'] = compare_rows(replay_dev, parent_rows if name == 'reference' else candidate_rows)
        predictions = experiment.infer(model, test_rows, checkpoint['config'], 'test', ('identity',))
        replay[name + '_test_fp32'] = compare_rows(predictions, read_csv(FINAL / f'{name}_test_logits.csv'))
        submission = read_csv(FINAL / f'submission_{name}.csv')
        core.require(len(submission) == len(set(template_ids)) == 1000, 'Submission length differs')
        core.require([row['image_id'] for row in submission] == template_ids, 'Template order mismatch')
        core.require(all(set(row) == {'image_id', 'label'} and row['label'] in {'0', '1'} for row in submission), 'Submission schema invalid')
        core.require(all(int(row['label']) == int(float(prediction['logit']) >= 0) for row, prediction in zip(submission, predictions)), 'Threshold differs from 0.5')
        core.require(core.file_sha256(FINAL / f'submission_{name}.csv') == summary['receipts'][name]['submission_sha256'], 'Submission hash changed')
        if name == 'reference':
            historical_path = ROOT / 'analysis/exploratory_submission_20261122_js/probabilities.csv'
            if historical_path.is_file():
                old = {row['image_id']: float(row['probability_s17']) for row in read_csv(historical_path)}
                core.require(set(old) == set(template_ids), 'Historical test IDs differ')
                differences = [abs(1 / (1 + math.exp(-row['logit'])) - old[row['image_id']]) for row in predictions]
                historical_check = {'maximum_probability_difference': max(differences),
                                    'label_changes': sum((old[row['image_id']] >= 0.5) != bool(row['prediction']) for row in predictions)}
                core.require(historical_check['maximum_probability_difference'] < 1e-4 and historical_check['label_changes'] == 0, 'Historical single-model reference differs')
        else:
            original_state = core.legacy.state_hash(model)
            training_rows = core.split_rows('train', config)
            sampler = experiment.TreatmentSampler(training_rows, 32, 17, 'scale')
            dataset = experiment.DualDataset(ROOT, training_rows, config)
            keys = next(iter(sampler))
            batch = experiment.collate_training([dataset[key] for key in keys])
            model.train()
            logits = model(experiment.normalize(batch['images'].flatten(0, 1).cuda())).reshape(32, 2)
            loss = functional.binary_cross_entropy_with_logits(logits, batch['labels'].cuda()[:, None].expand_as(logits))
            loss.backward()
            branch_gradients = {'content_first_conv_norm': float(model.content[1].weight.grad.norm()),
                                'modulation_weight_norm': float(model.modulation.weight.grad.norm()), 'fit_batch_loss': float(loss.detach())}
            core.require(all(math.isfinite(value) and value > 0 for value in branch_gradients.values()), 'Trained content branch has invalid gradients')
            core.require(original_state == core.legacy.state_hash(model), 'Gradient diagnostic changed model weights')
        del model
        torch.cuda.empty_cache()
    verdict = {'passed': True, 'time': core.now(), 'epochs': 150, 'total_optimizer_steps': 26250,
               'all_epoch_sample_and_treatment_orders_match_reference': True, 'shared_schedule_matches_reference': True,
               'selected_epoch': selected['epoch'], 'replay': replay, 'historical_reference_comparison': historical_check,
               'random_initialization_hashes_match_run_records': initialization_hashes,
               'trained_branch_gradients': branch_gradients, 'independent_metrics': metrics,
               'test_labels_used': False, 'test_training_or_calibration': False, 'competition_scores': 'awaiting manual uploads'}
    report = ['# 内容条件细节检测：单种子实验结果', '',
              '本轮只训练了一个随机初始化的 seed17 候选。比赛参照仍为历史三模型组合的 0.611；下面两份单模型提交尚未取得比赛反馈。', '',
              f"候选选中第 {selected['epoch']} 轮，完成 150 轮 / 26,250 次更新。训练顺序、处理配额、学习率和 JS 调度逐轮匹配原 seed17 参照；初始化、梯度和恢复检查通过。", '',
              '粗结构分支把同一个归一化 RGB 裁块按 8×8、步长8池化为16×16，再经两层 stride2 卷积得到64维特征，用有界零初始化调节细节表示。它没有整图语义监督。', '',
              '## 开发结果（独立重算，FP32）', '',
              '| 条件 | 原参照 Acc | 候选 Acc | 差值/百分点 | 原参照 AUC | 候选 AUC | 候选真召回 | 候选假召回 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for condition in experiment.CONDITIONS:
        parent, candidate = metrics['reference'][condition], metrics['candidate'][condition]
        report.append(f"| {condition} | {parent['accuracy']:.2%} | {candidate['accuracy']:.2%} | {100 * (candidate['accuracy'] - parent['accuracy']):+.2f} | {parent['auc']:.4f} | {candidate['auc']:.4f} | {candidate['real_recall']:.2%} | {candidate['fake_recall']:.2%} |")
    report += ['', '每行1200张，真假各600。原图条件仍包括固定全图Q75入口；处理条件使用v3的缩小后恢复，不能解读为完整模拟测试集实际缩小。选点按训练时BF16六处理准确率均值、BCE及较早轮次进行，表中FP32用于统一推理对照。', '',
               '## 内容对应诊断（固定权重）', '', '| 条件 | 正确对应 Acc | 类内打乱 Acc | 全零调节 Acc |', '|---|---:|---:|---:|']
    for condition in experiment.CONDITIONS:
        report.append(f"| {condition} | {metrics['candidate'][condition]['accuracy']:.2%} | {metrics['shuffled'][condition]['accuracy']:.2%} | {metrics['zero'][condition]['accuracy']:.2%} |")
    report += ['', '打乱只使用开发标签，按同一条件、同一类别的ID排序循环置换， donor裁块索引取模；完整对应表见shuffle_assignments.csv。全零调节直接关闭缩放与偏置，不能用零内容向量代替。打乱退化只能说明模型依赖对应输入，不能证明语义理解或排除来源混杂。', '',
               f"既有粗内容标注与dev交集为 {summary['content_annotation_dev_intersection']} 张；尺寸与内容各类别的样本数和召回见strata.csv。重复使用过的dev和历史confirm均属于开发诊断，本轮未另做confirm选模。", '',
               '## 提交与核验', '',
               '- submission_reference.csv：原V3 seed17单模型，不能把0.611组合分数当作其成绩。',
               '- submission_candidate.csv：本轮内容条件模型。',
               '- 两份均为1000行，官方image_id顺序、image_id,label列、全图Q75、中心四角去重、块logit均值、FP32、阈值0.5。',
               '- 独立重算开发指标、重放两个模型的开发与测试预测、核验文件哈希和历史seed17预测；数值核验通过后交付两份，未自动上传。', '',
               '请分别手动上传并保留返回成绩。只有候选超过原单模型才能作为初步比赛证据；只有超过0.611才称历史最好成绩提高。不根据反馈再搜索本轮阈值、检查点或融合权重。', '',
               '尚未解决的限制：训练与测试的来源、内容、未知生成器及原始处理历史差异；共享Q75只保证匹配对照，不等于消除捷径。若没有比赛收益，停止扩展该结构。', '',
               '完整配置、源码快照、训练日志和权重在runs/CC1_npr_q75_scale_js_s17/；训练前协议及检查在本目录上一级。']
    core.atomic_bytes(FINAL / '实验结果与提交说明.md', ('\n'.join(report) + '\n').encode('utf-8'))
    core.immutable_json(FINAL / 'independent_verification.json', verdict)
    core.immutable_json(FINAL / 'competition_feedback.json', {'historical_ensemble_best': 0.611, 'reference': summary['receipts']['reference'],
                                                          'candidate': summary['receipts']['candidate'], 'instructions': 'Record manual upload scores here; do not search thresholds or checkpoints from feedback.'})
    files = {path.name: core.file_sha256(path) for path in sorted(FINAL.iterdir()) if path.is_file()}
    core.immutable_json(FINAL / 'artifact_hashes.json', files)
    print(json.dumps({'passed': True, 'selected_epoch': selected['epoch'], 'candidate_identity': metrics['candidate']['identity'],
                      'reference_identity': metrics['reference']['identity'], 'historical_reference_comparison': historical_check,
                      'replay': replay, 'report': str(FINAL / '实验结果与提交说明.md')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

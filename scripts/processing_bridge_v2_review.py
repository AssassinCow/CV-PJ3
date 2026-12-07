import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import numpy as np
import torch

import processing_bridge_v2 as experiment
from audit_competition_update import DATA, read_csv, require, save_json, write_csv
from src.data import file_sha256
from src.models import build_model


STATE = experiment.STATE


def independent_metrics(rows):
    labels = [int(row['label']) for row in rows]
    logits = [float(row['logit']) for row in rows]
    predictions = [int(value >= 0) for value in logits]
    require(all(math.isfinite(value) for value in logits), 'Nonfinite saved prediction')
    result = {'accuracy': sum(prediction == label for prediction, label in zip(predictions, labels)) / len(rows),
              'bce': sum(max(value, 0) + math.log1p(math.exp(-abs(value))) - label * value
                         for value, label in zip(logits, labels)) / len(rows)}
    for label, name in ((0, 'real_recall'), (1, 'fake_recall')):
        chosen = [prediction for prediction, truth in zip(predictions, labels) if truth == label]
        if chosen:
            result[name] = chosen.count(label) / len(chosen)
    if set(labels) == {0, 1}:
        ordered = sorted(zip(logits, labels))
        rank_total = 0.0
        start = 0
        while start < len(ordered):
            stop = start + 1
            while stop < len(ordered) and ordered[stop][0] == ordered[start][0]:
                stop += 1
            rank_total += ((start + 1 + stop) / 2) * sum(label for value, label in ordered[start:stop])
            start = stop
        positives = sum(labels)
        negatives = len(labels) - positives
        result['auc'] = (rank_total - positives * (positives + 1) / 2) / (positives * negatives)
    return result


def reference():
    require(all((experiment.directory(variant) / 'result.json').exists() for variant in experiment.RUNS),
            'Reference GPU evaluation runs after both core trainings')
    experiment.current.setup()
    development, selected = experiment.panels()
    requests = [(row, 'raw') for row in development]
    requests += [(row, condition) for condition in experiment.CONDITIONS[1:] for row in selected]
    sources = [(20, ROOT / 'research/early_checkpoint_scan_v1_20261126/checkpoints/epoch020.pt'),
               (35, ROOT / 'runs/ST1R1_lowLR_quarter_from30_s17/checkpoints/epoch035.pt'),
               (40, ROOT / 'runs/ST1R1_lowLR_quarter_from30_s17/checkpoints/epoch040.pt')]
    selected_ids = {row['image_id'] for row in selected}
    for epoch, source in sources:
        if epoch == 20:
            expected_hash = experiment.load_json(source.with_name('epoch020_verification.json'))['checkpoint_sha256']
        else:
            retained = experiment.load_json(source.parent / 'retention.json')['snapshots']
            expected_hash = next(row['sha256'] for row in retained if row['epoch'] == epoch)
        require(file_sha256(source) == expected_hash, 'Archived reference hash differs')
        receipt_path = STATE / f'reference/epoch{epoch:03d}.json'
        if receipt_path.exists():
            require(experiment.load_json(receipt_path)['checkpoint_sha256'] == file_sha256(source), 'Reference changed')
            continue
        experiment.status('reference_evaluation', epoch=epoch)
        saved = torch.load(source, map_location='cpu', weights_only=False)
        require(saved['epoch'] == epoch, 'Wrong reference epoch')
        model = build_model('npr').cuda()
        model.load_state_dict(saved['model'])
        predictions = experiment.predict(model, experiment.loader(experiment.full.FullEvaluation(requests)))
        raw = [row for row in predictions if row['condition'] == 'raw']
        conditions = experiment.history.summarize([row for row in predictions if row['image_id'] in selected_ids])
        write_csv(STATE / f'reference/epoch{epoch:03d}.csv', predictions)
        save_json(receipt_path, {'epoch': epoch, 'checkpoint': str(source.relative_to(ROOT)),
                  'checkpoint_sha256': file_sha256(source), 'native_dev': independent_metrics(raw), 'conditions': conditions,
                  'new_training_updates': 0, 'test_inference': False})
        del model, saved
        torch.cuda.empty_cache()
    experiment.event('reference_evaluation_completed', fixed_epochs=[20, 35, 40])


def verify(variant):
    folder = experiment.directory(variant)
    records = experiment.read_metrics(folder / 'metrics.jsonl')
    require([row['epoch'] for row in records] == list(range(1, 41)), 'Epoch log incomplete')
    config = experiment.load_json(folder / 'config.json')
    require(config == experiment.configuration(variant), 'Core config or dependency changed')
    original = {row['epoch']: row for row in experiment.read_metrics(experiment.PARENT / 'metrics.jsonl')}
    checks = []
    boundary_keys = []
    for record in records:
        epoch = record['epoch']
        require(record['global_step'] == epoch * 175 and record['train_images'] == 5600, 'Update/exposure mismatch')
        require(record['sample_order_sha256'] == original[epoch]['sample_order_sha256'], 'Original order mismatch')
        expected_lr = experiment.legacy.learning_rate(config, epoch * 175 - 1, 26250, 875) * (0.25 if epoch >= 31 else 1)
        require(abs(record['learning_rate'] - expected_lr) < 1e-15, 'LR mismatch')
        rows = read_csv(folder / f'dev/epoch{epoch:03d}.csv')
        values = independent_metrics(rows)
        for name, value in values.items():
            require(abs(value - record['dev'][name]) < 1e-10, 'Independent raw metric mismatch: ' + name)
        if epoch in experiment.EVALUATION_EPOCHS:
            processed = read_csv(folder / f'diagnostics/epoch{epoch:03d}.csv')
            groups = defaultdict(list)
            for row in processed:
                groups[row['condition']].append(row)
            require(set(groups) == set(experiment.CONDITIONS), 'Missing processing conditions')
            for condition, group in groups.items():
                require(len(group) == 256 and Counter(row['label'] for row in group) == {'0': 128, '1': 128},
                        'Processing panel counts differ')
                for name, value in independent_metrics(group).items():
                    require(abs(value - record['conditions'][condition][name]) < 1e-10, 'Independent processing metric mismatch')
            mean_bce = sum(independent_metrics(groups[name])['bce'] for name in experiment.history.BOUNDARIES) / 2
            boundary_keys.append((mean_bce, values['bce'], epoch))
        checks.append({'epoch': epoch, 'passed': True, 'raw_accuracy': values['accuracy'], 'raw_bce': values['bce']})
    selection = experiment.load_json(folder / 'selection.json')
    require(min(boundary_keys)[2] == selection['best_boundary']['epoch'], 'Selected boundary epoch differs')
    require(min((record['dev']['bce'], record['epoch']) for record in records)[1] == selection['best_native']['epoch'],
            'Native BCE selection differs')
    durable = torch.load(folder / 'last.pt', map_location='cpu', weights_only=False)
    require(durable['epoch'] == 40 and durable['global_step'] == 7000 and durable['optimizer'], 'Incomplete last checkpoint')
    require(all(bool(torch.isfinite(value).all()) for value in durable['model'].values()), 'Nonfinite durable state')
    retained = experiment.load_json(folder / 'checkpoints/retention.json')
    require([row['epoch'] for row in retained['snapshots']] == list(range(5, 41, 5)), 'Five-epoch snapshots missing')
    for row in retained['snapshots'] + list(retained['global_best'].values()):
        require(file_sha256(Path(row['path'])) == row['sha256'], 'Retained checkpoint hash differs')
    for epoch in (1, 3):
        early = torch.load(folder / f'checkpoints/epoch{epoch:03d}.pt', map_location='cpu', weights_only=False)
        require(early['epoch'] == epoch and all(bool(torch.isfinite(value).all()) for value in early['model'].values()),
                'Early snapshot invalid')
    source_summary = experiment.load_json(STATE / 'delivery' / variant / 'summary.json')
    template = read_csv(DATA / 'sample_submission.csv')
    exports = []
    for candidate in source_summary['candidates']:
        submission = ROOT / candidate['submission']
        require(file_sha256(submission) == candidate['submission_sha256'], 'Submission hash differs')
        require(file_sha256(ROOT / candidate['checkpoint']) == candidate['checkpoint_sha256'], 'Checkpoint hash differs')
        rows = read_csv(submission)
        predictions = read_csv(submission.parent / 'test_predictions.csv')
        require(len(rows) == len(predictions) == 1000, 'Wrong submission row count')
        require([row['image_id'] for row in rows] == [row['image_id'] for row in template], 'Template order mismatch')
        for row, prediction in zip(rows, predictions):
            require(row['image_id'] == prediction['image_id'] and int(row['label']) == int(float(prediction['logit']) >= 0),
                    'ID/threshold mismatch')
        for metric, value in independent_metrics([row for row in read_csv(submission.parent / 'development_predictions.csv')
                                                  if row['condition'] == 'raw']).items():
            require(abs(value - candidate['native_dev'][metric]) < 1e-10, 'Delivery metric mismatch')
        exports.append({'role': candidate['role'], 'epoch': candidate['epoch'], 'passed': True,
                        'submission': candidate['submission'], 'sha256': candidate['submission_sha256']})
    receipt = {'variant': variant, 'passed': True, 'epochs': checks, 'exports': exports,
               'independent_metrics': 'Standard-library threshold, stable BCE and tied-rank AUC',
               'selected_before_test': True, 'competition_feedback': 'unknown', 'new_training_epochs': 40}
    save_json(STATE / f'independent_review_{variant}.json', receipt)
    return receipt


def content_groups(predictions):
    identities = {row['image_id']: row['old_image_id']
                  for row in read_csv(experiment.current.STATE / 'training_content_identity.csv')}
    annotated = {row['image_id']: row['category'] for row in read_csv(ROOT / 'research/debias_v5/content/annotations.csv')}
    groups = defaultdict(list)
    for row in predictions:
        category = annotated.get(identities[row['image_id']], 'not_previously_annotated')
        groups[(category, int(row['label']))].append(row)
    return [{'category': category, 'label': label, 'images': len(rows),
             'class_recall': sum(int(row['prediction']) == label for row in rows) / len(rows),
             'descriptive_only': True, 'annotation_scope': 'Existing old-content annotations transferred via perceptual match'}
            for (category, label), rows in sorted(groups.items())]


def curves():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    series = {}
    for variant in experiment.RUNS:
        series[variant] = experiment.read_metrics(experiment.directory(variant) / 'metrics.jsonl')
    original = experiment.read_metrics(experiment.PARENT / 'metrics.jsonl')[:30]
    continuation = [row for row in experiment.read_metrics(ROOT / 'runs/ST1R1_lowLR_quarter_from30_s17/metrics.jsonl')
                    if row['epoch'] >= 31]
    series['H'] = original + continuation
    exported = []
    for variant, records in series.items():
        for record in records:
            exported.append({'variant': variant, 'epoch': record['epoch'], 'condition': 'raw_dev1200',
                             **{name: record['dev'][name] for name in ('accuracy', 'bce', 'auc', 'real_recall', 'fake_recall')}})
            if variant != 'H':
                for condition, values in record.get('conditions', {}).items():
                    if condition != 'raw':
                        exported.append({'variant': variant, 'epoch': record['epoch'], 'condition': condition,
                                         **{name: values[name] for name in ('accuracy', 'bce', 'auc', 'real_recall', 'fake_recall')}})
        if variant == 'H':
            for epoch in (20, 35, 40):
                reference = experiment.load_json(STATE / f'reference/epoch{epoch:03d}.json')
                for condition, values in reference['conditions'].items():
                    if condition != 'raw':
                        exported.append({'variant': variant, 'epoch': epoch, 'condition': condition,
                                         **{name: values[name] for name in ('accuracy', 'bce', 'auc', 'real_recall', 'fake_recall')}})
    write_csv(STATE / 'curve_data.csv', exported)
    styles = {'R0': ('#0072B2', '-', 'o'), 'J0': ('#D55E00', '--', 's'), 'H': ('#222222', ':', '^')}
    with plt.rc_context({'font.size': 10, 'pdf.fonttype': 42}):
        figure, axes = plt.subplots(3, 2, figsize=(11.5, 10), layout='constrained')
        specifications = [('raw_dev1200', 'accuracy', 'Raw development accuracy', 'Accuracy'),
                          ('raw_dev1200', 'bce', 'Raw development loss', 'BCE'),
                          ('JPEG75', 'auc', 'JPEG75 discrimination (fixed dev256)', 'AUC'),
                          ('JPEG75', 'fake_recall', 'JPEG75 AI recall (128 AI images)', 'AI recall'),
                          ('JPEG85', 'bce', 'JPEG85 loss (fixed dev256)', 'BCE'),
                          ('resize_075_then_JPEG85_then_restore', 'bce', 'Resize075 + JPEG85 loss (fixed dev256)', 'BCE')]
        for axis, (condition, metric, title, ylabel) in zip(axes.flat, specifications):
            for variant in ('R0', 'J0', 'H'):
                points = [row for row in exported if row['variant'] == variant and row['condition'] == condition]
                color, line, marker = styles[variant]
                axis.plot([row['epoch'] for row in points], [row[metric] for row in points], color=color,
                          linestyle='None' if variant == 'H' and condition != 'raw_dev1200' else line,
                          marker=marker, markersize=3, label=variant)
            axis.axvline(30.5, color='#777777', linestyle='--', linewidth=0.8)
            axis.set(title=title, xlabel='Epoch', ylabel=ylabel, xlim=(0, 41))
            if metric in ('accuracy', 'auc', 'fake_recall'):
                axis.set_ylim(0, 1.02)
            else:
                axis.set_ylim(bottom=0)
            axis.grid(alpha=0.2)
            axis.legend(loc='best')
        figure.suptitle('Native512 processing controls; one seed; unsmoothed observations\n'
                        'R0: raw | J0: JPEG only | H: full history; LR x0.25 from epoch31', fontsize=12)
        figure.savefig(STATE / 'early_processing_curves.pdf')
        figure.savefig(STATE / 'early_processing_curves.png', dpi=125, facecolor='white')
        plt.close(figure)
    save_json(STATE / 'figure_provenance.json', {'data': 'curve_data.csv', 'smoothing': 'none',
              'replication': 'One seed17 per recipe; not independent observations across epochs/conditions',
              'H_missing_early_processing_values': 'Not reconstructed; markers only at20/35/40',
              'vertical_line': 'Learning-rate multiplier changes from1 to0.25 at epoch31',
              'purpose': 'Exploratory project analysis, no venue compliance claim'})


def report():
    reviews = [verify(variant) for variant in experiment.RUNS]
    comparisons = []
    feedback = []
    manual_path = STATE / 'manual_feedback.json'
    manual = experiment.load_json(manual_path)['records'] if manual_path.exists() else []
    scores = {row['submission_sha256']: row['competition_accuracy'] for row in manual}
    for variant in experiment.RUNS:
        summary = experiment.load_json(STATE / 'delivery' / variant / 'summary.json')
        for candidate in summary['candidates']:
            comparisons.append({'variant': variant, 'role': candidate['role'], 'epoch': candidate['epoch'],
                                'native_accuracy': candidate['native_dev']['accuracy'],
                                'JPEG75_accuracy': candidate['processing_panel']['JPEG75']['accuracy'],
                                'JPEG75_auc': candidate['processing_panel']['JPEG75']['auc'],
                                'boundary_bce': float(np.mean([candidate['processing_panel'][name]['bce']
                                                              for name in experiment.history.BOUNDARIES])),
                                'predicted_real': candidate['prediction_counts'].get('0', 0),
                                'predicted_AI': candidate['prediction_counts'].get('1', 0),
                                'competition_accuracy': scores.get(candidate['submission_sha256'], ''),
                                'submission': candidate['submission']})
            feedback.append({'variant': variant, 'role': candidate['role'], 'epoch': candidate['epoch'],
                             'submission': candidate['submission'], 'sha256': candidate['submission_sha256'],
                             'competition_accuracy': scores.get(candidate['submission_sha256']), 'automatic_upload': False})
            dev = [row for row in read_csv((ROOT / candidate['submission']).parent / 'development_predictions.csv') if row['condition'] == 'raw']
            write_csv(STATE / f'content_groups_{variant}_{candidate["role"]}.csv', content_groups(dev))
    for epoch in (20, 35, 40):
        record = experiment.load_json(STATE / f'reference/epoch{epoch:03d}.json')
        comparisons.append({'variant': 'H', 'role': 'fixed', 'epoch': epoch,
                            'native_accuracy': record['native_dev']['accuracy'],
                            'JPEG75_accuracy': record['conditions']['JPEG75']['accuracy'],
                            'JPEG75_auc': record['conditions']['JPEG75']['auc'],
                            'boundary_bce': float(np.mean([record['conditions'][name]['bce'] for name in experiment.history.BOUNDARIES])),
                            'predicted_real': '', 'predicted_AI': '', 'competition_accuracy': 0.634 if epoch == 20 else '',
                            'submission': ''})
    write_csv(STATE / 'candidate_comparison.csv', comparisons)
    fixed = []
    for epoch in (20, 35, 40):
        for variant in ('R0', 'J0', 'H'):
            record = (experiment.read_metrics(experiment.directory(variant) / 'metrics.jsonl')[epoch - 1]
                      if variant != 'H' else experiment.load_json(STATE / f'reference/epoch{epoch:03d}.json'))
            for condition, values in record['conditions'].items():
                fixed.append({'variant': variant, 'epoch': epoch, 'condition': condition,
                              **{name: values[name] for name in ('accuracy', 'bce', 'auc', 'real_recall', 'fake_recall')}})
    write_csv(STATE / 'fixed_epoch_comparison.csv', fixed)
    save_json(STATE / 'competition_feedback.json', {'incumbent_epoch31': 0.669, 'matched_H20': 0.634,
              'candidates': feedback, 'all_new_scores_unknown': not bool(scores), 'manual_feedback': manual})
    curves()
    lines = ['# R0/J0：原生512处理桥接实验结果', '',
             '两项seed17、每项40轮/7000更新已完成；未新增其他模型，未自动上传。当前已反馈比赛最好仍为0.669。', '',
             '## 冻结候选', '',
             '| 配方 | 身份 | 轮次 | 原图dev | JPEG75 dev | JPEG75 AUC | 预测真实/AI | 比赛成绩 |',
             '|---|---|---:|---:|---:|---:|---|---|']
    for row in comparisons:
        if row['variant'] == 'H':
            continue
        lines.append(f'| {row["variant"]} | {row["role"]} | {row["epoch"]} | {row["native_accuracy"]:.2%} | '
                     f'{row["JPEG75_accuracy"]:.2%} | {row["JPEG75_auc"]:.4f} | '
                     f'{row["predicted_real"]}/{row["predicted_AI"]} | '
                     f'{row["competition_accuracy"] if row["competition_accuracy"] != "" else "未知"} |')
    lines.extend(['', '主候选按预先登记的边界BCE选择；固定20轮用于同轮次比较，不能与事后最佳31轮作纯处理归因。',
                  '真假预测数量仅为冻结后的描述，不代表准确率，不用于调整阈值或权重。', '',
                  '## 证据与限制', '',
                  '- 独立检查原始CSV的Accuracy、稳定BCE、含平分处理的秩AUC、全部40轮顺序/LR和最终恢复点，均通过。',
                  '- 1/3轮及每5轮快照、原图BCE最佳、边界BCE最佳和完整last已保存。',
                  '- fixed_epoch_comparison.csv给出20/35/40轮的H/R0/J0同条件指标；H复用既有权重，没有重训。',
                  '- 早期处理曲线使用单个seed，未平滑；H缺少的早期处理权重没有伪造或额外重放。',
                  '- 内容分组只迁移旧有粗标注，并列出未标注数量；来源尺寸分组为代理，不能视为生成器标签。',
                  '- 无新增比赛反馈前，方法去留只能暂记证据不足；本地改善与稳定性不能称比赛突破。',
                  '- 第三项GN或RGB路线尚未启动；等待核心证据及比赛反馈决定，不自动消耗预算。', '',
                  '## 提交文件', ''])
    for row in feedback:
        lines.append(f'- {row["variant"]} {row["role"]} epoch{row["epoch"]}: `{row["submission"]}`')
    (STATE / '实验结果与提交说明.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    save_json(STATE / 'final_review.json', {'passed': all(row['passed'] for row in reviews),
              'new_training_runs': 2, 'new_formal_epochs': 80, 'new_formal_updates': 14000,
              'preflight_updates': 6, 'new_competition_feedback': bool(scores), 'conditional_run_started': False,
              'submission_files': len(feedback), 'all_exports_independently_verified': True})
    experiment.status('completed_verified', submissions=len(feedback), competition_feedback_pending=True)
    print(json.dumps({'passed': True, 'submissions': len(feedback), 'new_competition_scores': None}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('reference', 'report'))
    arguments = parser.parse_args()
    if arguments.command == 'reference':
        reference()
    else:
        report()


if __name__ == '__main__':
    main()

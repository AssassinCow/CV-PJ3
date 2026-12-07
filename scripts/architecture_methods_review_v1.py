from collections import Counter, defaultdict
import json

import numpy as np
import torch

import architecture_methods_v1 as experiment
from audit_competition_update import DATA, read_csv, require, save_json, write_csv
from processing_bridge_v2_review import independent_metrics
from src.data import file_sha256


STATE = experiment.STATE


def verify(method):
    folder = experiment.folder(method)
    config = experiment.bridge.load_json(folder / 'config.json')
    require(config == experiment.config_for(method, config['microbatch']), 'Architecture source/config changed')
    records = experiment.bridge.read_metrics(folder / 'metrics.jsonl')
    require([row['epoch'] for row in records] == list(range(1, 41)), 'Incomplete epoch log')
    original = {row['epoch']: row['sample_order_sha256']
                for row in experiment.bridge.read_metrics(experiment.bridge.directory('J0') / 'metrics.jsonl')}
    development = experiment.bridge.current.read_split(experiment.bridge.current.MANIFEST, 'dev')
    expected_ids = [row['image_id'] for row in development]
    boundary_keys = []
    checkpoint_rows = []
    for record in records:
        epoch = record['epoch']
        require(record['global_step'] == epoch * 175 and record['train_images'] == 5600, 'Exposure/update mismatch')
        require(record['sample_order_sha256'] == original[epoch], 'Training order mismatch')
        require(abs(record['learning_rate'] - experiment.rate_for(config, epoch * 175 - 1)) < 1e-15, 'LR mismatch')
        rows = read_csv(folder / f'dev/epoch{epoch:03d}.csv')
        require([row['image_id'] for row in rows] == expected_ids, 'Development order mismatch')
        for name, value in independent_metrics(rows).items():
            require(abs(value - record['dev'][name]) < 1e-10, 'Independent metric mismatch: ' + name)
        checkpoint_path = folder / f'checkpoints/epoch{epoch:03d}.pt'
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        require(checkpoint['epoch'] == epoch and checkpoint['global_step'] == epoch * 175, 'Snapshot epoch mismatch')
        require(all(bool(torch.isfinite(value).all()) for value in checkpoint['model'].values()), 'Nonfinite model')
        checkpoint_rows.append({'method': method, 'epoch': epoch, 'path': str(checkpoint_path.relative_to(experiment.ROOT)),
                                'sha256': file_sha256(checkpoint_path),
                                'model_state_sha256': experiment.bridge.digest(checkpoint['model'])})
        if epoch in experiment.bridge.EVALUATION_EPOCHS:
            panel = read_csv(folder / f'diagnostics/epoch{epoch:03d}.csv')
            grouped = defaultdict(list)
            for row in panel:
                grouped[row['condition']].append(row)
            require(set(grouped) == set(experiment.bridge.CONDITIONS), 'Missing processing panel')
            for condition, chosen in grouped.items():
                require(Counter(row['label'] for row in chosen) == {'0': 128, '1': 128}, 'Panel class counts differ')
                for name, value in independent_metrics(chosen).items():
                    require(abs(value - record['conditions'][condition][name]) < 1e-10, 'Panel recount mismatch')
            score = sum(independent_metrics(grouped[name])['bce'] for name in experiment.bridge.history.BOUNDARIES) / 2
            boundary_keys.append((score, record['dev']['bce'], epoch))
    selection = experiment.bridge.load_json(folder / 'selection.json')
    require(min(boundary_keys)[2] == selection['best_boundary']['epoch'], 'Primary selection differs')
    require(min((row['dev']['bce'], row['epoch']) for row in records)[1] == selection['best_native']['epoch'],
            'Native selection differs')
    last = torch.load(folder / 'last.pt', map_location='cpu', weights_only=False)
    require(last['epoch'] == 40 and last['global_step'] == 7000 and last['optimizer'] and last['rng'] and last['loader_rng'] is not None,
            'Full resume incomplete')
    require(experiment.bridge.digest(last['model']) == checkpoint_rows[-1]['model_state_sha256'], 'Last differs from40snapshot')
    summary = experiment.bridge.load_json(STATE / 'delivery' / method / 'summary.json')
    template = read_csv(DATA / 'sample_submission.csv')
    for candidate in summary['candidates']:
        source = experiment.ROOT / candidate['checkpoint']
        require(file_sha256(source) == candidate['checkpoint_sha256'], 'Candidate checkpoint changed')
        submission = experiment.ROOT / candidate['submission']
        require(file_sha256(submission) == candidate['submission_sha256'], 'Candidate submission changed')
        predictions = read_csv(submission.parent / 'test_predictions.csv')
        rows = read_csv(submission)
        require(len(rows) == len(predictions) == 1000 and len({row['image_id'] for row in rows}) == 1000,
                'Submission count differs')
        require([row['image_id'] for row in rows] == [row['image_id'] for row in template], 'Official order differs')
        require(list(rows[0]) == ['image_id', 'label'], 'Submission schema differs')
        for row, prediction in zip(rows, predictions):
            require(row['image_id'] == prediction['image_id'] and int(row['label']) == int(float(prediction['logit']) >= 0),
                    'Submission threshold or ID mismatch')
        raw = [row for row in read_csv(submission.parent / 'development_predictions.csv') if row['condition'] == 'raw']
        for name, value in independent_metrics(raw).items():
            require(abs(value - candidate['native_dev'][name]) < 1e-10, 'Delivery metrics mismatch')
    write_csv(STATE / f'checkpoint_manifest_{method}.csv', checkpoint_rows)
    receipt = {'passed': True, 'method': method, 'epochs': 40, 'updates': 7000, 'all40_snapshots_verified': True,
               'source_config_order_LR_metrics_and_submissions_verified': True,
               'candidate_epochs': [row['epoch'] for row in summary['candidates']], 'test_scores': 'unknown'}
    save_json(STATE / f'independent_review_{method}.json', receipt)
    return receipt


def plots():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    all_rows = []
    for method in experiment.RUNS:
        for record in experiment.bridge.read_metrics(experiment.folder(method) / 'metrics.jsonl'):
            all_rows.append({'method': method, 'epoch': record['epoch'], 'condition': 'raw_dev1200',
                             **{name: record['dev'][name] for name in ('accuracy', 'bce', 'auc', 'real_recall', 'fake_recall')}})
            for condition, values in record['conditions'].items():
                if condition != 'raw':
                    all_rows.append({'method': method, 'epoch': record['epoch'], 'condition': condition,
                                     **{name: values[name] for name in ('accuracy', 'bce', 'auc', 'real_recall', 'fake_recall')}})
    for record in experiment.bridge.read_metrics(experiment.bridge.directory('J0') / 'metrics.jsonl'):
        all_rows.append({'method': 'J0_NPR', 'epoch': record['epoch'], 'condition': 'raw_dev1200',
                         **{name: record['dev'][name] for name in ('accuracy', 'bce', 'auc', 'real_recall', 'fake_recall')}})
        for condition, values in record['conditions'].items():
            if condition != 'raw':
                all_rows.append({'method': 'J0_NPR', 'epoch': record['epoch'], 'condition': condition,
                                 **{name: values[name] for name in ('accuracy', 'bce', 'auc', 'real_recall', 'fake_recall')}})
    write_csv(STATE / 'curve_data.csv', all_rows)
    styles = {'MR': ('#0072B2', '-', 'o'), 'FR': ('#D55E00', '--', 's'), 'J0_NPR': ('#222222', ':', '^')}
    with plt.rc_context({'font.size': 10, 'pdf.fonttype': 42}):
        figure, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
        for axis, condition, metric, title in [(axes[0, 0], 'raw_dev1200', 'accuracy', 'Raw development accuracy'),
                                                (axes[0, 1], 'raw_dev1200', 'bce', 'Raw development BCE'),
                                                (axes[1, 0], 'JPEG75', 'auc', 'JPEG75 AUC (fixed dev256)'),
                                                (axes[1, 1], 'resize_075_then_JPEG85_then_restore', 'bce', 'Resize075 + JPEG85 BCE')]:
            for method, (color, line, marker) in styles.items():
                selected = [row for row in all_rows if row['method'] == method and row['condition'] == condition]
                axis.plot([row['epoch'] for row in selected], [row[metric] for row in selected], color=color,
                          linestyle=line, marker=marker, markersize=3, label=method)
            axis.set(title=title, xlabel='Epoch', ylabel=metric, xlim=(0, 41))
            axis.set_ylim((0, 1.02) if metric in ('accuracy', 'auc') else (0, None))
            axis.grid(alpha=0.2)
            axis.legend()
        figure.suptitle('Architecture/method comparison: one seed17, native512, J0 processing\n'
                        'Unsmoothed; model-specific optimizers/schedules; development evidence only')
        figure.savefig(STATE / 'architecture_curves.pdf')
        figure.savefig(STATE / 'architecture_curves.png', dpi=130, facecolor='white')
        plt.close(figure)
    save_json(STATE / 'figure_provenance.json', {'data': 'curve_data.csv', 'smoothing': 'none', 'replicates': 'one seed per method',
              'comparison': 'Complete training systems; optimizer and schedule differ; not pure architecture causal comparison',
              'test_accuracy': 'unavailable'})


def main():
    reviews = [verify(method) for method in experiment.RUNS]
    comparison, paired = [], []
    reference_receipt = experiment.bridge.load_json(experiment.bridge.STATE / 'delivery/J0/primary/verification.json')
    reference = read_csv((experiment.ROOT / reference_receipt['submission']).parent / 'development_predictions.csv')
    reference_raw = {row['image_id']: row for row in reference if row['condition'] == 'raw'}
    for method in experiment.RUNS:
        summary = experiment.bridge.load_json(STATE / 'delivery' / method / 'summary.json')
        for candidate in summary['candidates']:
            comparison.append({'method': method, 'role': candidate['role'], 'epoch': candidate['epoch'],
                               'raw_accuracy': candidate['native_dev']['accuracy'], 'raw_auc': candidate['native_dev']['auc'],
                               'raw_real_recall': candidate['native_dev']['real_recall'],
                               'raw_AI_recall': candidate['native_dev']['fake_recall'],
                               'JPEG75_accuracy': candidate['conditions']['JPEG75']['accuracy'],
                               'JPEG75_auc': candidate['conditions']['JPEG75']['auc'],
                               'boundary_bce': float(np.mean([candidate['conditions'][name]['bce'] for name in experiment.bridge.history.BOUNDARIES])),
                               'predicted_real': candidate['prediction_counts'].get('0', 0),
                               'predicted_AI': candidate['prediction_counts'].get('1', 0),
                               'competition_accuracy': '', 'submission': candidate['submission']})
            raw = [row for row in read_csv((experiment.ROOT / candidate['submission']).parent / 'development_predictions.csv')
                   if row['condition'] == 'raw']
            for label in (0, 1):
                selected = [row for row in raw if int(row['label']) == label]
                fixed, broken, both_wrong = 0, 0, 0
                for row in selected:
                    old = reference_raw[row['image_id']]
                    old_correct = int(old['prediction']) == label
                    new_correct = int(row['prediction']) == label
                    fixed += int(not old_correct and new_correct)
                    broken += int(old_correct and not new_correct)
                    both_wrong += int(not old_correct and not new_correct)
                paired.append({'method': method, 'role': candidate['role'], 'epoch': candidate['epoch'],
                               'reference': 'J0_NPR_primary_epoch30', 'label': label, 'images': len(selected),
                               'corrected_errors': fixed, 'new_errors': broken, 'both_wrong': both_wrong,
                               'descriptive_development_only': True})
    write_csv(STATE / 'candidate_comparison.csv', comparison)
    write_csv(STATE / 'paired_errors_vs_NPR.csv', paired)
    plots()
    lines = ['# 原生RGB与专用检测方法实验结果', '',
             'MR和FR均完成seed17、40轮/7000更新；未训练GN/学习率等其他队列，未自动提交。',
             '当前已反馈比赛最好仍为0.669；当天配额已满，本轮所有新比赛分数未知。', '',
             '| 方法 | 身份 | 轮次 | 原图dev准确率 | JPEG75 AUC | 预测真实/AI | 比赛 |',
             '|---|---|---:|---:|---:|---|---|']
    for row in comparison:
        lines.append(f'| {row["method"]} | {row["role"]} | {row["epoch"]} | {row["raw_accuracy"]:.2%} | '
                     f'{row["JPEG75_auc"]:.4f} | {row["predicted_real"]}/{row["predicted_AI"]} | 未知 |')
    lines.extend(['', '## 解释边界', '',
                  '- MR是6152689参数原生RGB门控CNN；FR是126289参数作者S-Median-3配置，未用作者约1.1M的B配置冒名。',
                  '- 二者与NPR是完整方案比较，优化器/调度不同，不把差异全部归因网络名称。',
                  '- Ferret局部统计与归档作者模型初始化、输出等价；仅按图分块固定median以控制内存。',
                  '- 全部每轮轻量权重和逐图开发预测已保存，只有一个完整last，不需要重放才能比较后续测试分布。',
                  '- 主候选由事前边界BCE规则选中，测试比例没有参与；更平衡或更自信不等于准确。',
                  '- 独立重算全部开发Accuracy、BCE、含平分秩AUC，检查更新/LR、快照和提交，均通过。',
                  '- 不等待配额完成了两项架构/方法训练；实际迁移是否提高仍须比赛反馈。', '',
                  '## 提交文件', ''])
    for row in comparison:
        lines.append(f'- {row["method"]} {row["role"]} epoch{row["epoch"]}: `{row["submission"]}`')
    (STATE / '架构实验结果与提交说明.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    save_json(STATE / 'final_review.json', {'passed': all(row['passed'] for row in reviews),
              'new_formal_trainings': 2, 'new_formal_epochs': 80, 'new_formal_updates': 14000,
              'preflight_updates': 72, 'failed_initial_attempt_updates': 175,
              'repair': 'Directory creation only; initial attempt archived and first epoch replay checked',
              'all_epoch_snapshots': 80, 'submission_files': len(comparison),
              'new_competition_scores': False, 'GJ_SJ_LJ_started': False})
    experiment.status('completed_verified', models=2, submissions=len(comparison), competition_scores_unknown=True)
    print(json.dumps({'passed': True, 'models': 2, 'submissions': len(comparison)}), flush=True)


if __name__ == '__main__':
    main()

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/optimization_v4_20261127'
VARIANTS = ('E0', 'E1', 'P1')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def table(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def observe(rows):
    logits = np.array([float(row['logit']) for row in rows])
    probabilities = np.array([float(row['probability']) for row in rows])
    return {'predicted_real': int(np.sum(logits < 0)), 'predicted_AI': int(np.sum(logits >= 0)),
            'mean_AI_probability': float(probabilities.mean()), 'median_AI_probability': float(np.median(probabilities)),
            'near_threshold_040_060': int(np.sum((probabilities >= 0.4) & (probabilities <= 0.6)))}


def compare(before, after):
    assert [row['image_id'] for row in before] == [row['image_id'] for row in after]
    first = np.array([float(row['logit']) for row in before])
    second = np.array([float(row['logit']) for row in after])
    first_probability = np.array([float(row['probability']) for row in before])
    second_probability = np.array([float(row['probability']) for row in after])
    forward = int(np.sum((first < 0) & (second >= 0)))
    backward = int(np.sum((first >= 0) & (second < 0)))
    return {'flips': forward + backward, 'flip_fraction': (forward + backward) / len(after),
            'real_to_AI': forward, 'AI_to_real': backward, 'net_AI_change': forward - backward,
            'mean_logit_change': float((second - first).mean()), 'mean_abs_logit_change': float(np.abs(second - first).mean()),
            'mean_abs_probability_change': float(np.abs(second_probability - first_probability).mean()),
            'spearman': float(spearmanr(first, second).statistic) if np.ptp(first) > 0 and np.ptp(second) > 0 else None}


def verify_variant(variant, require_complete):
    target = ROOT / 'runs' / f'OPT4_{variant}_nprGN32_native512_s17'
    path = target / 'metrics.jsonl'
    if not path.exists():
        return [], [], []
    records = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if require_complete:
        assert len(records) == 40
    assert [record['epoch'] for record in records] == list(range(1, len(records) + 1))
    template = read_csv(ROOT / 'data/versions/ai_detection_20261125/sample_submission.csv')
    incumbent = read_csv(ROOT / 'research/next_round_v3_20261126/delivery/GJ/all_epochs/epoch034/test_predictions.csv')
    previous, results, checks = {}, [], []
    for record in records:
        epoch = record['epoch']
        ordinary = read_csv(target / f'test/raw/epoch{epoch:03d}.csv')
        for kind in ('raw', 'ema'):
            source = target / f'test/{kind}/epoch{epoch:03d}.csv'
            rows = read_csv(source)
            assert len(rows) == len({row['image_id'] for row in rows}) == 1000
            assert [row['image_id'] for row in rows] == [row['image_id'] for row in template]
            assert all(int(row['label']) == -1 and int(row['prediction']) == int(float(row['logit']) >= 0) and
                       math.isfinite(float(row['logit'])) and 0 <= float(row['probability']) <= 1 for row in rows)
            receipt = json.loads((target / f'verification/{kind}/epoch{epoch:03d}.json').read_text(encoding='utf-8'))
            assert sha256(source) == receipt['test_predictions_sha256']
            result = {'variant': variant, 'kind': kind, 'epoch': epoch, 'EMA_active': kind == 'ema' and epoch > 5,
                      **observe(rows), 'dev_accuracy': record['weights'][kind]['dev']['accuracy'],
                      'dev_bce': record['weights'][kind]['dev']['bce'], 'dev_auc': record['weights'][kind]['dev']['auc'],
                      'dev_real_recall': record['weights'][kind]['dev']['real_recall'],
                      'dev_AI_recall': record['weights'][kind]['dev']['fake_recall'],
                      'boundary_bce': record['weights'][kind]['boundary_bce'], 'train_accuracy': record['train_accuracy'],
                      'train_bce': record['train_bce'], 'learning_rate': record['learning_rate']}
            for prefix, base in [('vs_raw', ordinary), ('vs_GJ34', incumbent)]:
                result.update({f'{prefix}_{name}': value for name, value in compare(base, rows).items()})
            if kind in previous:
                changes = compare(previous[kind], rows)
                assert changes['net_AI_change'] == result['predicted_AI'] - observe(previous[kind])['predicted_AI']
                result.update({f'adjacent_{name}': value for name, value in changes.items()})
            previous[kind] = rows
            results.append(result)
            checks.append({'variant': variant, 'kind': kind, 'epoch': epoch, 'test_hash_verified': True,
                           'checkpoint_sha256': receipt['checkpoint_sha256'], 'predictions_sha256': receipt['test_predictions_sha256']})
    return records, results, checks


def plot_variant(variant, records, results):
    if not records:
        return
    output = STATE / 'figures'
    output.mkdir(parents=True, exist_ok=True)
    epochs = [row['epoch'] for row in records]
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False, 'savefig.facecolor': 'white'}):
        figure, axes = plt.subplots(3, 2, figsize=(10, 10), layout='constrained')
        axes[0, 0].plot(epochs, [row['train_bce'] for row in records], color='#777777', linewidth=1, label='Train, augmented')
        axes[0, 1].plot(epochs, [row['train_accuracy'] for row in records], color='#777777', linewidth=1, label='Train, augmented')
        for kind, color, linestyle in [('raw', '#0072B2', '-'), ('ema', '#D55E00', '--')]:
            selected = [row for row in results if row['kind'] == kind]
            axes[0, 0].plot(epochs, [row['dev_bce'] for row in selected], color=color, linestyle=linestyle, label=f'Dev, {kind}')
            axes[0, 1].plot(epochs, [row['dev_accuracy'] for row in selected], color=color, linestyle=linestyle, label=f'Dev, {kind}')
            for axis, field in [(axes[1, 0], 'predicted_AI'), (axes[1, 1], 'adjacent_flips'),
                                (axes[2, 0], 'adjacent_mean_abs_logit_change'), (axes[2, 1], 'adjacent_spearman')]:
                axis.plot(epochs, [row.get(field, np.nan) for row in selected], color=color, linestyle=linestyle,
                          marker='o', markersize=2.5, label=kind)
        for axis, title, ylabel in [(axes[0, 0], 'Training and native development loss', 'BCE'),
                                    (axes[0, 1], 'Training and native development accuracy', 'Accuracy'),
                                    (axes[1, 0], 'Test predicted AI count', 'Images out of 1000'),
                                    (axes[1, 1], 'Test adjacent-epoch decision changes', 'Images out of 1000'),
                                    (axes[2, 0], 'Test adjacent-epoch logit movement', 'Mean absolute logit change'),
                                    (axes[2, 1], 'Test adjacent-epoch ranking correlation', 'Spearman correlation')]:
            axis.set(title=title, xlabel='Epoch', ylabel=ylabel)
            if max(epochs) >= 5:
                axis.axvline(5, color='#999999', linestyle=':', linewidth=0.8)
            if max(epochs) >= 31:
                axis.axvline(30.5, color='#999999', linestyle='-.', linewidth=0.8)
            axis.grid(axis='y', alpha=0.15)
            axis.legend(fontsize=8)
            axis.set_xlim(1, max(2, max(epochs)))
        axes[0, 1].set_ylim(0, 1.02)
        axes[1, 0].set_ylim(0, 1000)
        axes[1, 1].set_ylim(bottom=0)
        axes[2, 0].set_ylim(bottom=0)
        axes[2, 1].set_ylim(-1, 1.02)
        figure.suptitle(f'{variant}: raw observations; no smoothing; test labels unavailable', fontsize=11)
        figure.savefig(output / f'{variant}_training_and_test.png', dpi=140)
        figure.savefig(output / f'{variant}_training_and_test.pdf')
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--complete', action='store_true')
    arguments = parser.parse_args()
    all_results, receipts, run_summary, selection_rows, effects = [], [], [], [], []
    for variant in VARIANTS:
        records, results, checks = verify_variant(variant, arguments.complete)
        if not records:
            continue
        all_results.extend(results)
        receipts.extend(checks)
        plot_variant(variant, records, results)
        table(STATE / f'test_distribution_{variant}.csv', results)
        for kind in ('raw', 'ema'):
            for start, stop in ((6, 15), (16, 30), (31, 40), (16, 40)):
                selected = [row for row in results if row['kind'] == kind and start <= row['epoch'] <= stop and 'adjacent_flips' in row]
                if not selected:
                    continue
                run_summary.append({'variant': variant, 'kind': kind, 'window': f'{start}-{stop}', 'observed_epochs': len(selected),
                                    'median_test_adjacent_flips': float(np.median([row['adjacent_flips'] for row in selected])),
                                    'max_test_adjacent_flips': max(row['adjacent_flips'] for row in selected),
                                    'mean_abs_logit_change': float(np.mean([row['adjacent_mean_abs_logit_change'] for row in selected])),
                                    'median_test_spearman': float(np.median([row['adjacent_spearman'] for row in selected if row['adjacent_spearman'] is not None])),
                                    'test_AI_min': min(row['predicted_AI'] for row in selected),
                                    'test_AI_max': max(row['predicted_AI'] for row in selected)})
        source = STATE / f'delivery/{variant}/verification.json'
        if source.exists():
            candidates = json.loads(source.read_text(encoding='utf-8'))['candidates']
            for candidate in candidates:
                kind, epoch = candidate['kind'], candidate['epoch']
                entry = next(row for row in results if row['kind'] == kind and row['epoch'] == epoch)
                selection_rows.append({'variant': variant, 'kind': kind, 'epoch': epoch, 'roles': ';'.join(candidate['roles']),
                                       'dev_accuracy': entry['dev_accuracy'], 'dev_bce': entry['dev_bce'],
                                       'dev_auc': entry['dev_auc'], 'boundary_bce': entry['boundary_bce'],
                                       'predicted_real': entry['predicted_real'], 'predicted_AI': entry['predicted_AI'],
                                       'checkpoint': candidate['checkpoint'], 'checkpoint_sha256': candidate['checkpoint_sha256'],
                                       'submission': candidate['submission'], 'submission_sha256': candidate['submission_sha256'],
                                       'competition_accuracy': None})
        effects.append({'experiment': variant, 'parent': 'E0' if variant != 'E0' else 'GJ_recipe',
                        'change': {'E0': 'EMA inference alongside matched raw trajectory', 'E1': '25% mild resampling before original JPEG slot',
                                   'P1': 'uniform 2x2 reference positions during training'}[variant],
                        'completed_epochs': len(records), 'formal_updates': records[-1]['global_step'],
                        'verdict': 'inconclusive_for_competition', 'competition_accuracy': None,
                        'reason': 'Development and unlabeled test stability are separate from actual competition accuracy'})
    table(STATE / 'test_distribution_all_models.csv', all_results)
    table(STATE / 'test_stability_windows.csv', run_summary)
    table(STATE / 'selected_candidates.csv', selection_rows)
    table(STATE / 'parameter_effect_map.csv', effects)
    wide_rows = []
    for epoch in range(1, 41):
        row = {'epoch': epoch}
        for variant in VARIANTS:
            for kind in ('raw', 'ema'):
                entry = next((item for item in all_results if item['variant'] == variant and item['kind'] == kind and item['epoch'] == epoch), None)
                for field in ('predicted_real', 'predicted_AI', 'adjacent_flips', 'adjacent_real_to_AI', 'adjacent_AI_to_real'):
                    row[f'{variant}_{kind}_{field}'] = entry.get(field) if entry else None
        wide_rows.append(row)
    table(STATE / 'test_distribution_side_by_side.csv', wide_rows)
    save_json(STATE / 'workbook_data.json', {'distribution': all_results, 'stability': run_summary, 'candidates': selection_rows,
              'methods': [name for name in VARIANTS if any(row['variant'] == name for row in all_results)]})
    save_json(STATE / 'independent_report_review.json', {'passed': True, 'complete_requested': arguments.complete,
              'test_outputs_independently_recounted': len(receipts), 'test_rows_per_output': 1000,
              'prediction_identity_and_hashes_verified': True, 'receipts': receipts,
              'curves': 'Raw unsmoothed observations; training uses augmentation; EMA has evaluation only',
              'test_accuracy_available': False})
    lines = ['# 下一轮实验结果', '', '当前已报告比赛最好仍为GJ34=0.759；本轮新候选及固定融合尚无比赛反馈。', '',
             '测试稳定性由完整1000张逐轮输出独立重算，未使用测试标签；候选由预先固定的开发指标规则选择。', '',
             '| 模型 | 权重 | 窗口 | 相邻改判中位数 | 最大改判 | AI数范围 |', '|---|---|---|---:|---:|---|']
    for row in run_summary:
        if row['window'] not in ('16-30', '31-40'):
            continue
        lines.append(f'| {row["variant"]} | {row["kind"]} | {row["window"]} | {row["median_test_adjacent_flips"]:.1f} | '
                     f'{row["max_test_adjacent_flips"]} | {row["test_AI_min"]}—{row["test_AI_max"]} |')
    lines.extend(['', '## 已冻结候选', '', '| 模型 | 权重 | 轮次 | 开发Acc | 开发BCE | 边界BCE | 测试真实/AI |',
                  '|---|---|---:|---:|---:|---:|---|'])
    for row in selection_rows:
        lines.append(f'| {row["variant"]} | {row["kind"]} | {row["epoch"]} | {row["dev_accuracy"]:.2%} | '
                     f'{row["dev_bce"]:.4f} | {row["boundary_bce"]:.4f} | {row["predicted_real"]}/{row["predicted_AI"]} |')
    lines.extend(['', '候选权重、提交路径和哈希见selected_candidates.csv；全部逐轮分布见test_distribution_all_models.csv及并列表。',
                  '测试AI数量接近500、波动减少或开发分数更好均不能替代比赛Accuracy。未自动提交、改阈值或按测试比例筛点。',
                  '本轮保持全部逐轮轻量权重，未移动或删除已归档历史权重。'])
    (STATE / '结果报告.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({'passed': True, 'test_outputs_recounted': len(receipts), 'models': len(effects), 'candidates': len(selection_rows)}))


if __name__ == '__main__':
    main()

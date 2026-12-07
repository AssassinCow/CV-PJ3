import csv
import json
from pathlib import Path

import optimization_v4 as shared
import optimization_v4_report as plots
from methods_v5_models import VARIANTS

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/methods_v5_20261127'


def report():
    distributions, candidates, matched, effects = [], [], [], []
    lines = ['# Methods v5实验状态与提交索引', '',
             '当前已测最好为GJ34=0.759；下列新模型比赛分数未知。全部阈值0.5，未自动上传。', '',
             '| 模型 | 已完成轮数 | 普通最佳开发Acc / BCE | 状态 |', '|---|---:|---|---|']
    plots.STATE = STATE
    for variant in VARIANTS:
        target = ROOT / f'runs/MV5_{variant}_s17'
        if not (target / 'metrics.jsonl').exists():
            continue
        records = shared.bridge.read_metrics(target / 'metrics.jsonl')
        if not records:
            continue
        rows = []
        source = target / 'test_epoch_distribution.csv'
        if source.exists():
            with source.open(encoding='utf-8-sig', newline='') as handle:
                for record in csv.DictReader(handle):
                    converted = {}
                    for name, value in record.items():
                        if name in ('variant', 'kind'):
                            converted[name] = value
                        elif value in ('', 'None'):
                            converted[name] = None
                        elif value in ('True', 'False'):
                            converted[name] = value == 'True'
                        else:
                            converted[name] = float(value)
                    if int(converted['epoch']) <= records[-1]['epoch']:
                        rows.append(converted)
        rows_by_key = {(int(row['epoch']), row['kind']): row for row in rows}
        for record in records:
            for kind in ('raw', 'ema'):
                summary = rows_by_key[(record['epoch'], kind)]
                summary['epoch'] = record['epoch']
                summary['learning_rate'] = record['learning_rate']
                for metric in ('real_recall', 'fake_recall'):
                    summary[f'dev_{metric}'] = record['weights'][kind]['dev'][metric]
                if record['epoch'] in (10, 20, 34, 40):
                    matched.append({'variant': variant, 'kind': kind, 'epoch': record['epoch'],
                                    **record['weights'][kind]['dev'],
                                    'boundary_bce': record['weights'][kind]['boundary_bce'],
                                    'predicted_real': summary['predicted_real'], 'predicted_AI': summary['predicted_AI']})
        distributions.extend(rows)
        shared.table(STATE / f'test_distribution_{variant}.csv', rows)
        plots.plot_variant(variant, records, rows)
        best = min(records, key=lambda row: row['weights']['raw']['dev']['bce'])
        completed = (STATE / f'delivery/{variant}/verification.json').exists()
        lines.append(f'| {variant} | {len(records)} | {best["weights"]["raw"]["dev"]["accuracy"]:.2%} / '
                     f'{best["weights"]["raw"]["dev"]["bce"]:.4f}，第{best["epoch"]}轮 | '
                     + ('训练与导出已核验' if completed else '进行中') + ' |')
        effects.append({'experiment': variant, 'completed_epochs': len(records), 'formal_updates': records[-1]['global_step'],
                        'competition_accuracy': None, 'verdict': 'inconclusive_until_competition_feedback',
                        'raw_native_best_epoch': best['epoch'], 'raw_native_best_bce': best['weights']['raw']['dev']['bce']})
        if completed:
            for receipt in shared.bridge.load_json(STATE / f'delivery/{variant}/verification.json')['candidates']:
                candidates.append({'variant': variant, 'kind': receipt['kind'], 'epoch': receipt['epoch'],
                                   'roles': ';'.join(receipt['roles']), **receipt['independently_recomputed_dev'],
                                   'predicted_real': receipt['predicted_real'], 'predicted_AI': receipt['predicted_AI'],
                                   'checkpoint': receipt['checkpoint'], 'checkpoint_sha256': receipt['checkpoint_sha256'],
                                   'submission': receipt['submission'], 'submission_sha256': receipt['submission_sha256'],
                                   'competition_accuracy': None})
    for name, values in [('test_distribution_all_models.csv', distributions), ('selected_candidates.csv', candidates),
                         ('matched_epoch_comparison.csv', matched), ('parameter_effect_map.csv', effects)]:
        if values:
            shared.table(STATE / name, values)
    lines += ['', '## 候选提交', '', '| 模型 | 权重 | 角色 | 开发Acc | 开发BCE | 预测真实/AI | 文件 |',
              '|---|---|---|---:|---:|---|---|']
    for candidate in candidates:
        lines.append(f'| {candidate["variant"]} | {candidate["kind"]} {candidate["epoch"]} | {candidate["roles"]} | '
                     f'{candidate["accuracy"]:.2%} | {candidate["bce"]:.4f} | '
                     f'{candidate["predicted_real"]}/{candidate["predicted_AI"]} | '
                     f'[{Path(candidate["submission"]).name}]({(ROOT / candidate["submission"]).as_posix()}:1) |')
    lines += ['', '每轮预测不是每轮提交。测试没有逐图标签，数量和波动不是准确率。',
              '每模型图表位于figures/，普通与EMA分别显示，原值未平滑。训练指标来自增强输入。',
              '监测按用户最新要求每1200秒落盘到monitor_20min.jsonl。']
    (STATE / '结果与提交索引.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    shared.save_json(STATE / 'workbook_data.json', {'distribution': distributions, 'candidates': candidates,
                                                   'matched_comparison': matched, 'competition_best_reported': 0.759})
    shared.save_json(STATE / 'report_verification.json', {'completed_models': [row['experiment'] for row in effects if row['completed_epochs'] == 40],
                                                        'distribution_rows': len(distributions), 'candidate_count': len(candidates),
                                                        'test_labels_available': False, 'curves_smoothed': False})


if __name__ == '__main__':
    report()

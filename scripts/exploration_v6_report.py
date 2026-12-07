import csv
from pathlib import Path

import methods_v5 as runtime
import optimization_v4_report as figures


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/exploration_v6_20261128'
VARIANTS = ('M1', 'F1', 'R0', 'R1', 'M2', 'M2D', 'R2')


def report():
    figures.STATE = STATE
    distributions, candidates, comparisons = [], [], []
    lines = ['# X6训练、验证与提交索引', '',
             '当前已报告最好系统F0=0.776；新实验的比赛Accuracy未知。原始曲线未平滑，预测数量不代表准确率。', '',
             '| 模型 | 完成轮数 | 普通最佳开发Acc / BCE | EMA最佳开发Acc / BCE |',
             '|---|---:|---|---|']
    for variant in VARIANTS:
        target = ROOT / f'runs/X6_{variant}_s17'
        if not (target / 'metrics.jsonl').exists():
            continue
        records = runtime.bridge.read_metrics(target / 'metrics.jsonl')
        if not records:
            continue
        with (target / 'test_epoch_distribution.csv').open(encoding='utf-8-sig', newline='') as handle:
            rows = list(csv.DictReader(handle))
        converted = []
        for row in rows:
            entry = {}
            for name, value in row.items():
                entry[name] = value if name in ('variant', 'kind') else None if value in ('', 'None') else value == 'True' if value in ('True', 'False') else float(value)
            converted.append(entry)
        runtime.table(STATE / f'test_distribution_{variant}.csv', converted)
        distributions.extend(converted)
        figures.plot_variant(variant, records, converted)
        best = {kind: min(records[5:] if kind == 'ema' and len(records) > 5 else records,
                          key=lambda row: row['weights'][kind]['dev']['bce']) for kind in ('raw', 'ema')}
        values = []
        for kind in ('raw', 'ema'):
            metrics = best[kind]['weights'][kind]['dev']
            values.append(f'{metrics["accuracy"]:.2%} / {metrics["bce"]:.4f}，第{best[kind]["epoch"]}轮')
        lines.append(f'| {variant} | {len(records)} | {values[0]} | {values[1]} |')
        for record in records:
            if record['epoch'] in (10, 20, 34, 40):
                for kind in ('raw', 'ema'):
                    comparisons.append({'variant': variant, 'kind': kind, 'epoch': record['epoch'],
                                        **record['weights'][kind]['dev'],
                                        'boundary_bce': record['weights'][kind]['boundary_bce']})
        completed = STATE / f'delivery/{variant}/verification.json'
        if completed.exists():
            for candidate in runtime.bridge.load_json(completed)['candidates']:
                candidates.append({'variant': variant, 'kind': candidate['kind'], 'epoch': candidate['epoch'],
                                   'roles': ';'.join(candidate['roles']), **candidate['independently_recomputed_dev'],
                                   'predicted_real': candidate['predicted_real'], 'predicted_AI': candidate['predicted_AI'],
                                   'checkpoint': candidate['checkpoint'], 'checkpoint_sha256': candidate['checkpoint_sha256'],
                                   'submission': candidate['submission'], 'submission_sha256': candidate['submission_sha256'],
                                   'competition_accuracy': None})
    for name, rows in [('test_distribution_all_models.csv', distributions), ('selected_candidates.csv', candidates),
                       ('matched_epoch_comparison.csv', comparisons)]:
        if rows:
            runtime.table(STATE / name, rows)
    lines += ['', '## 原协议预选文件', '', '| 模型 | 权重 | 开发Acc | 开发BCE | 预测真实/AI | 文件 |',
              '|---|---|---:|---:|---|---|']
    for candidate in candidates:
        lines.append(f'| {candidate["variant"]} | {candidate["kind"]} {candidate["epoch"]} | '
                     f'{candidate["accuracy"]:.2%} | {candidate["bce"]:.4f} | '
                     f'{candidate["predicted_real"]}/{candidate["predicted_AI"]} | '
                     f'[CSV]({(ROOT / candidate["submission"]).as_posix()}:1) |')
    lines += ['', '原图最优、中期与处理取舍候选均保留，读取任何新比赛反馈前再按曲线和风险冻结每模型普通/EMA各一份正式主候选。',
              '每20分钟监测见monitor_20min.jsonl；模型训练输入包含增强，不能与原图开发损失直接等同。',
              'F1保留原FR常数学习率；图中30.5轮竖线只是统一图表参考，不代表F1在此处降低学习率。',
              'R模型每次预测使用两个固定视图，但每个原图只有一个最终logit。']
    (STATE / '结果与提交索引.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    runtime.save_json(STATE / 'report_verification.json', {'distribution_rows': len(distributions),
                      'candidate_count': len(candidates), 'test_labels_available': False, 'curves_smoothed': False})


if __name__ == '__main__':
    report()

from pathlib import Path

import exploration_v6_report as previous


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/training_pool_v7_20261128'


def plot_variant(variant, records, rows):
    plotting = previous.figures.plt
    output = STATE / 'figures'
    output.mkdir(parents=True, exist_ok=True)
    updates = [row['global_step'] / 1000 for row in records]
    with plotting.rc_context({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42,
                              'axes.spines.top': False, 'axes.spines.right': False}):
        figure, axes = plotting.subplots(3, 2, figsize=(10, 10), layout='constrained')
        axes[0, 0].plot(updates, [row['train_bce'] for row in records], color='#777777', label='Train, augmented')
        axes[0, 1].plot(updates, [row['train_accuracy'] for row in records], color='#777777', label='Train, augmented')
        for kind, color, style in [('raw', '#0072B2', '-'), ('ema', '#D55E00', '--')]:
            selected = [row for row in rows if row['kind'] == kind]
            for axis, values in [(axes[0, 0], [row['dev_bce'] for row in selected]),
                                 (axes[0, 1], [row['dev_accuracy'] for row in selected])]:
                axis.plot(updates, values, color=color, linestyle=style, label=f'Dev, {kind}')
            for axis, field in [(axes[1, 0], 'predicted_AI'), (axes[1, 1], 'adjacent_flips'),
                                (axes[2, 0], 'adjacent_mean_abs_logit_change'), (axes[2, 1], 'adjacent_spearman')]:
                axis.plot(updates, [row.get(field, float('nan')) for row in selected], color=color,
                          linestyle=style, marker='o', markersize=2.5, label=kind)
        settings = [(axes[0, 0], 'Training and development loss', 'BCE'),
                    (axes[0, 1], 'Training and development accuracy', 'Accuracy'),
                    (axes[1, 0], 'Test predicted AI count', 'Images out of 1000'),
                    (axes[1, 1], 'Test adjacent-block decision changes', 'Images out of 1000'),
                    (axes[2, 0], 'Test adjacent-block logit movement', 'Mean absolute logit change'),
                    (axes[2, 1], 'Test adjacent-block ranking correlation', 'Spearman correlation')]
        for axis, title, ylabel in settings:
            axis.set(title=title, xlabel='Optimizer updates (thousands)', ylabel=ylabel)
            axis.grid(axis='y', alpha=0.15)
            axis.legend(fontsize=8)
            if updates[-1] >= 0.875 and variant != 'F1':
                axis.axvline(0.875, color='#999999', linestyle=':', linewidth=0.8)
            if updates[-1] >= 5.25 and variant != 'F1':
                axis.axvline(5.25, color='#999999', linestyle='-.', linewidth=0.8)
        axes[0, 1].set_ylim(0, 1.02)
        axes[1, 0].set_ylim(0, 1000)
        axes[1, 1].set_ylim(bottom=0)
        axes[2, 0].set_ylim(bottom=0)
        axes[2, 1].set_ylim(-1, 1.02)
        figure.suptitle(f'P68 {variant}: 6800 fit images; raw values; test labels unavailable', fontsize=11)
        figure.savefig(output / f'{variant}_training_and_test.png', dpi=140)
        figure.savefig(output / f'{variant}_training_and_test.pdf')
        plotting.close(figure)


def report():
    previous.STATE = STATE
    previous.VARIANTS = ('B0', 'M1', 'F1', 'R0', 'R1', 'M2', 'M2D', 'R2')
    lines = ['# P68：6800张训练的固定更新预算实验', '',
             '图表横轴是每175次更新的评价块，不是完整数据轮次；40块共7000更新、224000次原图曝光。',
             '6800张训练、原1200张开发不变，原audit1200现已参与训练，不能再用于该模型的留出评价。', '',
             '| 模型 | 完成评价块 | 普通最佳开发Acc/BCE | EMA最佳开发Acc/BCE |', '|---|---:|---|---|']
    candidates, distributions = [], []
    for variant in previous.VARIANTS:
        target = ROOT / f'runs/P68_{variant}_s17'
        if not (target / 'metrics.jsonl').exists():
            continue
        records = previous.runtime.bridge.read_metrics(target / 'metrics.jsonl')
        raw_rows = previous.figures.read_csv(target / 'test_epoch_distribution.csv')
        rows = []
        for row in raw_rows:
            converted = {}
            for name, value in row.items():
                converted[name] = value if name in ('variant', 'kind', 'evaluation_unit') else None if value in ('', 'None') else value == 'True' if value in ('True', 'False') else float(value)
            rows.append(converted)
        distributions.extend(rows)
        previous.runtime.table(STATE / f'test_distribution_{variant}.csv', rows)
        plot_variant(variant, records, rows)
        descriptions = []
        for kind in ('raw', 'ema'):
            selected = min(records[5:] if kind == 'ema' and len(records) > 5 else records,
                           key=lambda row: row['weights'][kind]['dev']['bce'])
            metrics = selected['weights'][kind]['dev']
            descriptions.append(f'{metrics["accuracy"]:.2%}/{metrics["bce"]:.4f}，block{selected["epoch"]}={selected["global_step"]}步')
        lines.append(f'| {variant} | {len(records)} | {descriptions[0]} | {descriptions[1]} |')
        path = STATE / f'delivery/{variant}/verification.json'
        if path.exists():
            for candidate in previous.runtime.bridge.load_json(path)['candidates']:
                candidates.append({'variant': variant, 'kind': candidate['kind'], 'evaluation_block': candidate['epoch'],
                                   'global_step': candidate['epoch'] * 175, **candidate['independently_recomputed_dev'],
                                   'predicted_real': candidate['predicted_real'], 'predicted_AI': candidate['predicted_AI'],
                                   'checkpoint': candidate['checkpoint'], 'checkpoint_sha256': candidate['checkpoint_sha256'],
                                   'submission': candidate['submission'], 'submission_sha256': candidate['submission_sha256']})
    if distributions:
        previous.runtime.table(STATE / 'test_distribution_all_models.csv', distributions)
    if candidates:
        previous.runtime.table(STATE / 'selected_candidates.csv', candidates)
    lines += ['', '## 提交候选', '', '| 模型 | 权重/评价块 | 开发Acc | 测试真实/AI | CSV |', '|---|---|---:|---|---|']
    for candidate in candidates:
        lines.append(f'| {candidate["variant"]} | {candidate["kind"]} block{candidate["evaluation_block"]} | '
                     f'{candidate["accuracy"]:.2%} | {candidate["predicted_real"]}/{candidate["predicted_AI"]} | '
                     f'[CSV]({(ROOT / candidate["submission"]).as_posix()}:1) |')
    lines += ['', '新实验比赛成绩未知。F0=0.776仍为已报告最好系统；数据增加的实际收益需比赛反馈确认。',
              '图形横轴使用Optimizer updates，避免将评价块误读为完整数据轮次；原值不平滑。']
    (STATE / '结果与提交索引.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    report()

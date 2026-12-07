import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'research/architecture_methods_v1_20261126/training_validation_curves'
RUNS = {
    'MR': ('MambaOut-Femto', 'AM1R1_MR_mambaout_femto_native512_J0_s17'),
    'FR': ('FerretNet-S-Median-3', 'AM1R1_FR_ferretnet_S_median3_native512_J0_s17'),
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rows(run_name):
    source = ROOT / 'runs' / run_name / 'metrics.jsonl'
    source_hash = sha256(source)
    records = [json.loads(line) for line in source.read_text(encoding='utf-8').splitlines() if line.strip()]
    if [record['epoch'] for record in records] != list(range(1, 41)):
        raise ValueError(f'Expected all 40 epochs in chronological order: {source}')
    rows = []
    for record in records:
        row = {
            'epoch': record['epoch'],
            'train_accuracy': record['train_accuracy'],
            'validation_accuracy': record['dev']['accuracy'],
            'train_bce': record['train_bce'],
            'validation_bce': record['dev']['bce'],
            'validation_auc': record['dev']['auc'],
            'learning_rate': record['learning_rate'],
            'train_images': record['train_images'],
            'validation_images': record['dev']['images'],
        }
        if not all(math.isfinite(value) for value in row.values()):
            raise ValueError(f'Nonfinite metric: {source}, epoch {row["epoch"]}')
        if (row['train_images'], row['validation_images']) != (5600, 1200):
            raise ValueError(f'Unexpected sample count: {source}')
        for name in ('train_accuracy', 'validation_accuracy', 'validation_auc'):
            if not 0 <= row[name] <= 1:
                raise ValueError(f'Invalid {name}: {source}')
        if min(row['train_bce'], row['validation_bce']) < 0:
            raise ValueError(f'Negative BCE: {source}')
        rows.append(row)
    return source, source_hash, rows


def save_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with path.open(encoding='utf-8-sig', newline='') as handle:
        saved = list(csv.DictReader(handle))
    if len(saved) != len(rows):
        raise ValueError('CSV row count differs')
    for actual, expected in zip(saved, rows):
        if any(float(actual[name]) != value for name, value in expected.items()):
            raise ValueError('CSV value differs from source log')


def plot_model(method, title, rows, bce_limit):
    epochs = [row['epoch'] for row in rows]
    with plt.rc_context({
        'font.family': 'DejaVu Sans',
        'font.size': 10,
        'axes.titlesize': 12,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'pdf.fonttype': 42,
    }):
        figure = plt.figure(figsize=(11.5, 4.9), layout='constrained')
        grid = figure.add_gridspec(2, 2, height_ratios=(1, 0.13))
        accuracy_axis = figure.add_subplot(grid[0, 0])
        loss_axis = figure.add_subplot(grid[0, 1])
        footer = figure.add_subplot(grid[1, :])
        footer.axis('off')
        styles = (
            ('train', 'Training (augmented; n=5,600)', '#0072B2', '-', 'o'),
            ('validation', 'Validation (raw; n=1,200)', '#D55E00', '--', 's'),
        )
        for prefix, label, color, line_style, marker in styles:
            accuracy_values = [100 * row[f'{prefix}_accuracy'] for row in rows]
            loss_values = [row[f'{prefix}_bce'] for row in rows]
            for axis, values in ((accuracy_axis, accuracy_values), (loss_axis, loss_values)):
                artist, = axis.plot(
                    epochs, values, label=label, color=color, linestyle=line_style,
                    marker=marker, markersize=3.5, linewidth=1.6,
                )
                if list(artist.get_xdata()) != epochs or list(artist.get_ydata()) != values:
                    raise ValueError('Plotted observations differ from source metrics')
        accuracy_axis.set(title='Accuracy', ylabel='Accuracy (%)', ylim=(0, 100))
        accuracy_axis.yaxis.set_major_locator(MultipleLocator(20))
        loss_axis.set(title='Binary cross-entropy', ylabel='BCE loss', ylim=(0, bce_limit))
        for axis in (accuracy_axis, loss_axis):
            axis.set(xlabel='Epoch', xlim=(0, 41))
            axis.set_xticks([1, 5, 10, 15, 20, 25, 30, 35, 40])
            axis.grid(alpha=0.22, linewidth=0.7)
            axis.legend(loc='best', fontsize=9, framealpha=0.95)
        figure.suptitle(
            f'{title} ({method}) | Training and validation | Epochs 1-40\n'
            'Seed 17; native 512 x 512; every epoch shown; no smoothing',
            fontsize=13,
        )
        footer.text(
            0.5, 0.5,
            'Training: epoch averages, augmented inputs, changing weights, train mode.\n'
            'Validation: raw images, end-of-epoch weights, eval mode, FP32. Shared axis limits across models.',
            ha='center', va='center', fontsize=9, color='#333333',
        )
        figure.savefig(OUTPUT / f'{method}_training_validation.png', dpi=130, facecolor='white')
        figure.savefig(OUTPUT / f'{method}_training_validation.pdf', facecolor='white')
        plt.close(figure)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sources = {method: load_rows(run_name) for method, (_, run_name) in RUNS.items()}
    maximum_bce = max(
        max(row['train_bce'], row['validation_bce'])
        for _, _, rows in sources.values() for row in rows
    )
    bce_limit = math.ceil(maximum_bce * 1.05 * 10) / 10
    reviews = {}
    for method, (title, _) in RUNS.items():
        source, source_hash, rows = sources[method]
        save_csv(OUTPUT / f'{method}_curve_data.csv', rows)
        plot_model(method, title, rows, bce_limit)
        image_path = OUTPUT / f'{method}_training_validation.png'
        with Image.open(image_path) as image:
            image.load()
            image_size = list(image.size)
        if sha256(source) != source_hash:
            raise ValueError(f'Source log changed while plotting: {source}')
        files = [OUTPUT / f'{method}_curve_data.csv', image_path,
                 OUTPUT / f'{method}_training_validation.pdf']
        reviews[method] = {
            'model': title,
            'source': str(source.relative_to(ROOT)),
            'source_sha256': source_hash,
            'epochs': len(rows),
            'png_size': image_size,
            'csv_and_plotted_values_match_source': True,
            'last_epoch_metrics': rows[-1],
            'files': {path.name: sha256(path) for path in files},
        }
    provenance = {
        'passed': True,
        'models': reviews,
        'transformations': ['accuracy displayed as percentage; CSV retains fractions'],
        'smoothing': 'none',
        'exclusions': 'none; all 40 epochs per model',
        'uncertainty': 'none; one seed per model',
        'common_axis_limits': {'accuracy_percent': [0, 100], 'bce': [0, bce_limit]},
        'matplotlib_version': matplotlib.__version__,
        'script_sha256': sha256(Path(__file__)),
        'new_training_or_test_inference': False,
        'interpretation': 'Training and validation input/measurement conditions differ. '
                          'These curves do not measure competition accuracy.',
    }
    (OUTPUT / 'provenance.json').write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + '\n', encoding='utf-8',
    )
    (OUTPUT / '说明.md').write_text(
        '# 两种模型的训练与验证曲线\n\n'
        '- MR：MambaOut-Femto；FR：FerretNet-S-Median-3。各为seed17的1—40轮。\n'
        '- 每个模型分别提供准确率与BCE双面板PNG、PDF及逐轮原始数据CSV。\n'
        '- 未平滑、未删除任何轮次；准确率在图中换算为百分数，CSV保留0—1数值。\n'
        '- 两模型使用相同坐标范围；验证损失尖峰完整保留。\n'
        '- 训练指标：增强图像、训练模式、逐批更新权重的整轮平均；验证指标：'
        '1200张原图、轮末权重、评价模式、FP32。两者测量条件不同。\n'
        '- 曲线仅反映训练与开发集表现；未新增训练、测试推理、检查点选择或比赛提交。\n'
        '- 数据与绘制值已核对，来源和文件SHA256见provenance.json。\n',
        encoding='utf-8',
    )
    print(json.dumps({'passed': True, 'output': str(OUTPUT), 'models': list(reviews)}, ensure_ascii=False))


if __name__ == '__main__':
    main()

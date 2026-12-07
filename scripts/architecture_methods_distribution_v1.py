import json
from pathlib import Path
import subprocess
import sys
import threading


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import numpy as np
import torch

import architecture_methods_v1 as architecture
import processing_bridge_v2_distribution as common
from audit_competition_update import DATA, read_csv, require, save_json, write_csv
from canonical95 import run_lock
from src.data import file_sha256


STATE = architecture.STATE / 'test_distribution_all_epochs'
NAMES = {'MR': 'MambaOut-Femto', 'FR': 'FerretNet-S-Median-3'}


def status(phase, **values):
    save_json(STATE / 'status.json', {'phase': phase, 'at': architecture.bridge.timestamp(),
              'pid': architecture.os.getpid(), **values})


def candidates():
    result = []
    for method in architecture.RUNS:
        config = architecture.bridge.load_json(architecture.folder(method) / 'config.json')
        require(config == architecture.config_for(method, config['microbatch']), 'Frozen architecture source/config changed')
        manifest = read_csv(architecture.STATE / f'checkpoint_manifest_{method}.csv')
        require([int(row['epoch']) for row in manifest] == list(range(1, 41)), 'All40epochs not present')
        exports = architecture.bridge.load_json(architecture.STATE / 'delivery' / method / 'summary.json')['candidates']
        records = {row['epoch']: row for row in architecture.bridge.read_metrics(architecture.folder(method) / 'metrics.jsonl')}
        for row in manifest:
            epoch = int(row['epoch'])
            path = ROOT / row['path']
            require(file_sha256(path) == row['sha256'], 'Archived checkpoint changed')
            prior = next((item for item in exports if item['epoch'] == epoch and item['checkpoint_sha256'] == row['sha256']), None)
            result.append({'method': method, 'epoch': epoch, 'checkpoint': row['path'], 'checkpoint_sha256': row['sha256'],
                           'model_state_sha256': row['model_state_sha256'], 'reuse_receipt': prior,
                           'development_record': records[epoch]})
    return result


def evaluate(candidate, batches, template, probe_loader):
    method, epoch = candidate['method'], candidate['epoch']
    output = STATE / method / f'epoch{epoch:03d}'
    receipt_path = output / 'verification.json'
    if receipt_path.exists():
        receipt = architecture.bridge.load_json(receipt_path)
        require(receipt['checkpoint_sha256'] == candidate['checkpoint_sha256'], 'Cached checkpoint identity differs')
        require(file_sha256(output / 'test_predictions.csv') == receipt['predictions_sha256'], 'Cached prediction hash differs')
        rows = common.numeric(read_csv(output / 'test_predictions.csv'))
        common.validate_predictions(rows, template)
        return rows, receipt
    status('inference', method=method, epoch=epoch)
    prior = candidate['reuse_receipt']
    if prior:
        original = ROOT / prior['submission']
        require(file_sha256(original) == prior['submission_sha256'], 'Previous submission hash differs')
        rows = common.numeric(read_csv(original.parent / 'test_predictions.csv'))
        exported = read_csv(original)
        require([(row['image_id'], row['prediction']) for row in rows] ==
                [(row['image_id'], int(row['label'])) for row in exported], 'Frozen predictions differ')
        source = 'reused_verified_exact_checkpoint'
        replay_difference = prior['dev_batch_replay_max_difference']
    else:
        saved = torch.load(ROOT / candidate['checkpoint'], map_location='cpu', weights_only=False)
        require(saved['epoch'] == epoch and saved['global_step'] == epoch * 175, 'Wrong checkpoint epoch')
        require(architecture.bridge.digest(saved['model']) == candidate['model_state_sha256'], 'Model tensor hash differs')
        model = architecture.models.build_model(method).cuda()
        model.load_state_dict(saved['model'], strict=True)
        observed = architecture.bridge.predict(model, probe_loader, forward_batch=4)
        recorded = {row['image_id']: row for row in read_csv(architecture.folder(method) / f'dev/epoch{epoch:03d}.csv')}
        require(all(row['image_id'] in recorded for row in observed), 'Probe ID not in recorded dev')
        replay_difference = max(abs(row['logit'] - float(recorded[row['image_id']]['logit'])) for row in observed)
        require(replay_difference <= 1e-4, 'Development probe replay differs')
        rows = architecture.bridge.predict(model, batches)
        source = 'new_native512_strict_FP32_inference'
        del model, saved
        torch.cuda.empty_cache()
    common.validate_predictions(rows, template)
    write_csv(output / 'test_predictions.csv', rows)
    receipt = {key: candidate[key] for key in ('method', 'epoch', 'checkpoint', 'checkpoint_sha256', 'model_state_sha256')}
    receipt.update({'source': source, 'rows': len(rows), 'threshold': 0.5,
                    'predictions_sha256': file_sha256(output / 'test_predictions.csv'),
                    'dev_probe_max_difference': replay_difference, 'new_training_updates': 0,
                    'test_labels_available': False, 'selection_changed': False})
    save_json(receipt_path, receipt)
    print(json.dumps({'method': method, 'epoch': epoch, 'real': sum(row['prediction'] == 0 for row in rows),
                      'AI': sum(row['prediction'] == 1 for row in rows), 'source': source}), flush=True)
    return rows, receipt


def summary(candidate, rows, previous):
    result = common.summarize(candidate['method'], candidate['epoch'], rows, previous)
    result['method'] = result.pop('variant')
    result['previous_epoch'] = result.pop('previous_saved_epoch')
    result['flips_vs_previous_epoch'] = result.pop('flips_vs_previous_saved')
    record = candidate['development_record']
    result.update({'train_accuracy': record['train_accuracy'], 'raw_dev_accuracy': record['dev']['accuracy'],
                   'raw_dev_bce': record['dev']['bce'], 'raw_dev_auc': record['dev']['auc'],
                   'learning_rate': record['learning_rate']})
    probabilities = np.asarray([row['probability'] for row in rows])
    result.update({f'probability_{start:02d}_{start + 10:02d}_count':
                   int(np.sum((probabilities >= start / 100) &
                              ((probabilities < (start + 10) / 100) if start < 90 else (probabilities <= 1))))
                   for start in range(0, 100, 10)})
    require(sum(value for key, value in result.items() if key.startswith('probability_') and key.endswith('_count')) == 1000,
            'Probability histogram count differs')
    if previous:
        require(previous[0] == candidate['epoch'] - 1, 'Adjacent analysis requires consecutive epochs')
    return result


def plots(summaries):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    styles = {'MR': ('#0072B2', 'o'), 'FR': ('#D55E00', 's')}
    with plt.rc_context({'font.size': 10, 'pdf.fonttype': 42}):
        figure, axes = plt.subplots(3, 1, figsize=(11, 9), layout='constrained', sharex=True)
        for method, (color, marker) in styles.items():
            selected = [row for row in summaries if row['method'] == method]
            epochs = [row['epoch'] for row in selected]
            axes[0].plot(epochs, [row['predicted_AI'] for row in selected], color=color, marker=marker,
                         markersize=3, label=NAMES[method])
            axes[1].plot(epochs, [row['mean_AI_probability'] for row in selected], color=color, marker=marker,
                         markersize=3, label=NAMES[method])
            axes[2].plot(epochs[1:], [row['flips_vs_previous_epoch'] for row in selected[1:]], color=color,
                         marker=marker, markersize=3, label=NAMES[method])
        axes[0].set(ylabel='Images predicted AI', ylim=(0, 1000))
        axes[1].set(ylabel='Mean predicted AI probability', ylim=(0, 1))
        axes[2].set(ylabel='Changed decisions vs previous epoch', xlabel='Epoch', ylim=(0, 1000))
        for axis in axes:
            axis.grid(alpha=0.2)
            axis.legend(loc='best')
            axis.set_xlim(0, 41)
        axes[2].set_xticks([1, 5, 10, 15, 20, 25, 30, 35, 40])
        figure.suptitle('All40 checkpoints per model: 1000 test images, FP32, threshold0.5\n'
                        'Observed values without smoothing; test accuracy/recall unavailable')
        figure.savefig(STATE / 'all_epoch_test_distribution.pdf')
        figure.savefig(STATE / 'all_epoch_test_distribution.png', dpi=125, facecolor='white')
        plt.close(figure)


def write_tables(summaries, wide_by_method):
    write_csv(STATE / 'distribution_summary.csv', summaries)
    for method in architecture.RUNS:
        selected = [row for row in summaries if row['method'] == method]
        write_csv(STATE / f'distribution_{method}.csv', selected)
        write_csv(STATE / f'per_image_{method}.csv', wide_by_method[method])
        lines = [f'# {NAMES[method]}：每轮测试预测分布', '',
                 '第1—40轮全部权重；固定1000张、原生512、FP32、阈值0.5。只做推理，没有训练或排行榜提交。', '',
                 '| 轮次 | 预测真实 | 预测AI | 平均AI概率 | 中位AI概率 | 相邻改判 | 真实→AI | AI→真实 |',
                 '|---:|---:|---:|---:|---:|---:|---:|---:|']
        for row in selected:
            previous = [str(row[key]) if row[key] != '' else '—'
                        for key in ('flips_vs_previous_epoch', 'real_to_AI', 'AI_to_real')]
            lines.append(f'| {row["epoch"]} | {row["predicted_real"]} | {row["predicted_AI"]} | '
                         f'{row["mean_AI_probability"]:.4f} | {row["median_AI_probability"]:.4f} | ' + ' | '.join(previous) + ' |')
        lines.extend(['', 'CSV另含概率10%/90%分位数、0.4—0.6区间数量、10档概率直方图、相邻排序相关与平均logit变化。',
                      '测试无标签；预测数量、概率与置信度不等于Accuracy/AUC/两类召回。原候选及阈值没有改变。'])
        (STATE / f'逐轮分布_{method}.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    by_key = {(row['method'], row['epoch']): row for row in summaries}
    side_by_side = []
    for epoch in range(1, 41):
        row = {'epoch': epoch}
        for method in architecture.RUNS:
            values = by_key[(method, epoch)]
            row.update({f'{method}_{name}': values[name] for name in
                        ('predicted_real', 'predicted_AI', 'mean_AI_probability', 'flips_vs_previous_epoch')})
        side_by_side.append(row)
    write_csv(STATE / 'side_by_side.csv', side_by_side)
    save_json(STATE / 'workbook_data.json', {'summary': side_by_side,
              'MR': [row for row in summaries if row['method'] == 'MR'],
              'FR': [row for row in summaries if row['method'] == 'FR'],
              'notes': ['MR=MambaOut-Femto; FR=FerretNet-S-Median-3',
                        'Each model: all40epochs; same1000images; native512; strictFP32; threshold0.5',
                        'No test labels or new competition score; class counts are predictions only',
                        'Adjacent flips compare epoch t with t-1; epoch1 has no predecessor',
                        'Existing primary/fixed20 selections unchanged; no training or automatic upload']})


def monitor(stop):
    while not stop.wait(1200):
        try:
            gpu = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader'],
                                 capture_output=True, text=True, timeout=10).stdout.strip()
            architecture.bridge.append_json(STATE / 'monitor_20min.jsonl', {'at': architecture.bridge.timestamp(),
                                             'status': architecture.bridge.load_json(STATE / 'status.json'), 'GPU': gpu})
        except Exception as error:
            architecture.bridge.append_json(STATE / 'monitor_errors.jsonl', {'at': architecture.bridge.timestamp(), 'error': repr(error)})


def main():
    STATE.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    thread = threading.Thread(target=monitor, args=(stop,), daemon=True)
    thread.start()
    try:
        with run_lock(STATE):
            architecture.bridge.current.setup()
            template = read_csv(DATA / 'sample_submission.csv')
            tests = read_csv(architecture.bridge.current.STATE / 'test_manifest.csv')
            batches = architecture.bridge.loader(architecture.bridge.full.FullTest(tests))
            dev = architecture.bridge.current.read_split(architecture.bridge.current.MANIFEST, 'dev')
            probe_loader = architecture.bridge.loader(architecture.bridge.full.FullEvaluation([(row, 'raw') for row in dev[:8]]),
                                                     batch_size=8)
            registered = candidates()
            contract = {'scope': 'Botharchitecturemodels_all40savedepochs', 'models': 80, 'test_images_per_model': 1000,
                        'new_training_updates': 0, 'threshold': 0.5, 'precision': 'FP32',
                        'candidates': [{key: row[key] for key in ('method', 'epoch', 'checkpoint', 'checkpoint_sha256', 'model_state_sha256')}
                                       for row in registered], 'candidate_selection_changed': False}
            contract_path = STATE / 'contract.json'
            require(not contract_path.exists() or architecture.bridge.load_json(contract_path) == contract,
                    'Distribution contract changed')
            save_json(contract_path, contract)
            summaries, receipts, previous = [], [], {}
            wide = {method: [{'image_id': row['image_id']} for row in template] for method in architecture.RUNS}
            for candidate in registered:
                rows, receipt = evaluate(candidate, batches, template, probe_loader)
                method, epoch = candidate['method'], candidate['epoch']
                summaries.append(summary(candidate, rows, previous.get(method)))
                receipts.append(receipt)
                previous[method] = (epoch, rows)
                for joined, row in zip(wide[method], rows):
                    prefix = f'epoch{epoch:03d}'
                    joined[prefix + '_prediction'] = row['prediction']
                    joined[prefix + '_probability'] = row['probability']
                    joined[prefix + '_logit'] = row['logit']
                write_csv(STATE / 'distribution_summary_partial.csv', summaries)
            write_tables(summaries, wide)
            plots(summaries)
            receipt = {'passed': True, 'epochs_per_model': 40, 'models': 80, 'images_per_model': 1000,
                       'new_training_updates': 0, 'new_test_passes': sum(row['source'].startswith('new') for row in receipts),
                       'reused_verified_test_passes': sum(row['source'].startswith('reused') for row in receipts),
                       'receipts': receipts, 'summary_sha256': file_sha256(STATE / 'distribution_summary.csv'),
                       'per_image_sha256': {method: file_sha256(STATE / f'per_image_{method}.csv') for method in architecture.RUNS},
                       'competition_scores_available': False, 'selection_changed': False,
                       'plot': 'Everyepoch observed; no smoothing or uncertainty from fake independent replicates'}
            save_json(STATE / 'verification.json', receipt)
            status('completed', models=80, epochs_per_model=40, new_training_updates=0)
            print(json.dumps({'completed': True, 'models': 80, 'new_training_updates': 0}), flush=True)
    finally:
        stop.set()
        thread.join(timeout=2)


if __name__ == '__main__':
    main()

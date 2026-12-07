import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import numpy as np
from scipy.stats import spearmanr
import torch

import processing_bridge_v2 as bridge
from audit_competition_update import DATA, read_csv, require, save_json, write_csv
from canonical95 import run_lock
from src.data import file_sha256
from src.models import build_model


STATE = bridge.STATE / 'test_distribution_saved_epochs'


def numeric(rows):
    return [{**row, 'logit': float(row['logit']), 'probability': float(row['probability']),
             'prediction': int(row['prediction']), 'label': int(row['label'])} for row in rows]


def inventory(variant):
    folder = bridge.directory(variant)
    retention = bridge.load_json(folder / 'checkpoints/retention.json')
    declared = {Path(row['path']).resolve(): row['sha256']
                for row in retention['snapshots'] + list(retention['global_best'].values())}
    exports = bridge.load_json(bridge.STATE / 'delivery' / variant / 'summary.json')['candidates']
    checkpoints = {}
    for path in sorted((folder / 'checkpoints').glob('*.pt')):
        checkpoint_hash = file_sha256(path)
        if path.resolve() in declared:
            require(checkpoint_hash == declared[path.resolve()], 'Saved checkpoint hash mismatch')
        saved = torch.load(path, map_location='cpu', weights_only=False)
        require(saved['config'] == bridge.configuration(variant), 'Checkpoint config mismatch')
        epoch = saved['epoch']
        model_hash = bridge.digest(saved['model'])
        if epoch in checkpoints:
            require(checkpoints[epoch]['model_state_sha256'] == model_hash, 'Different weights for same epoch')
            continue
        prior = next((candidate for candidate in exports if candidate['model_state_sha256'] == model_hash), None)
        checkpoints[epoch] = {'variant': variant, 'epoch': epoch, 'checkpoint': str(path.relative_to(ROOT)),
                              'checkpoint_sha256': checkpoint_hash, 'model_state_sha256': model_hash,
                              'reuse_receipt': prior}
    require(len(checkpoints) == 11, 'Unexpected saved epoch count')
    return [checkpoints[epoch] for epoch in sorted(checkpoints)]


def validate_predictions(rows, template):
    require(len(rows) == len({row['image_id'] for row in rows}) == 1000, 'Prediction count/IDs differ')
    require([row['image_id'] for row in rows] == [row['image_id'] for row in template], 'Official order differs')
    for row in rows:
        require(row['label'] == -1 and np.isfinite(row['logit']) and 0 <= row['probability'] <= 1,
                'Invalid unlabeled prediction')
        require(row['prediction'] == int(row['logit'] >= 0), 'Threshold mismatch')
        expected_probability = float(torch.sigmoid(torch.tensor(row['logit'], dtype=torch.float64)))
        require(abs(row['probability'] - expected_probability) <= 1e-12, 'Probability mismatch')


def evaluate(candidate, batches, template):
    variant, epoch = candidate['variant'], candidate['epoch']
    output = STATE / variant / f'epoch{epoch:03d}'
    receipt_path = output / 'verification.json'
    if receipt_path.exists():
        receipt = bridge.load_json(receipt_path)
        require(receipt['model_state_sha256'] == candidate['model_state_sha256'], 'Cached model identity differs')
        require(file_sha256(output / 'test_predictions.csv') == receipt['predictions_sha256'], 'Cached predictions changed')
        rows = numeric(read_csv(output / 'test_predictions.csv'))
        validate_predictions(rows, template)
        return rows, receipt
    bridge.status('saved_epoch_test_distribution', variant=variant, epoch=epoch)
    prior = candidate['reuse_receipt']
    if prior:
        previous = ROOT / prior['submission']
        require(file_sha256(previous) == prior['submission_sha256'], 'Frozen previous submission changed')
        rows = numeric(read_csv(previous.parent / 'test_predictions.csv'))
        exported = read_csv(previous)
        require([row['prediction'] for row in rows] == [int(row['label']) for row in exported], 'Frozen prediction differs')
        source = 'Reused previously verified exact-weight test predictions'
        replay_difference = prior['dev_batch_replay_max_difference']
    else:
        saved = torch.load(ROOT / candidate['checkpoint'], map_location='cpu', weights_only=False)
        model = build_model('npr').cuda()
        model.load_state_dict(saved['model'], strict=True)
        require(bridge.digest(saved['model']) == candidate['model_state_sha256'], 'Model hash changed')
        development = bridge.current.read_split(bridge.current.MANIFEST, 'dev')
        probe = development[:8]
        observed = bridge.predict(model, bridge.loader(bridge.full.FullEvaluation([(row, 'raw') for row in probe])),
                                  forward_batch=4)
        old = {row['image_id']: row for row in read_csv(bridge.directory(variant) / f'dev/epoch{epoch:03d}.csv')}
        replay_difference = max(abs(row['logit'] - float(old[row['image_id']]['logit'])) for row in observed)
        require(replay_difference <= 1e-4, 'Saved development replay differs')
        rows = bridge.predict(model, batches)
        source = 'New frozen-weight native512 strict-FP32 inference'
        del model, saved
        torch.cuda.empty_cache()
    validate_predictions(rows, template)
    write_csv(output / 'test_predictions.csv', rows)
    receipt = {key: value for key, value in candidate.items() if key != 'reuse_receipt'}
    receipt.update({'predictions_sha256': file_sha256(output / 'test_predictions.csv'), 'source': source,
                    'dev_probe_max_difference': replay_difference, 'rows': len(rows), 'threshold': 0.5,
                    'test_labels_available': False, 'new_training_updates': 0, 'selection_changed': False})
    save_json(receipt_path, receipt)
    print(json.dumps({'variant': variant, 'epoch': epoch, 'predicted_AI': sum(row['prediction'] for row in rows),
                      'source': source}), flush=True)
    return rows, receipt


def summarize(variant, epoch, rows, previous):
    probabilities = np.asarray([row['probability'] for row in rows])
    logits = np.asarray([row['logit'] for row in rows])
    result = {'variant': variant, 'epoch': epoch, 'images': 1000, 'predicted_real': int(np.sum(logits < 0)),
              'predicted_AI': int(np.sum(logits >= 0)), 'mean_AI_probability': float(probabilities.mean()),
              'median_AI_probability': float(np.median(probabilities)),
              'probability_p10': float(np.quantile(probabilities, 0.1)),
              'probability_p90': float(np.quantile(probabilities, 0.9)),
              'near_threshold_040_060': int(np.sum((probabilities >= 0.4) & (probabilities <= 0.6))),
              'previous_saved_epoch': '', 'flips_vs_previous_saved': '', 'real_to_AI': '', 'AI_to_real': '',
              'logit_Spearman_vs_previous': '', 'mean_logit_change': ''}
    if previous:
        previous_epoch, previous_rows = previous
        before = np.asarray([row['logit'] for row in previous_rows])
        result.update({'previous_saved_epoch': previous_epoch,
                       'flips_vs_previous_saved': int(np.sum((before >= 0) != (logits >= 0))),
                       'real_to_AI': int(np.sum((before < 0) & (logits >= 0))),
                       'AI_to_real': int(np.sum((before >= 0) & (logits < 0))),
                       'logit_Spearman_vs_previous': float(spearmanr(before, logits).statistic),
                       'mean_logit_change': float(np.mean(logits - before))})
    return result


def plot(summaries):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    styles = {'R0': ('#0072B2', 'o'), 'J0': ('#D55E00', 's')}
    with plt.rc_context({'font.size': 10, 'pdf.fonttype': 42}):
        figure, axes = plt.subplots(2, 1, figsize=(10, 6), layout='constrained', sharex=True)
        for variant, (color, marker) in styles.items():
            selected = [row for row in summaries if row['variant'] == variant]
            epochs = [row['epoch'] for row in selected]
            axes[0].scatter(epochs, [row['predicted_AI'] for row in selected], color=color, marker=marker, label=variant)
            axes[1].scatter(epochs, [row['mean_AI_probability'] for row in selected], color=color, marker=marker, label=variant)
        axes[0].set(ylabel='Images predicted AI', ylim=(0, 1000))
        axes[1].set(ylabel='Mean predicted AI probability', xlabel='Epoch', ylim=(0, 1))
        for axis in axes:
            axis.grid(alpha=0.2)
            axis.legend()
        axes[1].set_xticks(sorted({row['epoch'] for row in summaries}))
        figure.suptitle('Test predictions at saved checkpoints only (1000 images)\n'
                        'R0: no extra history | J0: JPEG only; no test accuracy measured')
        figure.savefig(STATE / 'saved_epoch_distribution.pdf')
        figure.savefig(STATE / 'saved_epoch_distribution.png', dpi=140, facecolor='white')
        plt.close(figure)


def main():
    STATE.mkdir(parents=True, exist_ok=True)
    with run_lock(STATE):
        bridge.current.setup()
        template = read_csv(DATA / 'sample_submission.csv')
        tests = read_csv(bridge.current.STATE / 'test_manifest.csv')
        batches = bridge.loader(bridge.full.FullTest(tests))
        candidates = [candidate for variant in bridge.RUNS for candidate in inventory(variant)]
        contract = {'scope': 'Existing saved11epochs per variant only; user explicitly declined replay',
                    'new_training_updates': 0, 'models_frozen': True, 'test_threshold': 0.5,
                    'inference': 'One native512 view, strictFP32; same normalization and official ID order',
                    'candidates': [{key: value for key, value in candidate.items() if key != 'reuse_receipt'}
                                   for candidate in candidates], 'weights_not_selected_using_distribution': True}
        contract_path = STATE / 'contract.json'
        require(not contract_path.exists() or bridge.load_json(contract_path) == contract, 'Distribution contract changed')
        save_json(contract_path, contract)
        summaries, receipts, previous = [], [], {}
        wide = [{'image_id': row['image_id']} for row in template]
        for candidate in candidates:
            rows, receipt = evaluate(candidate, batches, template)
            variant, epoch = candidate['variant'], candidate['epoch']
            summaries.append(summarize(variant, epoch, rows, previous.get(variant)))
            receipts.append(receipt)
            previous[variant] = (epoch, rows)
            for combined, row in zip(wide, rows):
                prefix = f'{variant}_epoch{epoch:03d}'
                combined[prefix + '_prediction'] = row['prediction']
                combined[prefix + '_probability'] = row['probability']
                combined[prefix + '_logit'] = row['logit']
        write_csv(STATE / 'distribution_summary.csv', summaries)
        write_csv(STATE / 'per_image_comparison.csv', wide)
        for variant in bridge.RUNS:
            selected = [row for row in summaries if row['variant'] == variant]
            write_csv(STATE / f'distribution_{variant}.csv', selected)
        lines = ['# 已保存权重的测试预测分布', '',
                 '每项11个不同轮次，共22份权重；只做冻结权重推理，复用4份既有预测，无重放训练。未保存轮次未知。', '',
                 '| 轮次 | R0真实 | R0 AI | J0真实 | J0 AI |', '|---:|---:|---:|---:|---:|']
        lookup = {(row['variant'], row['epoch']): row for row in summaries}
        for epoch in sorted({row['epoch'] for row in summaries}):
            values = []
            for variant in bridge.RUNS:
                row = lookup.get((variant, epoch))
                values.extend([str(row['predicted_real']), str(row['predicted_AI'])] if row else ['未保存', '未保存'])
            lines.append('| ' + ' | '.join([str(epoch), *values]) + ' |')
        lines.extend(['', '## 概率与逐图变化', '',
                      '`distribution_summary.csv`包含平均/中位AI概率、10%/90%分位数、0.4—0.6区间数量，'
                      '以及相对前一个已保存轮次的改判和排序相关。跨度可能大于一轮，不能称逐轮波动。', '',
                      '`per_image_comparison.csv`按官方1000张顺序列出22份权重的逐图预测、概率与logit。', '',
                      '第36轮只属于J0原图BCE最佳，第38轮只属于R0原图BCE最佳。其余共有轮次为1/3/5/10/15/20/25/30/35/40。', '',
                      '测试标签不可用，数量和置信度不等于Accuracy、AUC或两类召回。原事前候选及阈值保持不变；'
                      '没有根据预测比例挑选、调整或重写提交，也没有自动上传。'])
        (STATE / '测试预测分布汇总.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
        plot(summaries)
        save_json(STATE / 'verification.json', {'passed': True, 'models': len(receipts), 'images_per_model': 1000,
                  'saved_epochs_per_variant': {variant: [row['epoch'] for row in summaries if row['variant'] == variant]
                                               for variant in bridge.RUNS},
                  'new_test_passes': sum(row['source'].startswith('New') for row in receipts),
                  'reused_verified_predictions': sum(row['source'].startswith('Reused') for row in receipts),
                  'receipts': receipts, 'summary_sha256': file_sha256(STATE / 'distribution_summary.csv'),
                  'per_image_sha256': file_sha256(STATE / 'per_image_comparison.csv'), 'new_training_updates': 0,
                  'competition_scores_available': False, 'candidate_selection_changed': False,
                  'plot': 'Saved observations only; no connecting/interpolating missing epochs; no smoothing'})
        save_json(STATE / 'status.json', {'phase': 'completed', 'models': len(receipts), 'new_training_updates': 0})
        print(json.dumps({'completed': True, 'saved_models': len(receipts)}), flush=True)


if __name__ == '__main__':
    main()

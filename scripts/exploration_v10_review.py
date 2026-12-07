import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

import exploration_v10 as experiment
import exploration_v10_common as common
from exploration_v10_models import model_for
from evidence_v9_existing import fuse


ROOT, STATE = common.ROOT, common.STATE
shared, bridge = experiment.shared, experiment.bridge


def initial_submissions():
    complete = STATE / 'initial_submissions/verification.json'
    if complete.exists():
        return
    template = common.read_rows(common.DATA / 'sample_submission.csv')
    rows = []
    for family in ('H1', 'H2', 'H3'):
        folder = ROOT / f'research/evidence_v9_20261129/delivery/{family}/raw_step400'
        receipt = common.load(folder / 'verification.json')
        entry = next(row for row in receipt['summaries'] if row['system'] == 'GJ34_FR18_source')
        path = ROOT / entry['submission']
        common.require(common.digest(path) == entry['submission_sha256'], 'Existing head submission changed')
        observed = common.read_rows(path)
        common.require(len(observed) == 1000 and [row['image_id'] for row in observed] == [row['image_id'] for row in template]
                       and all(row['label'] in ('0', '1') for row in observed), 'Initial submission format differs')
        destination = STATE / 'initial_submissions' / path.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        rows.append({'candidate': family, 'purpose': 'simple_calibration' if family == 'H1' else 'anchor_score_fusion' if family == 'H2' else 'controlled_response_fusion',
                     'dev_accuracy': entry['accuracy'], 'dev_bce': entry['bce'], 'predicted_AI': entry['predicted_AI'],
                     'submission': str(destination.relative_to(ROOT)), 'submission_sha256': common.digest(destination),
                     'source': str(path.relative_to(ROOT)), 'competition_accuracy': None, 'automatic_upload': False})
    common.table(STATE / 'initial_submissions/summary.csv', rows)
    common.save(complete, {'passed': True, 'candidates': rows, 'existing_weights_only': True,
                'new_training_updates': 0, 'feedback_known_before_this_batch': {'S784': .784}})


def baseline():
    complete = STATE / 'baseline/verification.json'
    if complete.exists():
        return
    mapping = experiment.group_data()[0]
    records = bridge.read_metrics(experiment.parent.RUNS['B0'] / 'metrics.jsonl')
    output = []
    for record in records:
        for kind in ('raw', 'ema'):
            native = shared.numeric(common.read_rows(experiment.parent.RUNS['B0'] / f'dev/{kind}/epoch{record["epoch"]:03d}.csv'))
            values = shared.independent_metrics(native)
            common.require(all(abs(value - record['weights'][kind]['dev'][key]) < 1e-10 for key, value in values.items()), 'Existing B0 metric recomputation differs')
            groups = experiment.grouped_metrics(native, mapping)
            common.save(STATE / f'baseline/groups/{kind}_block{record["epoch"]:03d}.json', groups)
            output.append({'variant': 'B0', 'kind': kind, 'block': record['epoch'], **values,
                           'worst_group_recall': groups['worst_group_recall'], 'macro_group_recall': groups['macro_group_recall']})
    common.table(STATE / 'baseline/recomputed_metrics.csv', output)
    common.save(complete, {'passed': True, 'existing_checkpoints_and_predictions_reused': True, 'new_training_updates': 0,
                'new_forward_passes': 0, 'records': len(output), 'main_competition_single_model': .766, 'main_system': .784})


def selection(variant):
    history = bridge.read_metrics(common.RUNS[variant] / 'metrics.jsonl')
    common.require(len(history) == 40 and history[-1]['global_step'] == 7000, 'V10 trajectory incomplete')
    roles = [
        ('raw_native_BCE_best', 'raw', min(history, key=lambda row: (row['weights']['raw']['dev']['bce'], row['epoch']))),
        ('EMA_native_BCE_best', 'ema', min(history[5:], key=lambda row: (row['weights']['ema']['dev']['bce'], row['epoch']))),
        ('early_raw_5_to20_BCE_best', 'raw', min(history[4:20], key=lambda row: (row['weights']['raw']['dev']['bce'], row['epoch']))),
    ]
    grouped_options = [(kind, row) for row in history for kind in ('raw', 'ema') if kind == 'raw' or row['epoch'] > 5]
    kind, record = min(grouped_options, key=lambda item: (-item[1]['weights'][item[0]]['groups']['worst_group_recall'],
                                                       item[1]['weights'][item[0]]['dev']['bce'], item[1]['epoch'], item[0]))
    roles.append(('worst_proxy_group_best', kind, record))
    result = {}
    for role, kind, record in roles:
        key = kind, record['epoch']
        entry = result.setdefault(key, {'variant': variant, 'kind': kind, 'block': record['epoch'], 'roles': [], 'development': record['weights'][kind]})
        entry['roles'].append(role)
    value = {'candidates': list(result.values()), 'threshold': .5, 'test_statistics_used_for_selection': False,
             'comparison_fixed_blocks': [20, 35, 40], 'competition_accuracy': None}
    common.freeze(STATE / f'delivery/{variant}/selection_freeze.json', value)
    return value['candidates']


def submission(path, rows, template):
    common.require(len(rows) == 1000 and len({row['image_id'] for row in rows}) == 1000, 'Submission count differs')
    common.require([row['image_id'] for row in rows] == [row['image_id'] for row in template], 'Submission template order differs')
    common.require(all(row['label'] == -1 and row['prediction'] == int(row['probability'] >= .5) for row in rows), 'Submission threshold/role differs')
    common.table(path, [{'image_id': row['image_id'], 'label': row['prediction']} for row in rows])
    observed = common.read_rows(path)
    common.require(len(observed) == 1000 and list(observed[0]) == ['image_id', 'label'], 'Written submission shape differs')
    return {'submission': str(path.relative_to(ROOT)), 'submission_sha256': common.digest(path),
            'predicted_AI': sum(row['prediction'] for row in rows), 'predicted_real': sum(row['prediction'] == 0 for row in rows)}


def profile(model, variant):
    path = STATE / f'cost/{variant}.json'
    if path.exists():
        return
    selected = common.roles()[1][:4]
    batches = shared.loader(experiment.EvaluationImages([(row, 'raw') for row in selected]), batch_size=4)
    batch = next(iter(batches))
    images = batch['images'].cuda()
    model.context(batch['image_ids'])
    operations = []
    handles = []

    def count(module, arguments, output):
        if isinstance(module, torch.nn.Conv2d):
            operations.append(2 * output.numel() * module.kernel_size[0] * module.kernel_size[1] * module.in_channels / module.groups)
        elif isinstance(module, torch.nn.Linear):
            operations.append(2 * output.numel() * module.in_features)

    for module in model.modules():
        if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
            handles.append(module.register_forward_hook(count))
    with bridge.inference_settings(), torch.inference_mode():
        experiment.forward(model, images)
    for handle in handles:
        handle.remove()
    with bridge.inference_settings(), torch.inference_mode():
        for iteration in range(2):
            experiment.forward(model, images)
        torch.cuda.synchronize()
        started = time.monotonic()
        for iteration in range(5):
            experiment.forward(model, images)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - started
    common.save(path, {'variant': variant, 'parameters': sum(value.numel() for value in model.parameters()),
                'conv_linear_FLOPs_per_image': sum(operations) / len(images),
                'FLOPs_exclude': ['normalization', 'activation', 'pooling', 'reference_indexing', 'feature_permutation', 'elementwise_relations'],
                'precision': 'FP32_no_TF32', 'batch_originals': 4, 'timed_batches': 5, 'timed_seconds': elapsed,
                'forward_images_per_second': 20 / elapsed, 'image_IDs': batch['image_ids'], 'training_updates': 0,
                'scope': 'Convolution/linear arithmetic estimate and model forward timing; not end-to-end deployment latency'})
    del batches, images


def replay(variant, kind, block, full=True):
    target = common.RUNS[variant]
    path = target / f'checkpoints/{kind}/epoch{block:03d}.pt'
    saved = torch.load(path, map_location='cpu', weights_only=False)
    model = model_for(variant).cuda().eval()
    model.load_state_dict(saved['model'], strict=True)
    development = common.roles()[1]
    tests = common.read_rows(bridge.current.STATE / 'test_manifest.csv')
    observed_rows, results = {}, {}
    for role, rows in (('dev', development if full else development[:8]), ('test', tests if full else tests[:8])):
        dataset = experiment.EvaluationImages([(row, 'raw') for row in rows]) if role == 'dev' else experiment.parent.experiment.TestImages(rows)
        batches = shared.loader(dataset, batch_size=16)
        common.status('independent_replay', variant=variant, kind=kind, evaluation_block=block, role=role, full=full)
        observed = experiment.predict(model, batches)
        expected = {row['image_id']: row for row in shared.numeric(common.read_rows(target / f'{role}/{kind}/epoch{block:03d}.csv'))}
        maximum = max(abs(row['logit'] - expected[row['image_id']]['logit']) for row in observed)
        common.require(maximum <= 1e-4 and all(row['prediction'] == expected[row['image_id']]['prediction'] for row in observed), 'Independent V10 FP32 replay differs')
        observed_rows[role] = observed
        results[role] = {'images': len(observed), 'maximum_logit_error': maximum}
        del batches
    return model, observed_rows, results


def verify_saved(variant):
    target = common.RUNS[variant]
    history = bridge.read_metrics(target / 'metrics.jsonl')
    development = common.roles()[1]
    template = common.read_rows(common.DATA / 'sample_submission.csv')
    manifest = {row['image_id']: row for row in common.roles()[0]}
    mapping = experiment.group_data()[0]
    counts, inspected = Counter(), []
    warmup_checks = []
    parent_history = bridge.read_metrics(experiment.parent.RUNS['B0'] / 'metrics.jsonl')
    for record in history:
        block = record['epoch']
        exposure = common.read_rows(target / f'exposure/epoch{block:03d}.csv')
        common.require(len(exposure) == 5600, 'Exposure count differs')
        for row in exposure:
            common.require(row['image_id'] in manifest and int(row['label']) == int(manifest[row['image_id']]['label']), 'Unexpected training identity or label')
            common.require(int(row['proxy_group']) == int(mapping[row['image_id']]['proxy_group']), 'Training proxy group differs')
            common.require(float(row['loss_coefficient']) > 0, 'An original has zero training coefficient')
            counts[row['image_id']] += 1
        expected_order = common.read_rows(experiment.parent.STATE / 'planned_sampling.csv')[block - 1]['sample_order_sha256']
        common.require(record['sample_order_sha256'] == expected_order, 'Original-image order changed')
        for kind in ('raw', 'ema'):
            path = target / f'checkpoints/{kind}/epoch{block:03d}.pt'
            receipt = common.load(target / f'verification/{kind}/epoch{block:03d}.json')
            common.require(common.digest(path) == receipt['checkpoint_sha256'], 'Checkpoint file changed')
            saved = torch.load(path, map_location='cpu', weights_only=False)
            common.require(saved['kind'] == kind and saved['epoch'] == block and bridge.digest(saved['model']) == receipt['model_state_sha256'], 'Checkpoint state identity differs')
            if variant.startswith('G') and block <= 5:
                matched = receipt['model_state_sha256'] == parent_history[block - 1]['weights'][kind]['model_state_sha256']
                common.require(matched, 'G warmup weights differ from frozen B0 before group intervention')
                warmup_checks.append({'block': block, 'kind': kind, 'exact_model_state_matches_B0': matched})
            common.require(all(bool(torch.isfinite(value).all()) for value in saved['model'].values()), 'Nonfinite state')
            native = shared.numeric(common.read_rows(target / f'dev/{kind}/epoch{block:03d}.csv'))
            tests = shared.numeric(common.read_rows(target / f'test/{kind}/epoch{block:03d}.csv'))
            common.require([row['image_id'] for row in native] == [row['image_id'] for row in development], 'Development order differs')
            shared.check_test(tests, template)
            common.require(common.digest(target / f'test/{kind}/epoch{block:03d}.csv') == receipt['test_predictions_sha256'], 'Prediction CSV changed')
            metrics = shared.independent_metrics(native)
            common.require(all(abs(value - record['weights'][kind]['dev'][name]) < 1e-10 for name, value in metrics.items()), 'Independent development metrics differ')
            groups = experiment.grouped_metrics(native, mapping)
            common.require(groups == record['weights'][kind]['groups'], 'Independent proxy-group metrics differ')
            inspected.append({'variant': variant, 'kind': kind, 'block': block, **metrics,
                              'worst_group_recall': groups['worst_group_recall'], 'macro_group_recall': groups['macro_group_recall'],
                              'predicted_AI': sum(row['prediction'] for row in tests), 'checkpoint_sha256': receipt['checkpoint_sha256']})
            del saved
    common.require(len(counts) == 6800 and sum(counts.values()) == 224000, 'Not all6800 originals contributed')
    common.table(STATE / f'independent/{variant}/recomputed_metrics.csv', inspected)
    common.save(STATE / f'independent/{variant}/coverage.json', {'passed': True, 'unique_originals': len(counts),
                'total_original_exposures': sum(counts.values()), 'minimum_exposures': min(counts.values()), 'maximum_exposures': max(counts.values()),
                'dev_test_trained': 0, 'checkpoints_verified': len(inspected), 'all_image_loss_coefficients_positive': True})
    if warmup_checks:
        common.save(STATE / f'independent/{variant}/pre_intervention_B0_identity.json', {'passed': True, 'checks': warmup_checks,
                    'inference_and_optimization_match_before_group_weighting': True})


def variant_review(variant):
    complete = STATE / f'delivery/{variant}/verification.json'
    if complete.exists():
        return
    initial_submissions()
    baseline()
    common.require(common.load(common.RUNS[variant] / 'result.json')['updates'] == 7000, 'Training incomplete')
    selected = selection(variant)
    bridge.current.setup()
    template = common.read_rows(common.DATA / 'sample_submission.csv')
    from mechanism_v8 import subset
    panel = subset(common.roles()[1], 128)
    boundaries = shared.loader(experiment.EvaluationImages([(row, condition) for condition in common.BOUNDARIES for row in panel]))
    fr_test_path = ROOT / 'research/architecture_methods_v1_20261126/test_distribution_all_epochs/FR/epoch018/test_predictions.csv'
    fr_test = {row['image_id']: row for row in shared.numeric(common.read_rows(fr_test_path))}
    fr_dev_path = ROOT / 'runs/AM1R1_FR_ferretnet_S_median3_native512_J0_s17/dev/epoch018.csv'
    fr_dev = {row['image_id']: row for row in shared.numeric(common.read_rows(fr_dev_path))}
    receipts = []
    for candidate in selected:
        kind, block = candidate['kind'], candidate['block']
        folder = STATE / f'delivery/{variant}/{kind}_block{block:03d}'
        if (folder / 'verification.json').exists():
            receipts.append(common.load(folder / 'verification.json'))
            continue
        model, native, replayed = replay(variant, kind, block)
        profile(model, variant)
        diagnostics = experiment.predict(model, boundaries)
        common.table(folder / 'frozen_boundary_predictions.csv', diagnostics)
        for role, rows in native.items():
            common.table(folder / f'{role}_independent_replay.csv', rows)
        path = common.RUNS[variant] / f'checkpoints/{kind}/epoch{block:03d}.pt'
        result = {'passed': True, **candidate, 'checkpoint': str(path.relative_to(ROOT)), 'checkpoint_sha256': common.digest(path),
                  'replayed': replayed, 'development_recomputed': shared.independent_metrics(native['dev']),
                  'boundary': {condition: shared.independent_metrics([row for row in diagnostics if row['condition'] == condition]) for condition in common.BOUNDARIES},
                  'single_model': submission(folder / f'submission_V10_{variant}_{kind}_block{block:03d}_single_s17.csv', native['test'], template),
                  'competition_accuracy': None, 'FR18_checkpoint_sha256': common.digest(ROOT / 'runs/AM1R1_FR_ferretnet_S_median3_native512_J0_s17/checkpoints/epoch018.pt'),
                  'review_source_sha256': common.digest(Path(__file__))}
        for role, companion in (('test', fr_test), ('dev', fr_dev)):
            fused = fuse({row['image_id']: row for row in native[role]}, companion)
            common.table(folder / f'FR18_fusion_{role}.csv', fused)
            if role == 'test':
                result['FR18_system'] = submission(folder / f'submission_V10_{variant}_{kind}_block{block:03d}_FR18_equal_s17.csv', fused, template)
            else:
                result['FR18_system_development'] = shared.independent_metrics(fused)
        common.save(folder / 'verification.json', result)
        receipts.append(result)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    for kind in ('raw', 'ema'):
        model, _, _ = replay(variant, kind, 40, full=False)
        del model
    verify_saved(variant)
    common.save(complete, {'passed': True, 'candidates': receipts, 'final_raw_EMA_replayed': True,
                'all80_saved_states_verified': True, 'threshold': .5, 'automatic_upload': False})
    primary = [row for row in receipts if any(role in row['roles'] for role in ('raw_native_BCE_best', 'EMA_native_BCE_best'))]
    common.save(STATE / f'primary_pairs/{variant}/selection_freeze.json', {'candidates': primary, 'feedback_used': False,
                'test_statistics_used': False, 'threshold': .5})
    curves(variant)
    common.event('variant_review_completed', variant=variant, saved_states=80, candidate_states=len(receipts))
    del boundaries
    torch.cuda.empty_cache()


def curves(variant):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot
    rows = common.read_rows(common.RUNS[variant] / 'test_epoch_distribution.csv')
    records = bridge.read_metrics(common.RUNS[variant] / 'metrics.jsonl')
    folder = STATE / 'figures'
    folder.mkdir(parents=True, exist_ok=True)
    with pyplot.rc_context({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42}):
        figure, axes = pyplot.subplots(2, 3, figsize=(13, 7), layout='constrained')
        updates = [row['global_step'] / 1000 for row in records]
        axes[0, 0].plot(updates, [row['train_bce'] for row in records], color='#888888', linestyle=':', label='Train, changing raw weights')
        for kind, color, style in (('raw', '#0072B2', '-'), ('ema', '#D55E00', '--')):
            selected = [row for row in rows if row['kind'] == kind]
            for axis, field in zip(axes.flatten(), ('dev_bce', 'dev_accuracy', 'worst_group_recall', 'predicted_AI', 'adjacent_flips', 'adjacent_mean_logit_change')):
                axis.plot(updates, [float(row[field]) if row.get(field) not in ('', None) else np.nan for row in selected],
                          color=color, linestyle=style, label=kind)
        for axis, title in zip(axes.flatten(), ('Training and raw dev BCE', 'Raw dev accuracy', 'Worst proxy-group class recall',
                                               'Test predicted AI /1000', 'Test adjacent-block decision changes', 'Test mean logit drift')):
            axis.set(title=title, xlabel='Optimizer updates (thousands)')
            axis.grid(axis='y', alpha=.15)
            axis.legend(fontsize=7)
        axes[1, 0].set_ylim(0, 1000)
        figure.suptitle(f'V10 {variant}: seed17; raw values; test labels unavailable')
        figure.savefig(folder / f'{variant}.png', dpi=120, facecolor='white')
        figure.savefig(folder / f'{variant}.pdf', facecolor='white')
        pyplot.close(figure)
    common.save(folder / f'{variant}_provenance.json', {'source': str((common.RUNS[variant] / 'test_epoch_distribution.csv').relative_to(ROOT)),
                'source_sha256': common.digest(common.RUNS[variant] / 'test_epoch_distribution.csv'), 'smoothing': None,
                'train_and_development_inputs_differ': True, 'replication': 'single seed17', 'test_counts_not_accuracy': True})


def finish():
    variants = common.load(STATE / 'contract.json')['core_variants']
    initial_submissions()
    baseline()
    tables = common.read_rows(STATE / 'baseline/recomputed_metrics.csv')
    for variant in variants:
        common.require(common.load(STATE / f'delivery/{variant}/verification.json')['passed'], 'Variant delivery missing')
        tables.extend(common.read_rows(STATE / f'independent/{variant}/recomputed_metrics.csv'))
    for row in tables:
        for key in ('accuracy', 'bce', 'auc', 'real_recall', 'fake_recall', 'worst_group_recall', 'macro_group_recall'):
            row[key] = float(row[key])
        row['block'] = int(row['block'])
    common.table(STATE / 'all_development_metrics.csv', tables)
    matched = [row for row in tables if row['block'] in (20, 35, 40)]
    common.table(STATE / 'matched_blocks_20_35_40.csv', matched)
    comparisons = []
    for candidate, reference in [('G0', 'B0'), ('G1', 'B0'), ('G1', 'G0'), ('G1', 'G2'), ('X0', 'B0'),
                                 ('X1', 'X0'), ('X1', 'X2'), ('X3', 'X2'), ('X1', 'X3')]:
        if candidate not in variants or (reference not in variants and reference != 'B0'):
            continue
        for kind in ('raw', 'ema'):
            for block in (20, 35, 40):
                first = next(row for row in matched if row['variant'] == candidate and row['kind'] == kind and row['block'] == block)
                second = next(row for row in matched if row['variant'] == reference and row['kind'] == kind and row['block'] == block)
                comparisons.append({'candidate': candidate, 'parent': reference, 'kind': kind, 'block': block,
                                    **{name + '_change': first[name] - second[name] for name in ('accuracy', 'bce', 'auc', 'worst_group_recall')},
                                    'competition_comparison': 'unknown'})
    common.table(STATE / 'mechanism_comparisons.csv', comparisons)
    paired_rows = []
    for candidate, reference in [('G0', 'B0'), ('G1', 'G0'), ('G1', 'G2'), ('X0', 'B0'), ('X1', 'X0'), ('X1', 'X2'), ('X3', 'X2'), ('X1', 'X3')]:
        if candidate not in variants or (reference not in variants and reference != 'B0'):
            continue
        for kind in ('raw', 'ema'):
            for block in (20, 35, 40):
                paths = [common.RUNS[candidate], experiment.parent.RUNS['B0'] if reference == 'B0' else common.RUNS[reference]]
                for role in ('dev', 'test'):
                    first, second = [shared.numeric(common.read_rows(path / f'{role}/{kind}/epoch{block:03d}.csv')) for path in paths]
                    common.require([row['image_id'] for row in first] == [row['image_id'] for row in second], 'Paired comparison IDs differ')
                    row = {'candidate': candidate, 'parent': reference, 'kind': kind, 'block': block, 'role': role,
                           **shared.delta(second, first)}
                    if role == 'dev':
                        row.update(corrected_parent_errors=sum(old['prediction'] != old['label'] and new['prediction'] == new['label'] for new, old in zip(first, second)),
                                   introduced_errors=sum(old['prediction'] == old['label'] and new['prediction'] != new['label'] for new, old in zip(first, second)))
                    paired_rows.append(row)
    common.table(STATE / 'paired_prediction_changes.csv', paired_rows)
    primary = []
    submissions = []
    template = common.read_rows(common.DATA / 'sample_submission.csv')
    seen = {}
    for variant in variants:
        for item in common.load(STATE / f'primary_pairs/{variant}/selection_freeze.json')['candidates']:
            primary.append({'variant': variant, 'kind': item['kind'], 'block': item['block'],
                            **item['development_recomputed'], 'worst_group_recall': item['development']['groups']['worst_group_recall'],
                            'single_model': item['single_model']['submission'], 'predicted_AI': item['single_model']['predicted_AI'],
                            'fixed_FR18_system': item['FR18_system']['submission'], 'system_predicted_AI': item['FR18_system']['predicted_AI'],
                            'competition_accuracy': None})
    for path in sorted((STATE / 'delivery').rglob('submission_*.csv')):
        rows = common.read_rows(path)
        common.require([row['image_id'] for row in rows] == [row['image_id'] for row in template] and all(row['label'] in ('0', '1') for row in rows), 'Final submission differs')
        fingerprint = hashlib.sha256(bytes(int(row['label']) for row in rows)).hexdigest()
        submissions.append({'submission': str(path.relative_to(ROOT)), 'sha256': common.digest(path), 'decision_sha256': fingerprint,
                            'same_decisions_as': seen.get(fingerprint), 'competition_accuracy': None})
        seen.setdefault(fingerprint, str(path.relative_to(ROOT)))
    common.table(STATE / 'primary_submission_summary.csv', primary)
    common.table(STATE / 'all_submission_files.csv', submissions)
    lines = ['# V10核心实验完成', '', '已报最好完整系统仍为0.784；本轮没有自动上传，新候选比赛成绩未知。', '',
             '|方案|权重/块|原图开发Acc|BCE|最差代理组召回|测试预测真实/AI|', '|---|---|---:|---:|---:|---:|']
    for row in primary:
        lines.append(f"|{row['variant']}|{row['kind']}/{row['block']}|{row['accuracy']:.2%}|{row['bce']:.5f}|{row['worst_group_recall']:.2%}|{1000-row['predicted_AI']}/{row['predicted_AI']}|")
    lines.extend(['', '组可行性与低频探针在groups/；该探针AUC及预览不构成捷径的因果证明。',
                  'G线是类内外观代理组，不是真实生成器域；X线仍使用NPR前端。旧开发集已反复使用。',
                  '同块机制比较见mechanism_comparisons.csv；各方案选点后的完整系统比较另列，不相互替代。',
                  '普通/EMA逐块曲线与测试改判见figures/及runs/V10_*/test_epoch_distribution.csv。',
                  'primary_submission_summary.csv为普通/EMA主候选；all_submission_files.csv标记重复判断，避免浪费提交。',
                  '没有本地涨分才导出CSV的门槛；全部有效候选已通过独立回放和格式检查。',
                  '条件组合和代理域留出尚需根据必要控制结果判定；核心完成不等于自动开启追加。'])
    (STATE / 'core_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    common.save(STATE / 'core_completion.json', {'completed': True, 'variants': variants, 'formal_core_updates': len(variants) * 7000,
                'all_saved_states_verified': len(variants) * 80, 'submit_files': len(submissions), 'unique_decisions': len(seen),
                'competition_accuracy': None, 'known_best_competition_accuracy': .784, 'automatic_upload': False,
                'conditional_stage': 'awaiting_evidence_review', 'at': common.timestamp(), 'analysis_source_sha256': common.digest(Path(__file__))})
    common.status('core_completed', variants=variants, conditional_stage='awaiting_evidence_review')
    common.event('core_completed', variants=variants, saved_states=len(variants) * 80)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('initial', 'baseline', 'variant', 'finish'))
    parser.add_argument('--variant', choices=common.VARIANTS)
    args = parser.parse_args()
    bridge.current.setup()
    if args.command == 'initial':
        initial_submissions()
    elif args.command == 'baseline':
        baseline()
    elif args.command == 'variant':
        common.require(args.variant, 'Missing variant')
        variant_review(args.variant)
    else:
        finish()


if __name__ == '__main__':
    main()

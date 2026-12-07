import argparse
from collections import Counter
import copy
import gc
import math
from pathlib import Path
import shutil

import numpy as np
import torch

import evidence_v9_common as common
import evidence_v9_heads as heads
import mechanism_v8 as base
from evidence_v9_cache import BOUNDARIES, Views, operations
from evidence_v9_diagnostics import model_for
from evidence_v9_existing import fuse
from torch.utils.data import DataLoader


ROOT, STATE = common.ROOT, common.STATE
RUN = ROOT / 'runs/R9_LMR68_s17'


def independent(rows):
    return base.shared.independent_metrics(rows)


def submission(folder, name, rows):
    rows = [row for row in rows if row['condition'] == 'raw']
    template = [row['image_id'] for row in common.read_rows(common.DATA / 'sample_submission.csv')]
    lookup = {row['image_id']: row for row in rows}
    common.require(len(rows) == len(lookup) == 1000 and set(lookup) == set(template), 'Submission IDs differ')
    common.require(all(row['label'] == -1 and np.isfinite(row['probability']) and row['prediction'] == int(row['probability'] >= .5) for row in rows), 'Submission labels or threshold differ')
    path = folder / f'submission_{name}_s17.csv'
    common.table(path, [{'image_id': identity, 'label': lookup[identity]['prediction']} for identity in template])
    observed = common.read_rows(path)
    common.require([row['image_id'] for row in observed] == template and list(observed[0]) == ['image_id', 'label'], 'Written submission format differs')
    return {'submission': str(path.relative_to(ROOT)), 'submission_sha256': common.digest(path),
            'predicted_AI': sum(row['prediction'] for row in rows), 'predicted_real': 1000 - sum(row['prediction'] for row in rows)}


def verify_expert_training_roles():
    original = common.digest(common.OLD_MANIFEST)
    results = []
    specifications = [('NX3R1_GJ_nprGN32_native512_J0_micro8_s17', 'scripts/next_round_v3.py'),
                      ('AM1R1_FR_ferretnet_S_median3_native512_J0_s17', 'scripts/architecture_methods_v1.py')]
    for run, source in specifications:
        config = common.load(ROOT / f'runs/{run}/config.json')
        hashes = config.get('source_and_dataset_hashes', config.get('source_hashes', {}))
        common.require(any(Path(name).name == 'manifest.csv' and value == original for name, value in hashes.items()), 'Expert manifest hash differs')
        expected = next(value for name, value in hashes.items() if Path(name).as_posix() == source)
        common.require(common.digest(ROOT / source) == expected, 'Expert frozen training source differs')
        text = (ROOT / source).read_text(encoding='utf-8')
        filtered = [line.strip() for line in text.splitlines() if 'read_split(' in line and "'train'" in line]
        common.require(filtered, 'Could not verify expert training-role filter')
        results.append({'expert': run, 'manifest_sha256': original, 'frozen_training_source': source,
                        'source_sha256': expected, 'train_filter_lines': filtered,
                        'actual_per_image_exposure_not_archived_in_old_run': True})
    common.save(STATE / 'expert_training_role_source_audit.json', {'passed': True, 'checks': results,
                'evidence_scope': 'frozen configuration and frozen training source; old trajectories lack per-image exposure logs'})


def operator_selection():
    history = base.bridge.read_metrics(RUN / 'metrics.jsonl')
    common.require(len(history) == 40 and history[-1]['global_step'] == 7000, 'Operator trajectory incomplete')
    entries = []
    for kind in ('raw', 'ema'):
        records = history if kind == 'raw' else history[5:]
        roles = [('raw_BCE_best', min(records, key=lambda row: (row['weights'][kind]['dev']['bce'], row['epoch']))),
                 ('early_5_to_20_BCE', min([row for row in records if 5 <= row['epoch'] <= 20], key=lambda row: (row['weights'][kind]['dev']['bce'], row['epoch']))),
                 ('processing_BCE_best', min([row for row in records if row['weights'][kind]['boundary_bce'] is not None], key=lambda row: (row['weights'][kind]['boundary_bce'], row['weights'][kind]['dev']['bce'], row['epoch']))),
                 ('matched34', history[33]), ('matched40', history[39])]
        grouped = {}
        for role, row in roles:
            entry = grouped.setdefault(row['epoch'], {'kind': kind, 'block': row['epoch'], 'roles': [], 'development': row['weights'][kind]})
            entry['roles'].append(role)
        entries.extend(grouped.values())
    value = {'candidates': entries, 'test_statistics_used_for_selection': False, 'threshold': .5, 'incumbent_competition_accuracy': .784}
    common.freeze(STATE / 'operator/selection_freeze.json', value)
    return entries


def predict_operator(model, rows, conditions=('raw',)):
    batches = DataLoader(Views(rows, conditions, probes=False), batch_size=8, num_workers=1, persistent_workers=True)
    result = []
    with base.bridge.inference_settings(), torch.inference_mode():
        for indices, pixels in batches:
            images = pixels[:, 0].float().div_(255).cuda(non_blocking=True)
            logits = model(base.normalized(images)).flatten().cpu().tolist()
            for index, logit in zip(indices.tolist(), logits):
                image_index, condition = divmod(index, len(conditions))
                result.append({'image_id': rows[image_index]['image_id'], 'label': int(rows[image_index]['label']),
                               'condition': conditions[condition], 'logit': logit,
                               'probability': float(torch.tensor(logit, dtype=torch.float64).sigmoid()), 'prediction': int(logit >= 0)})
    del batches
    return result


def operator_delivery():
    complete = STATE / 'operator/delivery_verification.json'
    if complete.exists():
        return
    selected = operator_selection()
    manifest = {row['image_id']: row for row in common.read_rows(common.MANIFEST)}
    exposures = Counter()
    for block in range(1, 41):
        for row in common.read_rows(RUN / f'exposure/epoch{block:03d}.csv'):
            metadata = manifest[row['image_id']]
            common.require(metadata['split'] == 'train' and metadata['label'] == row['label'], 'Operator training includes wrong role/label')
            exposures[row['image_id']] += 1
    common.require(len(exposures) == 6800 and sum(exposures.values()) == 224000, 'Operator coverage differs')
    common.save(STATE / 'operator/coverage.json', {'passed': True, 'unique_originals': len(exposures), 'total_exposures': sum(exposures.values()),
                'minimum_exposures': min(exposures.values()), 'maximum_exposures': max(exposures.values()), 'dev_or_test_trained': False})
    common.table(STATE / 'operator/image_exposure.csv', [{'image_id': key, 'exposures': value} for key, value in exposures.items()])
    receipts = []
    dev = common.role_rows('dev')
    panel = base.subset(dev, 128)
    tests = [{**row, 'label': '-1'} for row in common.read_rows(base.bridge.current.STATE / 'test_manifest.csv')]
    for candidate in selected:
        kind, block = candidate['kind'], candidate['block']
        folder = STATE / f'operator/delivery/{kind}_block{block:03d}'
        if (folder / 'verification.json').exists():
            receipts.append(common.load(folder / 'verification.json'))
            continue
        model, path = model_for('LMR', kind, block)
        recomputed = {}
        for role, rows in (('dev', dev), ('test', tests)):
            common.status('operator_independent_replay', kind=kind, evaluation_block=block, role=role, global_step=7000)
            observed = predict_operator(model, rows)
            expected = base.shared.numeric(common.read_rows(RUN / f'{role}/{kind}/epoch{block:03d}.csv'))
            common.require([row['image_id'] for row in observed] == [row['image_id'] for row in expected], 'Operator replay order differs')
            maximum = max(abs(first['logit'] - second['logit']) for first, second in zip(observed, expected))
            common.require(maximum <= 1e-4 and all(first['prediction'] == second['prediction'] for first, second in zip(observed, expected)), 'Operator independent FP32 replay differs')
            common.table(folder / f'{role}_predictions.csv', observed)
            recomputed[role] = observed
        boundary = predict_operator(model, panel, BOUNDARIES)
        common.table(folder / 'boundary_predictions.csv', boundary)
        receipt = {'passed': True, **candidate, 'checkpoint': str(path.relative_to(ROOT)), 'checkpoint_sha256': common.digest(path),
                   'independent_development': independent(recomputed['dev']),
                   'boundary': {condition: independent([row for row in boundary if row['condition'] == condition]) for condition in BOUNDARIES},
                   'single_model': submission(folder, f'V9_LMR68_{kind}_block{block:03d}', recomputed['test']), 'competition_accuracy': None}
        for role in ('dev', 'test'):
            baseline = {row['image_id']: row for row in base.shared.numeric(common.read_rows(ROOT / f'runs/P68_B0_s17/{role}/raw/epoch040.csv'))}
            fused = fuse(baseline, {row['image_id']: row for row in recomputed[role]})
            common.table(folder / f'B0_fusion_{role}.csv', fused)
            if role == 'test':
                receipt['B0_system'] = submission(folder, f'V9_B0_LMR68_{kind}_block{block:03d}', fused)
        common.save(folder / 'verification.json', receipt)
        receipts.append(receipt)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    for kind in ('raw', 'ema'):
        model, _ = model_for('LMR', kind, 40)
        for role, rows in (('dev', dev[:8]), ('test', tests[:8])):
            observed = predict_operator(model, rows)
            expected = {row['image_id']: row for row in base.shared.numeric(common.read_rows(RUN / f'{role}/{kind}/epoch040.csv'))}
            common.require(max(abs(row['logit'] - expected[row['image_id']]['logit']) for row in observed) <= 1e-4, 'Final operator replay failed')
        del model
    all_states = []
    for block in range(1, 41):
        for kind in ('raw', 'ema'):
            path = RUN / f'checkpoints/{kind}/epoch{block:03d}.pt'
            receipt = common.load(RUN / f'verification/{kind}/epoch{block:03d}.json')
            common.require(common.digest(path) == receipt['checkpoint_sha256'], 'Saved operator state changed')
            saved = torch.load(path, map_location='cpu', weights_only=False)
            common.require(base.bridge.digest(saved['model']) == receipt['model_state_sha256'], 'Operator model state changed')
            native = base.shared.numeric(common.read_rows(RUN / f'dev/{kind}/epoch{block:03d}.csv'))
            measured = independent(native)
            expected = base.bridge.read_metrics(RUN / 'metrics.jsonl')[block - 1]['weights'][kind]['dev']
            common.require(all(abs(value - expected[key]) < 1e-10 for key, value in measured.items()), 'Operator CSV metrics differ')
            common.require(common.digest(RUN / f'test/{kind}/epoch{block:03d}.csv') == receipt['test_predictions_sha256'], 'Operator test predictions changed')
            all_states.append({'block': block, 'kind': kind, 'checkpoint_sha256': receipt['checkpoint_sha256'], **measured})
    common.table(STATE / 'operator/independently_recomputed_metrics.csv', all_states)
    common.save(complete, {'passed': True, 'candidates': receipts, 'all_80_states_verified': True, 'final_raw_and_EMA_replayed': True})
    common.event('operator_delivery_completed', selected_states=len(receipts))


def head_delivery():
    gate, dev, test, boundary = (heads.read_cache(role) for role in ('gate_fit', 'dev', 'test', 'boundary'))
    reference_saved = torch.load(STATE / 'conditional_reference/reference_step2000.pt', weights_only=False)
    reference = heads.Reference()
    reference.load_state_dict(reference_saved['model'])
    reference.eval().requires_grad_(False)
    families = ['H0', 'H1', 'H2', 'H3', 'H4', 'H5', 'H6', 'K0', 'K1', 'K2', 'K3']
    possible = []
    for family in ('H1', 'H2', 'H3', 'H4', 'H6'):
        for candidate in common.load(STATE / f'heads/{family}/selection_freeze.json')['candidates']:
            if candidate['role'] == 'raw_BCE_best':
                possible.append(candidate)
    transfer = min(possible, key=lambda row: (row['dev_raw_bce'], -row['worst_condition_BA'], row['step'], row['family'], row['kind']))
    common.freeze(STATE / 'delivery/gate_transfer_freeze.json', {'candidate': transfer,
                  'selection': 'source development raw BCE, worst condition BA, earlier step; no target fitting or test-statistic selection',
                  'maximum_transferred_gate_heads': 1})
    summaries = []
    for family in families:
        freeze = common.load(STATE / f'heads/{family}/selection_freeze.json')
        unique = {(row['kind'], row['step']): row for row in freeze['candidates']}
        for (kind, step), candidate in unique.items():
            folder = STATE / f'delivery/{family}/{kind}_step{step:03d}'
            complete = folder / 'verification.json'
            if complete.exists():
                summaries.extend(common.load(complete)['summaries'])
                continue
            checkpoint_file = STATE / f'heads/{family}/checkpoints/{kind}_step{step:03d}.pt'
            saved = torch.load(checkpoint_file, weights_only=False)
            model = heads.Gate(family) if family.startswith('H') else heads.Correction()
            model.load_state_dict(saved['model'], strict=True)
            model.eval().requires_grad_(False)
            records = []
            modes = [False]
            if (family.startswith('K') and family != 'K2') or (family, kind, step) == (transfer['family'], transfer['kind'], transfer['step']):
                modes.append(True)
            for target in modes:
                system = 'B0_FR18_frozen_transfer' if target else 'GJ34_FR18_source'
                local = {'family': family, 'kind': kind, 'step': step, 'system': system,
                         'role': candidate['role'], 'checkpoint': str(checkpoint_file.relative_to(ROOT)),
                         'checkpoint_sha256': common.digest(checkpoint_file), 'competition_accuracy': None}
                for role, data in (('dev', dev), ('test', test), ('boundary', boundary)):
                    if family in ('H5', 'K2') and role == 'test':
                        continue
                    logits, features = heads.prepare_features(data, family, saved['normalization'], reference, target=target)
                    with torch.no_grad():
                        probability = model(logits, features)[0]
                        prediction_logits = model.logit(logits, features)
                    rows = heads.predictions(data, probability, prediction_logits)
                    if not target and role in ('dev', 'test'):
                        expected = common.read_rows(STATE / f'heads/{family}/predictions/{role}/{kind}_step{step:03d}.csv')
                        common.require(len(expected) == len(rows) and all(first['image_id'] == second['image_id'] and first['condition'] == second['condition'] for first, second in zip(rows, expected)), 'Head replay IDs differ')
                        common.require(max(abs(first['probability'] - float(second['probability'])) for first, second in zip(rows, expected)) < 1e-12, 'Independent head replay failed')
                    common.table(folder / f'{system}_{role}.csv', rows)
                    if role == 'dev':
                        native = [row for row in rows if row['condition'] == 'raw']
                        local.update(independent(native))
                        local['processing'] = {condition: independent([row for row in rows if row['condition'] == condition]) for condition in data['anchors']}
                        common.save(folder / f'{system}_groups.json', base.bridge.history.grouped_metrics(native, common.role_rows('dev')))
                        texture = gate['features'][:, 0, 4]
                        thresholds = torch.quantile(texture, torch.tensor([1 / 3, 2 / 3], dtype=heads.DTYPE))
                        groups = torch.bucketize(data['features'][:, 0, 4].contiguous(), thresholds)
                        common.save(folder / f'{system}_texture_groups.json', {
                            str(group): {'images': int((groups == group).sum()), **heads.evaluate_metrics(probability[groups == group, 0], data['labels'][groups == group])}
                            for group in range(3) if len(set(data['labels'][groups == group].tolist())) == 2})
                    elif role == 'boundary':
                        local['boundary'] = {condition: independent([row for row in rows if row['condition'] == condition]) for condition in data['anchors']}
                    else:
                        local.update(submission(folder, f'V9_{family}_{kind}_step{step:03d}_{system}', rows))
                records.append(local)
            common.save(complete, {'passed': True, 'summaries': records, 'independent_cache_replay': True, 'target_fitting': False,
                        'boundary_used_to_reselect': False, 'threshold': .5})
            summaries.extend(records)
    common.save(STATE / 'delivery/head_summary.json', summaries)
    common.table(STATE / 'delivery/head_summary.csv', [{key: value for key, value in row.items() if key not in ('processing', 'boundary')} for row in summaries])
    common.event('head_delivery_completed', source_and_transfer_candidates=len(summaries), gate_transfer=transfer['family'])


def figures():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot
    folder = STATE / 'figures'
    folder.mkdir(parents=True, exist_ok=True)
    for family in ('H1', 'H2', 'H3', 'H4', 'H5', 'H6', 'K0', 'K1', 'K2', 'K3', 'LMR68'):
        path = RUN / 'test_epoch_distribution.csv' if family == 'LMR68' else STATE / f'heads/{family}/curves.csv'
        rows = common.read_rows(path)
        with pyplot.rc_context({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42}):
            figure, axes = pyplot.subplots(2, 2, figsize=(10, 6), layout='constrained')
            for kind, color, style in (('raw', '#0072B2', '-'), ('ema', '#D55E00', '--')):
                values = [row for row in rows if row['kind'] == kind]
                horizontal = [int(row['epoch'] if family == 'LMR68' else row['step']) for row in values]
                fields = ('dev_bce', 'dev_accuracy', 'predicted_AI', 'adjacent_flips') if family == 'LMR68' else ('dev_raw_bce', 'dev_raw_accuracy', 'predicted_AI', 'adjacent_changes')
                if family != 'LMR68' or kind == 'raw':
                    axes[0, 0].plot(horizontal, [float(row['train_bce']) for row in values], color=color, linestyle=':', alpha=.65,
                                    label='train, changing raw weights' if family == 'LMR68' else kind + ' train, four anchors')
                for axis, field in zip(axes.flatten(), fields):
                    axis.plot(horizontal, [float(row[field]) if row.get(field) not in (None, '') else np.nan for row in values],
                              color=color, linestyle=style, label=kind)
            for axis, title in zip(axes.flatten(), ('Training and raw development BCE', 'Raw development accuracy', 'Test predicted AI / 1000', 'Test changes since previous saved state')):
                axis.set(title=title, xlabel='175-update block' if family == 'LMR68' else 'Small-head optimizer updates')
                axis.grid(axis='y', alpha=.15)
                axis.legend(fontsize=7)
            axes[1, 0].set_ylim(0, 1000)
            if family in ('H5', 'K2'):
                for axis in axes[1]:
                    axis.text(.5, .5, 'Development-only control\nNo test predictions', ha='center', va='center', transform=axis.transAxes)
                    axis.set_axis_off()
            figure.suptitle(f'V9 {family}: raw values, no smoothing; test labels unavailable')
            figure.savefig(folder / f'{family}.png', dpi=120, facecolor='white')
            figure.savefig(folder / f'{family}.pdf', facecolor='white')
            pyplot.close(figure)
    common.save(folder / 'provenance.json', {'smoothing': None, 'x_unit': 'optimizer updates, or175-update block forLMR68',
                'test_counts_not_accuracy': True, 'training_and_dev_inputs_differ': True, 'figure_replicates': 'single seed17',
                'source': ['runs/R9_LMR68_s17/test_epoch_distribution.csv', 'research/evidence_v9_20261129/heads/*/curves.csv']})


def report():
    existing = common.read_rows(STATE / 'existing/summary.csv')
    heads_summary = common.load(STATE / 'delivery/head_summary.json')
    reference_saved = torch.load(STATE / 'conditional_reference/reference_step2000.pt', weights_only=False)
    reference = heads.Reference().eval().requires_grad_(False)
    reference.load_state_dict(reference_saved['model'])
    reference_rows = []
    for role in ('fit_real', 'gate_fit', 'dev', 'test', 'boundary'):
        data = heads.read_cache(role)
        normalization = reference_saved['normalization']
        content = heads.standardize(data['features'][:, :, :8], normalization['content'])
        detail = heads.standardize(data['features'][:, :, 8:], normalization['details'])
        with torch.no_grad():
            mean, variance = reference(content)
            sigma = (.5 * variance).exp()
            residual = (detail - mean) / sigma
            nll = .5 * (variance + residual.square()).mean(-1)
        for index, condition in enumerate(data['anchors']):
            for label in sorted(set(data['labels'].tolist())):
                selected_rows = data['labels'] == label
                selected_sigma = sigma[selected_rows, index]
                reference_rows.append({'role': role, 'condition': condition, 'label': int(label), 'images': int(selected_rows.sum()),
                                       'reference_NLL_not_AI_probability': float(nll[selected_rows, index].mean()),
                                       'conditional_sigma_mean': float(selected_sigma.mean()),
                                       'conditional_sigma_q05': float(torch.quantile(selected_sigma.flatten(), .05)),
                                       'conditional_sigma_q95': float(torch.quantile(selected_sigma.flatten(), .95)),
                                       'conditional_residual_RMS': float(residual[selected_rows, index].square().mean().sqrt())})
    common.table(STATE / 'conditional_reference/coverage_and_processing_diagnostics.csv', reference_rows)
    selected = {}
    for family in ('H0', 'H1', 'H2', 'H3', 'H4', 'H5', 'H6', 'K0', 'K1', 'K2', 'K3'):
        records = [row for row in heads_summary if row['family'] == family and row['system'] == 'GJ34_FR18_source']
        selected[family] = min(records, key=lambda row: (row['bce'], row['step']))
    comparisons, fixed = [], {}
    for family in selected:
        history = common.load(STATE / f'heads/{family}/history.json')
        record = next(item for item in history if item['step'] == (0 if family == 'H0' else 400) and item['kind'] == 'raw')
        fixed[family] = {'accuracy': record['dev_raw_accuracy'], 'bce': record['dev_raw_bce'],
                         'worst_BA': record['worst_condition_BA'], 'step': record['step'], 'kind': 'raw'}
    common.table(STATE / 'matched_step400.csv', [{'family': family, **value} for family, value in fixed.items()])
    for rule, cohort in (('source_BCE_selected', selected), ('fixed400_raw_H0_step0', fixed)):
        for candidate, parent in (('H1', 'H0'), ('H2', 'H1'), ('H3', 'H2'), ('H4', 'H3'), ('H4', 'H5'), ('H6', 'H4'), ('K1', 'K0'), ('K1', 'K2'), ('K1', 'K3')):
            first, second = cohort[candidate], cohort[parent]
            accuracy = first['accuracy'] - second['accuracy']
            loss = first['bce'] - second['bce']
            worst = (first['worst_BA'] - second['worst_BA']) if rule.startswith('fixed') else (
                min((value['real_recall'] + value['fake_recall']) / 2 for value in first['processing'].values())
                - min((value['real_recall'] + value['fake_recall']) / 2 for value in second['processing'].values()))
            verdict = 'development_tradeoff_or_insufficient_evidence'
            if accuracy > 0 and loss < 0 and worst >= 0:
                verdict = 'development_support_only'
            elif accuracy <= 0 and loss >= 0 and worst <= 0:
                verdict = 'no_development_support_at_compared_points'
            comparisons.append({'candidate': candidate, 'parent': parent, 'comparison_rule': rule,
                                'candidate_kind': first['kind'], 'candidate_step': first['step'], 'parent_kind': second['kind'], 'parent_step': second['step'],
                                'accuracy_change': accuracy, 'BCE_change': loss, 'worst_condition_BA_change': worst, 'verdict': verdict,
                                'matched_source_experts': True, 'competition_comparison': 'unknown'})
    common.table(STATE / 'mechanism_effects.csv', comparisons)
    lines = ['# V9实验交付与证据边界', '', '当前已报最好完整系统仍为B0普通40＋原FR18：0.784。本轮没有自动上传，所有新候选的比赛分数未知。', '',
             '完成：五份已有候选、一个LMR68完整检测器（6800图/7000更新）、H0固定参照与六个可训练可靠性头、一个真实参考网络及四个条件细节头。普通/EMA来自同一训练轨迹。', '',
             '## 原开发集诊断', '', '|方案|种类/步数|原图准确率|原图BCE|预测真实/AI|', '|---|---|---:|---:|---:|']
    for family, row in selected.items():
        count = f"{row['predicted_real']}/{row['predicted_AI']}" if 'predicted_AI' in row else '仅开发机制控制'
        lines.append(f"|{family}|{row['kind']}/{row['step']}|{row['accuracy']:.4%}|{row['bce']:.6f}|{count}|")
    lines.extend(['', '开发集与gate_fit均已反复接触，不是独立外部验证；四anchor按原图计权。预测分布没有用于训练、阈值或本轮选点，不保证分布更均衡的模型更好。',
                  '表内按同一规则选取完整方案。mechanism_effects.csv另列固定400更新普通权重对照，避免把选点差异全部解释为结构作用。', '',
                  'H3与H4均需六次专家前向，H0/H1/H2只需原图两次；报告额外计算。H5/K2不生成测试提交。冻结迁移不使用B0在gate_fit上的错误，不重新拟合统计。', '',
                  '## 文件索引', '', '- existing/：P1—P5与0.784/0.776系统复算。', '- operator/：完整检测器覆盖、独立回放、单模型及固定B0系统提交。',
                  '- heads/：每20更新普通/EMA权重、恢复点、原始开发曲线和测试分布。', '- conditional_reference/：只用原train2800张真实图拟合的固定2000步参考。',
                  '- delivery/：选点冻结、源系统与原样迁移系统的CSV、哈希和边界诊断。', '- diagnostics/：同图光度补偿、参考与相位诊断，不作官方推理变更。',
                  '- figures/：原始曲线PDF/PNG及数据来源。', '- mechanism_effects.csv：配对开发变化与证据判读。', '',
                  '下一步比赛比较应先覆盖简单校准/多视图参照与有必要对照支持的条件头，不进行相邻权重、融合系数或阈值扫描。只有真实比赛超过0.784才更新历史最好系统。'])
    (STATE / 'final_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    operator_contract = common.load(STATE / 'operator/contract.json')
    common.require(all(common.digest(ROOT / name) == expected for name, expected in operator_contract['sources'].items()), 'Frozen detector or parent sources changed')
    for role in ('gate_fit', 'dev', 'test', 'fit_real', 'boundary'):
        identity = common.load(STATE / f'cache/{role}/identity.json')
        common.require(identity['source_sha256'] == common.digest(ROOT / 'scripts/evidence_v9_cache.py'), 'Cache implementation changed after freezing')
    for family in selected:
        contract = common.load(STATE / f'heads/{family}/contract.json')
        common.require(contract['source_sha256'] == common.digest(ROOT / 'scripts/evidence_v9_heads.py'), 'Head implementation changed after freezing')
    sources = [*sorted((ROOT / 'scripts').glob('evidence_v9*.py')), common.PLAN]
    processing_rows = []
    for role in ('gate_fit', 'dev', 'test', 'fit_real', 'boundary'):
        identity = common.load(STATE / f'cache/{role}/identity.json')
        for anchor in identity['anchors']:
            for probe in (('raw',) if role == 'fit_real' else identity['probes']):
                processing_rows.append({'role': role, 'anchor': anchor, 'probe': probe, 'original_images': len(identity['rows']), **operations(anchor, probe)})
    common.table(STATE / 'processing_operation_counts.csv', processing_rows)
    common.save(STATE / 'group_coverage_limitations.json', {
        'available': ['historical_export_geometry_proxy', 'coarse_texture_energy_groups_with_gate_fit_boundaries'],
        'reliable_theme_or_true_generator_labels_available': False,
        'unknown_generator_generalization_verified': False,
        'fit_real_cache_has_anchor_descriptors_only': True,
        'fit_real_identity_probe_registry_not_executed': True})
    for source in sources:
        destination = STATE / 'source' / source.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            common.require(common.digest(destination) == common.digest(source), 'Source archive changed')
        else:
            shutil.copyfile(source, destination)
    common.save(STATE / 'source/source_manifest.json', common.source_hashes(sources))
    common.table(STATE / 'attempt_ledger.csv', [
        {'component': 'LMR68', 'formal_updates': 7000, 'training_originals': 6800, 'trained_models': 1, 'preflight_updates_discarded': 3},
        {'component': 'H1_to_H6', 'formal_updates': 2400, 'training_originals': 1200, 'trained_models': 6, 'preflight_updates_discarded': 'CPU preflights recorded separately'},
        {'component': 'real_reference', 'formal_updates': 2000, 'training_originals': 2800, 'trained_models': 1, 'preflight_updates_discarded': 0},
        {'component': 'K0_to_K3', 'formal_updates': 1600, 'training_originals': 1200, 'trained_models': 4, 'preflight_updates_discarded': 'CPU preflights recorded separately'}])
    (STATE / 'HANDOFF.md').write_text('\n'.join([
        '# V9完成交接', '',
        '全部训练/缓存/诊断/回放/交付已完成；当前没有待续训练。以completion.json和queue_status.json核实，不根据旧启动消息重新开跑。',
        '完整方案：实验规划/PJ3_v9_固定系统参照与证据可靠性实验方案_20261129.md。',
        '完整报告final_report.md；已有P1—P5在existing/；小头源/迁移系统在delivery/；LMR单模型及固定B0系统在operator/delivery/；所有曲线figures/。',
        '已报最好仍S784=0.784，无新自动比赛提交。新候选的成绩未知。阈值0.5，不按测试比例拟合。',
        '数据：LMR6800/1200；专家GJ34/FR18训练5600，原audit1200训练小头，原dev1200开发；条件参考原train2800真实图。无测试训练。',
        'LMR完成7000更新/224000曝光/6800唯一样本，每图32—36次；80份普通/EMA状态核验，9个候选及末步独立回放。',
        'H0固定参照+H1—H6六头；参考8→32→32固定2000步；K0—K3四头400步，全部seed17。普通EMA来自同一轨迹。H5/K2不导出测试提交。',
        '修复1：独立回放GPU像素除法相对原CPU除法产生最大logit1.10e-4、无改判；恢复原CPU路径后全开发logit逐项一致。',
        '修复2：最终方案审查发现真实参考多一层；归档旧小头/参考/交付为implementation_repairs/attempt2_reference_depth，按8→32→32重新执行小头（完整检测器未重训）。额外CPU训练开销见该目录receipt.json。',
        '后续只能根据冻结候选作有限比赛比较，不能宣称新本地指标已证明超过0.784。无多种子、全8000或自动上传。', '']) , encoding='utf-8')
    common.save(STATE / 'completion.json', {'completed': True, 'new_full_detector_trainings': 1, 'gate_heads': 7,
                'conditional_heads': 4, 'real_reference_networks': 1, 'competition_accuracy': None,
                'known_best_competition_accuracy': .784, 'automatic_upload': False, 'threshold': .5,
                'report': str((STATE / 'final_report.md').relative_to(ROOT)), 'finished_at': common.timestamp()})
    common.status('completed', report='research/evidence_v9_20261129/final_report.md', competition_accuracy=None)
    common.event('v9_completed', complete_detector_trainings=1, trained_small_heads=10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stages', nargs='+', default=['role_audit', 'operator', 'heads', 'figures', 'report'])
    args = parser.parse_args()
    base.bridge.current.setup()
    torch.set_num_threads(2)
    for stage in args.stages:
        stop, worker = common.start_monitor()
        try:
            if stage == 'role_audit':
                verify_expert_training_roles()
            elif stage == 'operator':
                operator_delivery()
            elif stage == 'heads':
                head_delivery()
            elif stage == 'figures':
                figures()
            else:
                report()
        finally:
            stop.set()
            worker.join(timeout=2)


if __name__ == '__main__':
    main()

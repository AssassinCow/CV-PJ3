from collections import Counter
import gc
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

import exploration_v10_review as retained
import exploration_v11 as active
import exploration_v11_common as common
import exploration_v11_diagnosis as diagnosis
from exploration_v11_models import model_for


ROOT, STATE = common.ROOT, common.STATE
engine, shared, bridge = active.engine, active.shared, active.bridge
BASE_SUBMISSION = retained.submission


def initial_submissions():
    common.save(STATE / 'initial_submissions/verification.json', {'passed': True, 'existing_best': .784,
                'new_calibrated_test_submissions': 0, 'automatic_upload': False})


def submission(path, rows, template):
    path = path.with_name(path.name.replace('submission_V10_', 'submission_V11_'))
    result = BASE_SUBMISSION(path, rows, template)
    count = result['predicted_AI']
    result.update(conditional_accuracy_ceiling_balanced1000=1 - abs(count - 500) / 1000,
                  ceiling_requires_same_scoring_domain=True,
                  conditional_can_exceed_0784=285 <= count <= 715)
    return result


def selection(variant):
    history = bridge.read_metrics(common.RUNS[variant] / 'metrics.jsonl')
    common.require(len(history) == 40 and history[-1]['global_step'] == 7000, 'Incomplete candidate trajectory')
    roles = [('raw_native_BCE_best', 'raw', min(history, key=lambda row: (row['weights']['raw']['dev']['bce'], -row['weights']['raw']['dev']['accuracy'], row['epoch']))),
             ('EMA_native_BCE_best', 'ema', min(history[5:], key=lambda row: (row['weights']['ema']['dev']['bce'], -row['weights']['ema']['dev']['accuracy'], row['epoch']))),
             ('fixed35_raw_mechanism', 'raw', history[34])]
    selected = {}
    for role, kind, record in roles:
        key = kind, record['epoch']
        item = selected.setdefault(key, {'variant': variant, 'kind': kind, 'block': record['epoch'],
                                         'roles': [], 'development': record['weights'][kind]})
        item['roles'].append(role)
    result = {'candidates': list(selected.values()), 'threshold': .5, 'test_statistics_used_for_selection': False,
              'comparison_fixed_blocks': [20, 35, 40], 'competition_accuracy': None,
              'later_submission_priority_can_use_conditional_count_bounds': True}
    common.freeze(STATE / f'delivery/{variant}/selection_freeze.json', result)
    return result['candidates']


def curves(variant):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot
    records = bridge.read_metrics(common.RUNS[variant] / 'metrics.jsonl')
    rows = common.read_rows(common.RUNS[variant] / 'test_epoch_distribution.csv')
    folder = STATE / 'figures'
    folder.mkdir(parents=True, exist_ok=True)
    with pyplot.rc_context({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42}):
        figure, axes = pyplot.subplots(2, 3, figsize=(13, 7), layout='constrained')
        updates = [row['global_step'] / 1000 for row in records]
        axes[0, 0].plot(updates, [row['train_bce'] for row in records], ':', color='gray', label='Train augmented')
        axes[0, 1].plot(updates, [row['train_accuracy'] for row in records], ':', color='gray', label='Train augmented')
        for kind, color, style in [('raw', '#0072B2', '-'), ('ema', '#D55E00', '--')]:
            selected = [row for row in rows if row['kind'] == kind]
            for axis, field in zip(axes.flat, ('dev_bce', 'dev_accuracy', 'dev_auc', 'predicted_AI', 'adjacent_flips', 'adjacent_mean_logit_change')):
                values = [float(row[field]) if row.get(field) not in ('', None) else np.nan for row in selected]
                axis.plot(updates, values, color=color, linestyle=style, label=kind)
        for axis, title in zip(axes.flat, ('Train / dev BCE', 'Train / dev accuracy', 'Dev AUC', 'Test predicted AI /1000', 'Test adjacent decision changes', 'Test mean logit drift')):
            axis.set(title=title, xlabel='Optimizer updates (thousands)')
            axis.grid(axis='y', alpha=.15)
            axis.legend(fontsize=7)
        axes[1, 0].set_ylim(0, 1000)
        figure.suptitle(f'V11 {variant}: seed17; unsmoothed; test counts are not accuracy')
        figure.savefig(folder / f'{variant}.png', dpi=125, facecolor='white')
        figure.savefig(folder / f'{variant}.pdf', facecolor='white')
        pyplot.close(figure)
    common.save(folder / f'{variant}_provenance.json', {'smoothing': None,
                'source_sha256': common.digest(common.RUNS[variant] / 'test_epoch_distribution.csv'),
                'train_dev_inputs_differ': True, 'single_seed': 17})


retained.common, retained.STATE, retained.experiment = common, STATE, engine
retained.model_for, retained.selection = model_for, selection
retained.initial_submissions, retained.submission, retained.curves = initial_submissions, submission, curves


def component_diagnosis(variant):
    complete = STATE / f'delivery/{variant}/component_verification.json'
    if complete.exists():
        return
    candidates = common.load(STATE / f'primary_pairs/{variant}/selection_freeze.json')['candidates']
    selected = next(row for row in candidates if row['kind'] == 'raw')
    model, _, _ = retained.replay(variant, selected['kind'], selected['block'], full=False)
    from mechanism_v8 import subset
    panel = subset(common.roles()[1], 128)
    dataset = engine.EvaluationImages([(row, 'raw') for row in panel])
    batches = shared.loader(dataset, batch_size=8)
    interventions = [None]
    if variant in ('P1', 'P3'):
        interventions.extend(['drop_top', 'drop_random'])
    if variant == 'P3':
        interventions.extend(f'drop_query_{index}' for index in range(4))
    if variant == 'P2':
        interventions.append('interaction_off')
    output, attention_rows = [], []
    model.capture = True
    with bridge.inference_settings(), torch.inference_mode():
        for batch in batches:
            images = batch['images'].cuda(non_blocking=True)
            for intervention in interventions:
                model.evidence.intervention = intervention
                model.context(batch['image_ids'])
                logits = active.forward(model, images).float().cpu()
                components = model.last_components
                for index, identity in enumerate(batch['image_ids']):
                    output.append({'image_id': identity, 'label': int(batch['labels'][index]),
                                   'condition': intervention or 'native', 'logit': float(logits[index]),
                                   'probability': float(torch.sigmoid(logits[index].double())), 'prediction': int(logits[index] >= 0),
                                   'base_logit': float(components['base'][index, 0]),
                                   'correction_logit': float(components['correction'][index, 0])})
                attention = model.evidence.last_attention
                if intervention is None and attention is not None:
                    for index, identity in enumerate(batch['image_ids']):
                        weights = attention[index]
                        entropy = -(weights * weights.clamp_min(1e-12).log()).sum(-1)
                        top_mass = weights.topk(26, -1).values.sum(-1)
                        normalized = torch.nn.functional.normalize(weights, dim=-1)
                        similarities = normalized @ normalized.T
                        mask = ~torch.eye(len(weights), dtype=torch.bool)
                        attention_rows.append({'image_id': identity, 'label': int(batch['labels'][index]),
                                               'mean_attention_entropy': float(entropy.mean()),
                                               'mean_top26_weight_mass': float(top_mass.mean()),
                                               'query_attention_cosine': float(similarities[mask].mean()) if len(weights) > 1 else None})
    folder = STATE / f'delivery/{variant}/components'
    common.table(folder / 'per_image.csv', output)
    common.table(folder / 'attention.csv', attention_rows)
    summary = []
    for intervention in dict.fromkeys(row['condition'] for row in output):
        chosen = [row for row in output if row['condition'] == intervention]
        means = [float(np.mean([row['correction_logit'] for row in chosen if row['label'] == label])) for label in (0, 1)]
        summary.append({'variant': variant, 'intervention': intervention, **shared.independent_metrics(chosen),
                        'mean_real_correction': means[0], 'mean_AI_correction': means[1],
                        'common_correction_shift': sum(means) / 2, 'class_separation_correction': means[1] - means[0]})
    common.table(folder / 'summary.csv', summary)
    common.save(complete, {'passed': True, 'variant': variant, 'kind': selected['kind'], 'block': selected['block'],
                'images': len(panel), 'base_path_unchanged_by_intervention': True,
                'interpretation': 'Fixed-weight new-branch intervention; not independent retraining or causal localization'})
    del model, batches
    gc.collect()
    torch.cuda.empty_cache()


def variant_review(variant):
    retained.variant_review(variant)
    membership = diagnosis.partition()
    candidates = common.load(STATE / f'primary_pairs/{variant}/selection_freeze.json')['candidates']
    for item in candidates:
        folder = STATE / f'delivery/{variant}/{item["kind"]}_block{item["block"]:03d}'
        rows = common.read_rows(folder / 'dev_independent_replay.csv')
        rows.extend(common.read_rows(folder / 'frozen_boundary_predictions.csv'))
        daily = common.read_rows(common.RUNS[variant] / f'diagnostics/{item["kind"]}/epoch{item["block"]:03d}.csv')
        rows.extend(row for row in daily if row['condition'] != 'raw')
        unique = {(row['image_id'], row['condition']): row for row in rows}
        diagnosis.analyze(f'{variant}_{item["kind"]}_{item["block"]}', list(unique.values()), membership,
                         folder / 'ranking_calibration_diagnosis.csv')
    component_diagnosis(variant)
    common.event('V11_variant_independently_reviewed', variant=variant)


def finish(pending):
    completed = [variant for variant in common.VARIANTS if (STATE / f'delivery/{variant}/verification.json').exists()]
    primary, catalog, development, distribution, accounting = [], [], [], [], []
    baseline = common.read_rows(ROOT / 'research/exploration_v10_20261129/baseline/recomputed_metrics.csv')
    development.extend(baseline)
    for variant in completed:
        verification = common.load(STATE / f'delivery/{variant}/verification.json')
        result = common.load(common.RUNS[variant] / 'result.json')
        accounting.append({'variant': variant, **result, 'verified_states': 80})
        development.extend(common.read_rows(STATE / f'independent/{variant}/recomputed_metrics.csv'))
        distribution.extend(common.read_rows(common.RUNS[variant] / 'test_epoch_distribution.csv'))
        for item in verification['candidates']:
            for system, key in [('single', 'single_model'), ('FR18_equal', 'FR18_system')]:
                entry = item[key]
                if any(role in item['roles'] for role in ('raw_native_BCE_best', 'EMA_native_BCE_best')):
                    primary.append({'variant': variant, 'kind': item['kind'], 'block': item['block'], 'system': system,
                                    **item['development_recomputed'], **entry, 'competition_accuracy': None})
    template = common.read_rows(common.DATA / 'sample_submission.csv')
    seen = {}
    for path in sorted((STATE / 'delivery').rglob('submission_*.csv')):
        rows = common.read_rows(path)
        common.require([row['image_id'] for row in rows] == [row['image_id'] for row in template], 'Final official order differs')
        common.require(len(rows) == 1000 and list(rows[0]) == ['image_id', 'label'] and all(row['label'] in ('0', '1') for row in rows), 'Final submission format differs')
        decisions = bytes(int(row['label']) for row in rows)
        fingerprint = hashlib.sha256(decisions).hexdigest()
        catalog.append({'submission': str(path.relative_to(ROOT)), 'sha256': common.digest(path),
                        'decision_sha256': fingerprint, 'same_decisions_as': seen.get(fingerprint), 'competition_accuracy': None})
        seen.setdefault(fingerprint, str(path.relative_to(ROOT)))
    common.table(STATE / 'primary_submission_summary.csv', primary)
    common.table(STATE / 'verified_submission_catalog.csv', catalog)
    common.table(STATE / 'all_development_metrics.csv', development)
    common.table(STATE / 'matched_blocks_20_35_40.csv', [row for row in development if int(row['block']) in (20, 35, 40)])
    common.table(STATE / 'test_distribution_all_models.csv', distribution)
    common.table(STATE / 'attempt_ledger.csv', accounting)
    effects = []
    for candidate, reference in [('P0', 'B0'), ('P1', 'P0'), ('P2', 'P0'), ('P2', 'P1'), ('P3', 'P1')]:
        for kind in ('raw', 'ema'):
            for block in (20, 35, 40):
                first = next((row for row in development if row['variant'] == candidate and row['kind'] == kind and int(row['block']) == block), None)
                second = next((row for row in development if row['variant'] == reference and row['kind'] == kind and int(row['block']) == block), None)
                if first and second:
                    effects.append({'candidate': candidate, 'parent': reference, 'kind': kind, 'block': block,
                                    **{name + '_change': float(first[name]) - float(second[name]) for name in ('accuracy', 'bce', 'auc', 'real_recall', 'fake_recall')},
                                    'competition_difference': None})
    common.table(STATE / 'mechanism_effect_map.csv', effects)
    lines = ['# V11结果与交付', '', '已报最好完整系统仍为0.784；新比赛成绩未知，没有自动提交。', '',
             '排序／校准诊断已在正式训练前完成，校准只拟合开发内部600的一侧，从未用于测试或CSV。',
             '实际处理子集为256张，按ID固定划分后校准132、诊断124；不是新的独立来源验证。', '',
             '|模型|权重／块|开发Acc|BCE|系统|测试真实／AI|条件准确率上限|', '|---|---|---:|---:|---|---:|---:|']
    for row in primary:
        count = row['predicted_AI']
        lines.append(f'|{row["variant"]}|{row["kind"]}/{row["block"]}|{row["accuracy"]:.2%}|{row["bce"]:.5f}|{row["system"]}|{1000-count}/{count}|{row["conditional_accuracy_ceiling_balanced1000"]:.1%}|')
    lines.extend(['', '上限要求实际计分集合为1000张且真假各半，不能当成成绩。固定块比较见mechanism_effect_map.csv。',
                  'P4取消以优先保证漏检诊断；未进行来源未知条件下的伪来源训练。无多种子、全8000重训、阈值或融合权重搜索。',
                  '曲线与分布在figures/和test_distribution_all_models.csv，逐模型行为在delivery/*/components/。',
                  '主候选在primary_submission_summary.csv，文件与哈希在verified_submission_catalog.csv。',
                  '待完成项：' + (', '.join(pending) if pending else '无核心训练待完成项。')])
    report = STATE / '结果分析与提交.md'
    report.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    budget = common.load(STATE / 'budget.json')
    common.save(STATE / 'completion.json', {'completed': not pending, 'core_variants_completed': completed, 'pending': pending,
                'formal_updates': len(completed) * 7000, 'verified_states': len(completed) * 80,
                'discarded_preflight_updates': common.load(STATE / 'preflight/verification.json')['discarded_optimizer_updates'],
                'elapsed_total_seconds': time.time() - budget['started_unix'], 'submission_files': len(catalog),
                'competition_accuracy': None, 'known_best_competition_accuracy': .784, 'automatic_upload': False,
                'P4_started': False, 'calibration_used_for_test': False, 'strict_source_holdout_claimed': False,
                'finished_at': common.timestamp(), 'report_sha256': common.digest(report)})
    common.status('completed' if not pending else 'budget_stopped', completed=completed, pending=pending)
    common.event('V11_completed', completed=completed, pending=pending, submission_files=len(catalog))

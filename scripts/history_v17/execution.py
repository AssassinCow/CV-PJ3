from pathlib import Path

import numpy as np

from history_v17 import common as shared
from history_v17.runner import train
from history_v17.review import (calibrate, candidates, deliver, paired_summary, predictions,
                                review, test_distributions, transfer)


def remaining_slots():
    attempts = shared.load(shared.STATE / 'budget.json')['attempts']
    return 9 - sum(not row['tail'] for row in attempts)


def choose(findings, pool):
    available = [row for row in findings if row['candidate'] in pool and not row['group_severe_flags'] and row['has_signal']]
    preferred = [row for row in available if row['strong']] or available
    if not preferred:
        return None
    order = ['S0_s17', 'C0_s17', 'R0_s17', 'RS0_s17', 'L0_s17', 'N0_s17', 'N1_s17']
    nondominated = []
    for row in preferred:
        vector = [row['native_BA']] + [row['families'][family]['auc'] for family in ('pressure', 'wide', 'geometry')]
        dominated = False
        for other in preferred:
            if other is row:
                continue
            compared = [other['native_BA']] + [other['families'][family]['auc'] for family in ('pressure', 'wide', 'geometry')]
            if all(left >= right for left, right in zip(compared, vector)) and any(left > right for left, right in zip(compared, vector)):
                dominated = True
        if not dominated:
            nondominated.append(row)
    return min(nondominated, key=lambda row: order.index(row['candidate']))['candidate']


def stage(name, **values):
    shared.save(shared.STATE / 'stages' / (name + '.json'), {'completed': True, 'at': shared.timestamp(), **values})
    shared.event('stage_complete', stage=name, **values)


def tail_evidence():
    histories = {name: shared.load(shared.run_path(name) / 'history.json') for name in ('END_OLD_s17', 'END_LOW_s17')}
    values = {}
    for name in histories:
        counts, shifts, aucs, bas = [], [], [], []
        previous = None
        for record in histories[name]:
            block = record['block']
            rows = shared.numeric(shared.read_rows(shared.run_path(name) / f'select/raw/block{block:03d}.csv'))
            scores = np.array([row['logit'] for row in rows])
            if previous is not None:
                counts.append(int(((scores >= 0) != (previous >= 0)).sum()))
                shifts.append(float((scores - previous).mean()))
            previous = scores
            if block >= 46:
                aucs.append(record['selection']['auc'])
                bas.append(record['selection']['balanced_accuracy'])
        values[name] = {'mean_adjacent_flips': float(np.mean(counts)), 'common_shift_std': float(np.std(shifts)),
                       'last5_AUC': float(np.mean(aucs)), 'last5_BA': float(np.mean(bas))}
    first, second = values['END_LOW_s17'], values['END_OLD_s17']
    supported = first['mean_adjacent_flips'] < second['mean_adjacent_flips'] and first['last5_AUC'] >= second['last5_AUC'] - .005 and first['last5_BA'] >= second['last5_BA'] - .01
    result = {'supported': bool(supported), 'native_only_preliminary': True, 'states': values,
              'test_distribution_not_used': True, 'correlated_blocks_not_repeats': True}
    shared.freeze(shared.STATE / 'decisions/tail_choice.json', result)
    conditions = {}
    for condition in shared.TAIL_PANEL:
        condition_results = {}
        for name, rows in histories.items():
            condition_results[name] = {metric: float(np.mean([row['processing'][condition][metric] for row in rows if row['block'] >= 46]))
                                       for metric in ('auc', 'balanced_accuracy', 'real_recall', 'AI_recall')}
        old, low = condition_results['END_OLD_s17'], condition_results['END_LOW_s17']
        changes = {metric: low[metric] - old[metric] for metric in old}
        conditions[condition] = {'states': condition_results, 'change': changes,
                                'regression_warning': changes['auc'] < 0 and changes['balanced_accuracy'] < -.01 and changes['AI_recall'] < -.05}
    warnings = [condition for condition, values in conditions.items() if values['regression_warning']]
    updated = {**result, 'native_preliminary_supported': result['supported'], 'conditions': conditions,
               'processing_regression_warnings': warnings, 'supported': result['supported'] and not warnings,
               'engineering_supplement_before_new_test': True}
    shared.freeze(shared.STATE / 'decisions/tail_processing_review.json', updated)
    return updated


def paired_seed(parent_recipe):
    candidate_name = parent_recipe + '_s29'
    parent_name = 'M_s29'
    for name in (parent_name, candidate_name):
        train(name)
        review(name)
    result = paired_summary(candidate_name, parent_name)
    shared.save(shared.STATE / 'replication/paired_seed29.json', result)
    return result


def finish(primary, alternate, findings, transfer_result, tail_result):
    mains = [path.parent.name.removeprefix('V17_') for path in (shared.ROOT / 'runs').glob('V17_*/result.json')]
    shared.freeze(shared.STATE / 'decisions/final_before_test.json', {
        'primary': primary, 'alternate': alternate, 'trajectories': mains, 'training_choices_complete': True,
        'ordinary_only': True, 'test_predictions_used_for_choice': False, 'at': shared.timestamp()})
    summaries = []
    for name in mains:
        if not shared.specification(name)['transfer']:
            summaries.extend(test_distributions(name))
    shared.table(shared.STATE / 'synthesis/test_distribution_all.csv', summaries)
    submissions = deliver(primary, alternate)
    costs = []
    for name in mains:
        rows = shared.load(shared.run_path(name) / 'history.json')
        config = shared.configuration(name)
        costs.append({'name': name, 'updates': config['updates'], 'exposures': config['updates'] * 32,
                      'training_and_inblock_eval_seconds': sum(row['seconds'] for row in rows),
                      'peak_cuda_bytes': max(row['peak_cuda_bytes'] for row in rows), 'EMA': False})
    shared.table(shared.STATE / 'synthesis/resource_costs.csv', costs)
    effect_rows = []
    for result in findings:
        effect_rows.append({'candidate': result['candidate'], 'parent': result['parent'], 'native_BA_change': result['native_BA'],
                            'pressure_AUC_change': result['families']['pressure']['auc'], 'wide_AUC_change': result['families']['wide']['auc'],
                            'geometry_AUC_change': result['families']['geometry']['auc'], 'group_severe_flags': len(result['group_severe_flags']),
                            'verdict': 'keep' if result['strong'] else 'inconclusive' if result['has_signal'] else 'discard',
                            'competition_accuracy': None})
    shared.table(shared.STATE / 'synthesis/parameter_effect_map.csv', effect_rows)
    lines = ['# V17完成报告', '', '当前已测最好仍为0.791；本轮新候选比赛分数未知。', '',
             f'主交付：{primary}；附加机制候选：{alternate or "无"}。主训练/代理留出均属开发诊断。', '',
             '|候选|原图BA变化|压力AUC变化|宽尺度AUC变化|几何AUC变化|严重组回退项|判断|',
             '|---|---:|---:|---:|---:|---:|---|']
    for row in effect_rows:
        lines.append(f"|{row['candidate']}|{row['native_BA_change']:+.4f}|{row['pressure_AUC_change']:+.4f}|{row['wide_AUC_change']:+.4f}|{row['geometry_AUC_change']:+.4f}|{row['group_severe_flags']}|{row['verdict']}|")
    lines.extend(['', '逐项理由、固定35/40、分组和条件原始数据见decisions；未运行的分支保留未知，不视为失败。',
                  '', f'代理迁移结果：{transfer_result}。', '', f'收尾比较：{tail_result}。', '',
                  '全部测试分布：synthesis/test_distribution_all.csv；提交文件：submission_catalog.csv。',
                  '曲线：figures/；训练成本不包含全部后置推理与开发时间，详见resource_costs.csv。',
                  '正式无效/失败记录与预检丢弃更新在repairs、failure_latest和checks中保留。'])
    shared.old.write_text(shared.STATE / '完成报告.md', '\n'.join(lines) + '\n')
    shared.save(shared.STATE / 'completion.json', {'completed': True, 'at': shared.timestamp(), 'primary': primary,
                'ordinary_only': True, 'runs': mains, 'updates': sum(row['updates'] for row in costs), 'submissions': submissions})
    shared.status('completed', primary=primary, submissions=len(submissions))
    shared.event('queue_complete', primary=primary)


def queue():
    from history_v17.prepare import prepare
    prepare()
    paths = sorted((shared.ROOT / 'scripts/history_v17').glob('*.py'))
    shared.freeze(shared.STATE / 'analysis_contract.json', {'source_hashes': {str(path.relative_to(shared.ROOT)): shared.digest(path) for path in paths},
                  'at': 'before_first_v17_comparison', 'no_test_selection': True})
    findings = []
    for name in ('L0_s17', 'S0_s17', 'R0_s17', 'RS0_s17'):
        train(name)
        review(name)
        findings.append(paired_summary(name, 'REF_F_S'))
        stage(name, matched_parent='REF_F_S')
    geometry = next(row for row in findings if row['candidate'] == 'R0_s17')
    if geometry['has_signal']:
        train('C0_s17')
        review('C0_s17')
        findings.append(paired_summary('C0_s17', 'REF_F_S'))
        paired_summary('R0_s17', 'C0_s17')
    shared.freeze(shared.STATE / 'decisions/C0_start.json', {'start': geometry['has_signal'], 'test_used': False})
    for name in ('END_OLD_s17', 'END_LOW_s17'):
        train(name)
        review(name)
    tail_result = tail_evidence()
    history_pool = {'S0_s17', 'R0_s17', 'RS0_s17', 'C0_s17'}
    primary = choose(findings, history_pool)
    alternative = choose(findings, {'L0_s17'})
    shared.freeze(shared.STATE / 'decisions/history_candidate.json', {'selected': primary, 'second_mechanism': alternative, 'before_target': True})
    transfer_result = None
    if primary:
        recipe = shared.specification(primary)['recipe']
        transfer_name = 'T_' + recipe + '_s17'
        train(transfer_name)
        review(transfer_name)
        transfer_result = transfer(transfer_name)
        calibrate(transfer_name)
        if transfer_result['supported'] and remaining_slots() >= 2:
            paired_seed(recipe)
    if primary is None or (transfer_result and not transfer_result['supported']):
        if remaining_slots() >= 2:
            for name in ('N0_s17', 'N1_s17'):
                train(name)
                review(name)
                parent = 'L0_s17' if name == 'N0_s17' else 'REF_F_S'
                findings.append(paired_summary(name, parent))
            operator = choose(findings, {'N0_s17', 'N1_s17'})
            if operator and remaining_slots() >= 1:
                spec = shared.specification(operator)
                target_name = 'T_' + spec['recipe'] + '_s17'
                shared.freeze(shared.STATE / 'decisions/second_batch_before_target.json', {'selected': operator, 'exploration_after_first_batch': transfer_result is not None})
                train(target_name)
                review(target_name)
                transfer(target_name)
                calibrate(target_name)
                alternative = operator
    elif alternative and remaining_slots() >= 1:
        target_name = 'T_L0_s17'
        train(target_name)
        review(target_name)
        transfer(target_name)
        calibrate(target_name)
    if primary and transfer_result and transfer_result['supported'] and tail_result['supported']:
        source = shared.run_path(primary) / 'last.pt'
        tails = shared.load(shared.STATE / 'tail_sources.json')
        for name, schedule in [('HEND_OLD_s17', 'old'), ('HEND_LOW_s17', 'low')]:
            tails[name] = {'recipe': shared.specification(primary)['recipe'], 'fit_role': 'fit6800', 'schedule': schedule,
                           'source_checkpoint': str(source.relative_to(shared.ROOT)), 'source_sha256': shared.digest(source)}
        shared.save(shared.STATE / 'tail_sources.json', tails)
        for name in ('HEND_OLD_s17', 'HEND_LOW_s17'):
            train(name)
            review(name)
    if primary is None:
        primary = 'S0_s17'
    if alternative is None and (shared.STATE / 'decisions/stability_delivery_freeze.json').exists():
        alternative = shared.load(shared.STATE / 'decisions/stability_delivery_freeze.json')['name']
    finish(primary, alternative, findings, transfer_result, tail_result)

import numpy as np

from history_control_v22 import common as shared
from history_control_v22.evaluation import groups, stability


def summary(name, block):
    folder = shared.run_path(name)
    path = folder / f'summaries/block{block:03d}.json'
    if path.exists():
        return shared.load(path)
    config = shared.load(folder / 'config.json')
    shared.require(config.get('parent') is not None and block <= 35, 'Missing registered evaluation')
    return summary(config['parent'], block)


def endpoints(name):
    values = {block: summary(name, block) for block in (35, 40)}
    end = values[40]
    result = {'core_BA': shared.macro(end, shared.CORE, 'balanced_accuracy'),
              'core_AUC': shared.macro(end, shared.CORE, 'auc'),
              'mean_core_BA': float(np.mean([shared.macro(value, shared.CORE, 'balanced_accuracy') for value in values.values()])),
              'mean_core_AUC': float(np.mean([shared.macro(value, shared.CORE, 'auc') for value in values.values()])),
              'raw_BA': end['P0_RAW']['balanced_accuracy'], 'raw_BCE': end['P0_RAW']['bce'],
              'raw_real': end['P0_RAW']['real_recall'],
              'core_real': shared.macro(end, shared.CORE, 'real_recall'),
              'U_BA': shared.macro(end, shared.UNSEEN, 'balanced_accuracy'),
              'rank_BA': shared.macro(end, shared.RANK, 'balanced_accuracy'),
              'worst_rank_BA': min(end[condition]['balanced_accuracy'] for condition in shared.RANK)}
    for condition in ('P1_J75', 'V17_R_mid'):
        result[condition] = {'BA': end[condition]['balanced_accuracy'], 'AUC': end[condition]['auc'],
                             'real': end[condition]['real_recall'],
                             'mean_BA': float(np.mean([value[condition]['balanced_accuracy'] for value in values.values()])),
                             'mean_AUC': float(np.mean([value[condition]['auc'] for value in values.values()]))}
    return result


def compare(candidate, parent, recipe):
    current, reference = endpoints(candidate), endpoints(parent)
    delta = {key: round(current[key] - reference[key], 12) for key in current if key not in ('P1_J75', 'V17_R_mid')}
    for condition in ('P1_J75', 'V17_R_mid'):
        delta[condition] = {key: round(current[condition][key] - reference[condition][key], 12) for key in current[condition]}
    gate = shared.load(shared.QUEUE)['gates']['processing_eligibility']
    guards = {
        'core_AUC_end': delta['core_AUC'] >= gate['block040_and_mean35_40_core_AUC_min_delta'],
        'core_AUC_mean': delta['mean_core_AUC'] >= gate['block040_and_mean35_40_core_AUC_min_delta'],
        'raw_BA': delta['raw_BA'] >= gate['block040_raw_BA_min_delta'],
        'raw_real': delta['raw_real'] >= gate['block040_raw_real_recall_min_delta'],
        'core_real': delta['core_real'] >= gate['block040_core_real_recall_min_delta'],
        'unseen_BA': delta['U_BA'] >= gate['block040_U_BA_min_delta']}
    current_groups, parent_groups = groups(shared.run_path(candidate)), groups(shared.run_path(parent))
    for group, value in current_groups.items():
        if value['n'] >= gate['historical_AI_group_min_n']:
            guards['historical_' + group] = round(value['recall'] - parent_groups[group]['recall'], 12) >= gate['historical_AI_group_recall_min_delta']
    for condition in shared.TARGETS[recipe]:
        guards[condition + '_AUC_end'] = delta[condition]['AUC'] >= gate['all_registered_targets_block040_and_mean35_40_AUC_min_delta']
        guards[condition + '_AUC_mean'] = delta[condition]['mean_AUC'] >= gate['all_registered_targets_block040_and_mean35_40_AUC_min_delta']
        guards[condition + '_real'] = delta[condition]['real'] >= gate['all_registered_targets_block040_real_recall_min_delta']
    global_gate = gate['global_path']
    global_pass = delta['core_BA'] >= global_gate['block040_core_BA_min_delta'] and delta['mean_core_BA'] > 0
    target_gate = gate['registered_target_path']
    improving = [condition for condition in shared.TARGETS[recipe]
                 if delta[condition]['BA'] >= target_gate['improving_target_block040_BA_min_delta']
                 and delta[condition]['mean_BA'] > 0]
    target_pass = (bool(improving) and min(delta['core_BA'], delta['mean_core_BA']) >= 0
                   and all(min(delta[condition]['BA'], delta[condition]['mean_BA']) >= 0 for condition in shared.TARGETS[recipe]))
    protected = all(guards.values())
    eligible = protected and (global_pass or target_pass)
    return {'candidate': candidate, 'parent': parent, 'recipe': recipe, 'candidate_endpoints': current,
            'parent_endpoints': reference, 'delta': delta, 'guards': guards, 'protected': protected,
            'global_path_passed': global_pass, 'target_path_passed': target_pass, 'improving_targets': improving,
            'eligible': eligible, 'scope': ('global' if global_pass else 'target_scoped') if eligible else 'not_eligible',
            'historical_groups': {'candidate': current_groups, 'parent': parent_groups},
            'tolerances_are_engineering_not_significance': True}


def ranking(reports):
    eligible = [report for report in reports if report['eligible']]
    if not eligible:
        return None
    maximum = max(report['candidate_endpoints']['rank_BA'] for report in eligible)
    priority = [report for report in eligible if round(maximum - report['candidate_endpoints']['rank_BA'], 12) < .005]
    operations = {'NR': 28, 'GE': 34, 'NR_GE': 40}
    order = {'NR': 0, 'GE': 1, 'NR_GE': 2}
    return min(priority, key=lambda report: (-report['candidate_endpoints']['worst_rank_BA'],
               report['candidate_endpoints']['raw_BCE'], operations[report['recipe']], order[report['recipe']]))


def select_schedule():
    destination = shared.STATE / 'decisions/Sstar.json'
    if destination.exists():
        return shared.load(destination)
    gate = shared.load(shared.QUEUE)['gates']['TC_parent_selection']
    quality, drifts, events, records = [], [], [], []
    hard = True
    for seed in (17, 29):
        old_name, tc_name = f'V22_M_OLD_s{seed}', f'V22_M_TC_s{seed}'
        old, current = endpoints(old_name), endpoints(tc_name)
        delta = {field: round(current[field] - old[field], 12) for field in ('core_BA', 'core_AUC', 'raw_BA')}
        guarded = (delta['core_BA'] >= gate['each_seed_core_BA_min_delta']
                   and delta['core_AUC'] >= gate['each_seed_core_AUC_min_delta']
                   and delta['raw_BA'] >= gate['each_seed_raw_BA_min_delta'])
        hard = hard and guarded
        old_stability = stability(shared.run_path(old_name))
        tc_stability = stability(shared.run_path(tc_name), prefix=shared.run_path(old_name))
        drifts.append((old_stability['median_absolute_logit_drift'], tc_stability['median_absolute_logit_drift']))
        events.append((old_stability['flip_events'], tc_stability['flip_events']))
        quality.append(delta)
        records.append({'seed': seed, 'delta': delta, 'hard_guards': guarded, 'OLD': old_stability, 'TC': tc_stability})
    mean_delta_ba = round(float(np.mean([value['core_BA'] for value in quality])), 12)
    mean_delta_auc = round(float(np.mean([value['core_AUC'] for value in quality])), 12)
    drift_old, drift_tc = np.mean(drifts, axis=0).tolist()
    stable = drift_old > 0 and drift_tc <= .8 * drift_old and all(new <= 1.1 * old for old, new in events)
    quality_path = mean_delta_ba >= gate['quality_path']['mean_seed_core_BA_min_delta']
    noninferiority = gate['stable_noninferiority_path']
    stable_path = (mean_delta_ba >= noninferiority['mean_seed_core_BA_min_delta']
                   and mean_delta_auc >= noninferiority['mean_seed_core_AUC_min_delta'] and stable)
    selected = 'TC' if hard and (quality_path or stable_path) else 'OLD'
    report = {'selected': selected, 'hard_guards': hard, 'quality_path': quality_path,
              'stable_noninferiority_path': stable_path, 'stability_claim_passed': stable,
              'mean_core_BA_delta': mean_delta_ba, 'mean_core_AUC_delta': mean_delta_auc,
              'mean_drift_OLD': drift_old, 'mean_drift_TC': drift_tc, 'records': records,
              'test_output_used': False, 'frozen_at': shared.timestamp()}
    shared.freeze(destination, report)
    shared.table(shared.STATE / 'paired_tail_comparison.csv',
                 [{'seed': record['seed'], **record['delta'], 'hard_guards': record['hard_guards'],
                   'OLD_drift': record['OLD']['median_absolute_logit_drift'], 'TC_drift': record['TC']['median_absolute_logit_drift'],
                   'OLD_events': record['OLD']['flip_events'], 'TC_events': record['TC']['flip_events'],
                   'OLD_distinct': record['OLD']['distinct_images'], 'TC_distinct': record['TC']['distinct_images']} for record in records])
    shared.mark_task('B_FREEZE', 'completed', selected=selected)
    shared.event('schedule_frozen', selected=selected, mean_core_BA_delta=mean_delta_ba, stable=stable)
    return report


def confirm_seed29(report, candidate, parent):
    observed = compare(candidate, parent, report['recipe'])
    delta = observed['delta']
    if report['scope'] == 'global':
        direction = min(delta['core_BA'], delta['mean_core_BA']) >= 0
    else:
        direction = (min(delta['core_BA'], delta['mean_core_BA']) >= 0
                     and all(min(delta[condition]['BA'], delta[condition]['mean_BA']) >= 0 for condition in shared.TARGETS[report['recipe']]))
    result = {'passed': observed['protected'] and direction, 'direction_passed': direction,
              'seed17_frozen_scope': report['scope'], 'seed17_improving_targets': report['improving_targets'],
              'seed29_observation': observed, 'interaction_replication_claimed': False,
              'two_seeds_only_preliminary': True}
    shared.freeze(shared.STATE / 'confirmation/seed29.json', result)
    return result

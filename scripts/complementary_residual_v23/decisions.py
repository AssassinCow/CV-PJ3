import numpy as np

from complementary_residual_v23 import common as shared
from complementary_residual_v23.evaluation import rows_for, summary_rows


def ge(value, threshold):
    return shared.finite(value) and value + shared.load(shared.QUEUE)['gates']['inclusive_comparison_tolerance_pp'] >= threshold


def verdict(observations):
    gates = shared.load(shared.QUEUE)['gates']
    validity = all(all(shared.finite(observation[scope].get(key)) for key in minimum)
                   for observation in observations for scope, minimum in
                   (('b40', gates['minimum_delta_pp']), ('mean', gates['minimum_delta_pp']),
                    ('extra', gates['b40_each_condition_guards_pp'])))
    if not validity:
        return {'status': 'invalid', 'eligible': False, 'protected': False, 'signal': None}
    guards = [{'reference': observation.get('reference'), 'scope': scope, 'metric': key,
               'delta_pp': observation[scope][key], 'minimum_pp': minimum,
               'passed': ge(observation[scope][key], minimum)}
              for observation in observations
              for scope, thresholds in (('b40', gates['minimum_delta_pp']), ('mean', gates['minimum_delta_pp']),
                                         ('extra', gates['b40_each_condition_guards_pp']))
              for key, minimum in thresholds.items()]
    protected = all(guard['passed'] for guard in guards)
    signal_id = None
    for signal in gates['signals_priority_order']:
        if all(all(ge(observation['b40'][key], threshold) for key, threshold in signal['minimum_b40_delta_pp'].items())
               and all(ge(observation['mean'][key], threshold) for key, threshold in signal['minimum_mean_delta_pp'].items())
               for observation in observations):
            signal_id = signal['id']
            break
    state = (('confirmation_eligible' if protected else 'mechanism_only') if signal_id
             else ('inconclusive' if protected else 'not_supported'))
    return {'status': state, 'eligible': protected and signal_id is not None,
            'protected': protected, 'signal': signal_id, 'guards': guards}


def compare(seed, role='select600'):
    candidate = f'V23_C_COMP_s{seed}'
    references = [f'V22_M_OLD_s{seed}', f'V23_C_DUP_s{seed}']
    observed = {name: {block: summary_rows(rows_for(name, block, role), role) for block in (35, 40)}
                for name in [candidate] + references}
    observations = []
    for reference in references:
        deltas = {block: {key: 100 * (value - observed[reference][block]['summary'][key])
                          for key, value in observed[candidate][block]['summary'].items()} for block in (35, 40)}
        u_deltas = {condition: {metric: 100 * (observed[candidate][40]['conditions'][condition][field]
                                             - observed[reference][40]['conditions'][condition][field])
                                for metric, field in (('BA', 'balanced_accuracy'), ('AUC', 'auc'))}
                    for condition in shared.UNSEEN}
        group_deltas = {edge: 100 * (observed[candidate][40]['groups'][edge]['recall']
                                     - observed[reference][40]['groups'][edge]['recall'])
                        for edge in ('128', '256', '512', '1024')}
        observations.append({'reference': reference, 'b40': deltas[40],
                             'mean': {key: float(np.mean([deltas[block][key] for block in (35, 40)])) for key in deltas[40]},
                             'extra': {'each_U_BA': min(value['BA'] for value in u_deltas.values()),
                                       'each_U_AUC': min(value['AUC'] for value in u_deltas.values()),
                                       'each_historical_AI_group_raw_recall': min(group_deltas.values())},
                             'each_U': u_deltas, 'historical_AI_groups': group_deltas})
    return {'candidate': candidate, 'seed': seed, 'role': role, 'at': shared.timestamp(),
            'observations': observations, 'measurements': observed, 'test_used': False, **verdict(observations)}


def confirmation(report17, report29):
    if not report17['eligible']:
        return {'passed': False, 'reason': 'seed17_not_eligible'}
    gates = shared.load(shared.QUEUE)['gates']
    signal_id = report17['signal']
    signal = next(value for value in gates['signals_priority_order'] if value['id'] == signal_id)
    direction = all(ge(observation[scope][key], 0) for observation in report29['observations']
                    for scope, field in (('b40', 'minimum_b40_delta_pp'), ('mean', 'minimum_mean_delta_pp'))
                    for key in signal[field])
    required = gates['seed29']['minimum_two_seed_mean_primary_gain_pp_by_signal'][signal_id]
    gains = [(first['b40'][signal['primary']] + second['b40'][signal['primary']]) / 2
             for first, second in zip(report17['observations'], report29['observations'])]
    passed = report29['protected'] and direction and all(ge(gain, required) for gain in gains)
    return {'passed': passed, 'frozen_signal': signal_id, 'direction_passed': direction,
            'seed29_protected': report29['protected'], 'two_seed_primary_gain_pp': gains,
            'required_gain_pp': required, 'two_seeds_only_preliminary': True}


def delayed_review(report17, confirmation_report, cal_reports):
    signal_id = report17['signal']
    supported = report17['eligible'] and bool(confirmation_report and confirmation_report['passed'])
    observations = []
    if signal_id:
        signal = next(value for value in shared.load(shared.QUEUE)['gates']['signals_priority_order'] if value['id'] == signal_id)
        for report in cal_reports:
            direction = all(ge(observation[scope][key], 0) for observation in report['observations']
                            for scope, field in (('b40', 'minimum_b40_delta_pp'), ('mean', 'minimum_mean_delta_pp'))
                            for key in signal[field])
            observations.append({'seed': report['seed'], 'protected': report['protected'], 'direction_passed': direction})
        supported = supported and all(value['protected'] and value['direction_passed'] for value in observations)
    else:
        supported = False
    return {'local_replicated_candidate': supported, 'frozen_signal': signal_id,
            'cal_reports': observations, 'can_only_retain_or_downgrade': True,
            'no_training_triggered': True, 'not_independent_external_validation': True}

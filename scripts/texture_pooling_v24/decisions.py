import numpy as np

from complementary_residual_v23 import decisions as source
from texture_pooling_v24.adapt import namespace_for
from texture_pooling_v24 import common as shared
from texture_pooling_v24.evaluation import rows_for, summary_rows


adapted = namespace_for(source, {'shared': shared})
ge = adapted['ge']
verdict = adapted['verdict']
confirmation = adapted['confirmation']
delayed_review = adapted['delayed_review']


def compare(seed, role='select600'):
    candidate = f'V24_RP_CONTRAST_s{seed}'
    references = [f'V22_M_OLD_s{seed}', f'V24_RP_RAND_s{seed}']
    observed = {name: {block: summary_rows(rows_for(name, block, role), role) for block in (35, 40)}
                for name in [candidate] + references}
    observations = []
    for reference in references:
        deltas = {block: {key: 100 * (value - observed[reference][block]['summary'][key])
                          for key, value in observed[candidate][block]['summary'].items()} for block in (35, 40)}
        unseen = {condition: {metric: 100 * (observed[candidate][40]['conditions'][condition][field]
                                           - observed[reference][40]['conditions'][condition][field])
                              for metric, field in (('BA', 'balanced_accuracy'), ('AUC', 'auc'))}
                  for condition in shared.UNSEEN}
        groups = {edge: 100 * (observed[candidate][40]['groups'][edge]['recall']
                              - observed[reference][40]['groups'][edge]['recall']) for edge in ('128', '256', '512', '1024')}
        observations.append({'reference': reference, 'b40': deltas[40],
                             'mean': {key: float(np.mean([deltas[block][key] for block in (35, 40)])) for key in deltas[40]},
                             'extra': {'each_U_BA': min(value['BA'] for value in unseen.values()),
                                       'each_U_AUC': min(value['AUC'] for value in unseen.values()),
                                       'each_historical_AI_group_raw_recall': min(groups.values())},
                             'each_U': unseen, 'historical_AI_groups': groups})
    return {'candidate': candidate, 'seed': seed, 'role': role, 'at': shared.timestamp(),
            'observations': observations, 'measurements': observed, 'test_used': False, **verdict(observations)}

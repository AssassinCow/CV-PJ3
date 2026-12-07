import numpy as np
from scipy.stats import rankdata

from history_control_v22 import common as shared


def prediction_path(name, block, role='select600'):
    folder = shared.run_path(name)
    path = folder / 'predictions' / role / f'block{block:03d}.csv'
    if path.exists():
        return path
    config = shared.load(folder / 'config.json')
    shared.require(config.get('parent') is not None and block <= 35, 'Missing paired bootstrap predictions')
    return prediction_path(config['parent'], block, role)


def contrast(names, coefficients, output, conditions=None):
    conditions = conditions or shared.RANK
    members = shared.role('select600')
    identities = [row['image_id'] for row in members]
    labels = np.array([int(row['label']) for row in members])
    real, generated = np.flatnonzero(labels == 0), np.flatnonzero(labels == 1)
    random = np.random.default_rng(22017)
    indices = np.concatenate((random.choice(real, (2000, len(real))), random.choice(generated, (2000, len(generated)))), axis=1)
    replicas = {}
    points = {}
    for block in (35, 40):
        replicas[block] = {}
        points[block] = {}
        for condition in conditions:
            ba = np.zeros(2000)
            auc = np.zeros(2000)
            point_ba = point_auc = 0.
            for name, coefficient in zip(names, coefficients):
                rows = shared.numeric(shared.read_rows(prediction_path(name, block)))
                lookup = {row['image_id']: row for row in rows if row['condition'] == condition}
                shared.require(set(lookup) == set(identities), 'Paired bootstrap ID mismatch')
                values = np.array([lookup[identity]['logit'] for identity in identities])
                sampled = values[indices]
                correct = ((sampled >= 0) == labels[indices]).mean(axis=1)
                ranks = rankdata(sampled, axis=1, method='average')
                sampled_auc = (ranks[:, len(real):].sum(1) - len(generated) * (len(generated) + 1) / 2) / (len(real) * len(generated))
                ba += coefficient * correct
                auc += coefficient * sampled_auc
                score = shared.metrics([lookup[identity] for identity in identities])
                point_ba += coefficient * score['balanced_accuracy']
                point_auc += coefficient * score['auc']
            replicas[block][condition] = {'BA': ba, 'AUC': auc}
            points[block][condition] = {'BA': point_ba, 'AUC': point_auc}
    result = []
    aggregates = {condition: (condition,) for condition in conditions}
    aggregates['P_core'] = tuple(condition for condition in shared.CORE if condition in conditions)
    aggregates['P_rank'] = tuple(conditions)
    for block_kind, blocks in [('b40', (40,)), ('mean35_40', (35, 40))]:
        for condition, elements in aggregates.items():
            for metric in ('BA', 'AUC'):
                values = np.mean([replicas[block][element][metric] for block in blocks for element in elements], axis=0)
                point = float(np.mean([points[block][element][metric] for block in blocks for element in elements]))
                result.append({'endpoint': block_kind, 'condition': condition, 'metric': metric, 'delta': point,
                               'lower95': float(np.quantile(values, .025)), 'upper95': float(np.quantile(values, .975)),
                               'replicates': 2000, 'original_IDs_class_stratified': True,
                               'includes_seed_variance': False, 'multiple_testing_adjusted': False})
    shared.table(output, result)
    return result

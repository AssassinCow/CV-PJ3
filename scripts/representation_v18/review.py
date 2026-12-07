import gc
import hashlib
import math

import numpy as np
from scipy.stats import spearmanr
import torch

from representation_v18 import common as shared
from representation_v18.diagnostics import reference, fuse, release


def predictions(name, block, role='select600', conditions=('A_raw',)):
    path = shared.STATE / 'comparisons' / name / f'block{block:03d}' / role / ('+'.join(conditions) + '.csv')
    if path.exists():
        receipt = shared.load(path.with_suffix('.json'))
        shared.require(shared.digest(path) == receipt['prediction_sha256'], 'Prediction cache changed')
        return shared.numeric(shared.read_rows(path))
    aliases = {'REF_M': 'REF_F_S', 'REF_T_M': 'REF_T_F_S', 'REF_L0': 'L0_s17', 'REF_M29': 'M_s29', 'REF_S0': 'S0_s17', 'REF_R0': 'R0_s17', 'REF_T_R0': 'T_R0_s17'}
    inherited = shared.previous.STATE / 'comparisons' / aliases.get(name, '_missing') / f'block{block:03d}' / role / ('+'.join(conditions) + '.csv')
    if inherited.exists():
        receipt = shared.load(inherited.with_suffix('.json'))
        shared.require(shared.digest(inherited) == receipt['prediction_sha256'], 'Historical prediction cache changed')
        values = shared.numeric(shared.read_rows(inherited))
        checkpoint_hash = receipt['checkpoint_sha256']
    else:
        alternatives = list(path.parent.glob('*.csv'))
        if not name.startswith('REF_'):
            folder = shared.run_path(name)
            if role == 'select600':
                alternatives.extend([folder / f'select/raw/block{block:03d}.csv', folder / f'history_panel/raw/block{block:03d}.csv'])
            if role == 'target627':
                alternatives.append(folder / f'target/raw/block{block:03d}.csv')
        values, checkpoint_hash = None, None
        required = {(row['image_id'], condition) for row in shared.role(role) for condition in conditions}
        for alternative in alternatives:
            if not alternative.exists():
                continue
            candidate = [row for row in shared.numeric(shared.read_rows(alternative)) if row['condition'] in conditions]
            if {(row['image_id'], row['condition']) for row in candidate} == required:
                values = candidate
                if name.startswith('REF_'):
                    checkpoint_hash = shared.load(alternative.with_suffix('.json'))['checkpoint_sha256']
                else:
                    checkpoint_hash = shared.digest(shared.run_path(name) / f'checkpoints/raw/block{block:03d}.pt')
                break
        if values is None:
            model, checkpoint = reference(name, block)
            values = shared.panel_predict(model, shared.role(role), conditions, {'name': name, 'block': block, 'role': role})
            checkpoint_hash = shared.digest(checkpoint)
            release(model)
    shared.table(path, values)
    shared.save(path.with_suffix('.json'), {'prediction_sha256': shared.digest(path), 'checkpoint_sha256': checkpoint_hash,
                'role_sha256': shared.digest(shared.STATE / 'roles' / (role + '.csv')), 'conditions': list(conditions)})
    return values


def paired_metrics(candidate, parent, block, role, conditions):
    first, second = predictions(candidate, block, role, conditions), predictions(parent, block, role, conditions)
    right = {(row['image_id'], row['condition']): row for row in second}
    shared.require(set(right) == {(row['image_id'], row['condition']) for row in first}, 'Paired IDs differ')
    before, after = shared.condition_metrics(second), shared.condition_metrics(first)
    result = []
    for condition in conditions:
        members = [row for row in first if row['condition'] == condition]
        corrected = sum(row['prediction'] == row['label'] and right[(row['image_id'], condition)]['prediction'] != row['label'] for row in members)
        damaged = sum(row['prediction'] != row['label'] and right[(row['image_id'], condition)]['prediction'] == row['label'] for row in members)
        result.append({'block': block, 'condition': condition, 'candidate': after[condition], 'parent': before[condition],
                       'change': {key: after[condition][key] - before[condition][key] for key in ('auc', 'balanced_accuracy', 'bce', 'real_recall', 'AI_recall', 'AI_recall_at_FPR10')},
                       'corrected': corrected, 'damaged': damaged})
    return result


def compare(name, parent=None, role='select600'):
    parent = parent or shared.specification(name)['parent']
    path = shared.STATE / 'decisions' / (name + '_vs_' + parent + '_' + role + '.json')
    if path.exists():
        return shared.load(path)
    families = {'native': ('A_raw',), 'pressure': shared.PRESSURE, 'wide': shared.NEW[:4], 'geometry': shared.NEW[4:]}
    if role == 'target627':
        families = {'native': ('A_raw',), 'pressure': shared.PRESSURE}
    states = []
    for block in (35, 40):
        for family, conditions in families.items():
            states.extend({'family': family, **row} for row in paired_metrics(name, parent, block, role, conditions))
    family_results = {family: {metric: float(np.mean([row['change'][metric] for row in states if row['family'] == family]))
                               for metric in states[0]['change']} for family in families}
    warnings = []
    for condition in ('A_raw',) + shared.PRESSURE:
        values = [row for row in states if row['condition'] == condition]
        for metric in ('real_recall', 'AI_recall'):
            if len(values) == 2 and all(row['change'][metric] < -.02 - 1e-12 for row in values):
                warnings.append({'condition': condition, 'metric': metric, 'changes': [row['change'][metric] for row in values]})
    group_warnings = []
    metadata = {row['image_id']: row for row in shared.role(role)}
    for family, conditions in families.items():
        for condition in conditions:
            changes = {}
            for block in (35, 40):
                first = predictions(name, block, role, (condition,))
                second = {row['image_id']: row for row in predictions(parent, block, role, (condition,))}
                for label in (0, 1):
                    groups = sorted({metadata[row['image_id']]['historical_size'] if label == 1 else shared.previous.old.base.old.historical_group(metadata[row['image_id']]) for row in first if row['label'] == label})
                    for group in groups:
                        selected = [row for row in first if row['label'] == label and (metadata[row['image_id']]['historical_size'] if label == 1 else shared.previous.old.base.old.historical_group(metadata[row['image_id']])) == group]
                        excess = sum(row['prediction'] != label for row in selected) - sum(second[row['image_id']]['prediction'] != label for row in selected)
                        changes.setdefault((label, group, len(selected)), []).append(excess)
            for (label, group, count), excess in changes.items():
                limit = max(3, math.ceil(.02 * count)) if count >= 100 else 3
                if len(excess) == 2 and all(value >= limit for value in excess):
                    group_warnings.append({'condition': condition, 'label': label, 'group': group, 'images': count, 'excess_misses': excess, 'limit': limit})
    signal = []
    for family in families:
        for metric in ('auc', 'balanced_accuracy'):
            per_block = [np.mean([row['change'][metric] for row in states if row['family'] == family and row['block'] == block]) for block in (35, 40)]
            if all(value > 0 for value in per_block):
                signal.append(family + ':' + metric)
    safe = not warnings and not group_warnings
    result = {'candidate': name, 'parent_name': parent, 'role': role, 'states': states, 'families': family_results,
              'class_warnings': warnings, 'group_warnings': group_warnings, 'signals': signal,
              'safe': safe, 'supported': bool(signal) and safe, 'engineering_not_significance': True, 'test_used': False}
    shared.save(path, result)
    return result


def candidates(name):
    path = shared.STATE / 'delivery' / name / 'selection_freeze.json'
    if path.exists():
        return shared.load(path)['candidates']
    history = shared.load(shared.run_path(name) / 'history.json')
    definitions = [('fixed_end', history[-1]), ('native_BCE', min(history, key=lambda row: (row['selection']['bce'], row['block'])))]
    early = [row for row in history if 10 <= row['block'] <= 30 and row['selection']['balanced_accuracy'] >= .90]
    if early:
        definitions.append(('early_platform', min(early, key=lambda row: (row['selection']['bce'], row['block']))))
    robust = [row for row in history if row['processing'] and row['selection']['balanced_accuracy'] >= .90]
    if robust:
        definitions.append(('pressure_AUC', max(robust, key=lambda row: np.mean([row['processing'][condition]['auc'] for condition in shared.PRESSURE]))))
    selected = {}
    for purpose, row in definitions:
        value = selected.setdefault(row['block'], {'block': row['block'], 'checkpoint_sha256': row['checkpoint_sha256'], 'roles': []})
        value['roles'].append(purpose)
    shared.freeze(path, {'name': name, 'candidates': list(selected.values()), 'at': shared.timestamp(), 'test_used': False})
    return list(selected.values())


def curves(name):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot
    history = shared.load(shared.run_path(name) / 'history.json')
    figure, axes = pyplot.subplots(1, 3, figsize=(12, 3.5), layout='constrained')
    blocks = [row['block'] for row in history]
    axes[0].plot(blocks, [row['train_BCE'] for row in history], ':', label='Augmented train')
    axes[1].plot(blocks, [row['train_accuracy'] for row in history], ':', label='Augmented train')
    for axis, metric in zip(axes, ('bce', 'accuracy', 'auc')):
        axis.plot(blocks, [row['selection'][metric] for row in history], '-', label='Native select600')
        axis.set(xlabel='175-update block', title=metric)
        axis.legend()
    figure.suptitle('V18 ' + name + '; ordinary weights; unsmoothed')
    folder = shared.STATE / 'figures'
    folder.mkdir(exist_ok=True)
    figure.savefig(folder / (name + '_curves.png'), dpi=150)
    figure.savefig(folder / (name + '_curves.pdf'))
    pyplot.close(figure)


def stability(name):
    history = shared.load(shared.run_path(name) / 'history.json')
    before, flips, shifts = None, [], []
    for block in range(31, 41):
        rows = shared.numeric(shared.read_rows(shared.run_path(name) / f'select/raw/block{block:03d}.csv'))
        scores = np.array([row['logit'] for row in rows])
        if before is not None:
            flips.append(int(((scores >= 0) != (before >= 0)).sum()))
            shifts.append(float((scores - before).mean()))
        before = scores
    return {'name': name, 'mean_adjacent_flips': float(np.mean(flips)), 'common_shift_std': float(np.std(shifts)),
            'last10_AUC': float(np.mean([row['selection']['auc'] for row in history[-10:]])), 'last10_BA': float(np.mean([row['selection']['balanced_accuracy'] for row in history[-10:]]))}


def review(name):
    marker = shared.STATE / 'delivery' / name / 'replay.json'
    if marker.exists():
        return
    shared.setup(shared.specification(name)['seed'])
    replay = []
    for item in candidates(name):
        block = item['block']
        model, checkpoint = reference(name, block)
        shared.require(shared.digest(checkpoint) == item['checkpoint_sha256'], 'Frozen checkpoint changed')
        rows = shared.panel_predict(model, shared.role('select600'), ('A_raw',), {'name': name, 'block': block})
        before = shared.numeric(shared.read_rows(shared.run_path(name) / f'select/raw/block{block:03d}.csv'))
        shared.require([row['image_id'] for row in rows] == [row['image_id'] for row in before], 'Replay order mismatch')
        error = max(abs(left['logit'] - right['logit']) for left, right in zip(rows, before))
        shared.require(error == 0, 'Independent FP32 replay differs')
        folder = marker.parent / f'block{block:03d}'
        shared.table(folder / 'select_replay.csv', rows)
        dev = shared.panel_predict(model, shared.role('dev1200'), ('A_raw',), {'name': name, 'block': block})
        shared.table(folder / 'dev1200.csv', dev)
        shared.table(folder / 'dev_groups.csv', shared.groups(dev))
        replay.append({'block': block, 'maximum_error': error, 'dev': shared.metrics(dev), 'checkpoint_sha256': shared.digest(checkpoint)})
        release(model)
    compare(name)
    shared.save(marker, {'passed': True, 'states': replay, 'test_used': False})
    shared.save(marker.parent / 'stability.json', stability(name))
    curves(name)
    shared.event('review_complete', name=name)


def complementary_statistics(first, second, role='select600'):
    output = []
    for block in (35, 40):
        for conditions in (('A_raw',), shared.PRESSURE):
            left, right = predictions(first, block, role, conditions), predictions(second, block, role, conditions)
            combined = fuse(left, right)
            for condition, values in shared.condition_metrics(combined).items():
                selected = [row for row in left if row['condition'] == condition]
                partner = {row['image_id']: row for row in right if row['condition'] == condition}
                lookup = {row['image_id']: row for row in combined if row['condition'] == condition}
                output.append({'first': first, 'second': second, 'block': block, 'condition': condition,
                               'rank_correlation': float(spearmanr([row['logit'] for row in selected], [partner[row['image_id']]['logit'] for row in selected]).statistic),
                               'corrected_vs_second': sum(row['prediction'] != row['label'] and lookup[identity]['prediction'] == row['label'] for identity, row in partner.items()),
                               'damaged_vs_second': sum(row['prediction'] == row['label'] and lookup[identity]['prediction'] != row['label'] for identity, row in partner.items()), **values})
    shared.table(shared.STATE / 'synthesis' / (first + '_plus_' + second + '_' + role + '.csv'), output)
    return output


def test_distributions(name):
    folder = shared.STATE / 'test_distributions' / name
    if (folder / 'complete.json').exists():
        return shared.read_rows(folder / 'summary.csv')
    shared.require(not shared.specification(name)['transfer'], 'Transfer models do not infer test')
    shared.require((shared.STATE / 'decisions/final_before_test.json').exists(), 'Choices must freeze before test')
    blocks = sorted({20, 30, *range(31, 41), *[item['block'] for item in candidates(name)]})
    batches = shared.loader(shared.previous.TestImages())
    before, previous_block, summary = None, None, []
    for block in blocks:
        path = folder / f'block{block:03d}.csv'
        if path.exists():
            rows = shared.numeric(shared.read_rows(path))
        else:
            model, checkpoint = reference(name, block)
            rows = shared.predict(model, batches, {'name': name, 'block': block, 'role': 'unlabeled_test'})
            shared.table(path, rows)
            shared.save(path.with_suffix('.json'), {'checkpoint_sha256': shared.digest(checkpoint), 'predictions_sha256': shared.digest(path)})
            release(model)
        scores = np.array([row['logit'] for row in rows])
        record = {'name': name, 'block': block, 'predicted_real': int((scores < 0).sum()), 'predicted_AI': int((scores >= 0).sum()),
                  'logit_mean': float(scores.mean()), 'logit_q10': float(np.quantile(scores, .1)), 'logit_median': float(np.median(scores)), 'logit_q90': float(np.quantile(scores, .9)), 'test_accuracy': None}
        if before is not None:
            shared.require([row['image_id'] for row in rows] == before[0], 'Test ID order mismatch')
            previous = before[1]
            record.update(block_gap=block - previous_block, flips=int(((scores >= 0) != (previous >= 0)).sum()),
                          real_to_AI=int(((previous < 0) & (scores >= 0)).sum()), AI_to_real=int(((previous >= 0) & (scores < 0)).sum()),
                          mean_logit_change=float((scores - previous).mean()), rank_spearman=float(spearmanr(scores, previous).statistic))
        before, previous_block = ([row['image_id'] for row in rows], scores), block
        summary.append(record)
    shared.table(folder / 'summary.csv', summary)
    shared.save(folder / 'complete.json', {'completed': True, 'choices_frozen_before_test': True, 'blocks': blocks})
    return summary

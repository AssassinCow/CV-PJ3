import gc
import hashlib

import numpy as np
from scipy.stats import rankdata, spearmanr
import torch
from torch import nn

from robust_single_v19 import common as shared
from robust_single_v19.data import clear, loader, panel, predict
from robust_single_v19.models import model_for


class ReferenceAdapter(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.base = model
        self.auxiliary = False

    def forward(self, images, branch='native'):
        return self.base(images).flatten()


def reference(name, block):
    if not name.startswith('REF_'):
        folder = shared.run_path(name)
        config = shared.load(folder / 'config.json')
        checkpoint = folder / f'checkpoints/raw/block{block:03d}.pt'
        model = model_for(config)
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        shared.require(saved.get('kind') == 'raw', 'Only ordinary weights')
        model.load_state_dict(saved['model'], strict=True)
        return model.cuda().eval().requires_grad_(False), checkpoint
    from representation_v18.diagnostics import reference as old_reference
    aliases = {'REF_FS': 'REF_M', 'REF_F1024_FS': 'REF_T_M',
               'REF_COV': 'C_COV32_s17', 'REF_GAP': 'C_GAP32_s17', 'REF_NM': 'A_NM_s17'}
    model, checkpoint = old_reference(aliases[name], block)
    return ReferenceAdapter(model).eval().requires_grad_(False), checkpoint


def predictions(name, block, role='select600', conditions=('A_raw',), branch='native'):
    marker = hashlib.sha256('|'.join(conditions).encode()).hexdigest()[:12]
    path = shared.STATE / 'comparisons' / name / f'block{block:03d}' / role / branch / (marker + '.csv')
    receipt_path = path.with_suffix('.json')
    if path.exists():
        receipt = shared.load(receipt_path)
        shared.require(shared.digest(path) == receipt['predictions_sha256'], 'Cached prediction changed')
        return shared.numeric(shared.read_rows(path))
    cached = shared.run_path(name) / f'select/{branch}/block{block:03d}.csv'
    if not name.startswith('REF_') and role == 'select600' and conditions == ('A_raw',) and cached.exists():
        values = shared.numeric(shared.read_rows(cached))
        checkpoint = shared.run_path(name) / f'checkpoints/raw/block{block:03d}.pt'
    else:
        model, checkpoint = reference(name, block)
        values = panel(model, shared.role(role), conditions, branch,
                       {'name': name, 'block': block, 'role': role})
        del model
        gc.collect()
        torch.cuda.empty_cache()
    shared.table(path, values)
    shared.save(receipt_path, {'checkpoint_sha256': shared.digest(checkpoint),
                'predictions_sha256': shared.digest(path), 'role_sha256': shared.digest(shared.STATE / 'roles' / (role + '.csv')),
                'conditions': list(conditions), 'branch': branch, 'precision': 'FP32'})
    return values


def compare(candidate, parent=None, role=None, branch='native'):
    config = shared.load(shared.run_path(candidate) / 'config.json')
    parent = parent or config['parent']
    role = role or ('select600' if config['fold'] == 'F0' else 'holdout_' + config['fold'] + '_600')
    destination = shared.STATE / 'decisions' / f'{candidate}_vs_{parent}_{role}_{branch}.json'
    if destination.exists():
        return shared.load(destination)
    families = {'native': ('A_raw',), 'pressure': shared.PRESSURE,
                'unseen': shared.UNSEEN, 'geometry': shared.GEOMETRY, 'scale': shared.SCALE}
    records = []
    for block in (35, 40):
        first = predictions(candidate, block, role, shared.CONDITIONS, branch)
        parent_branch = branch if not parent.startswith('REF_') and shared.load(shared.run_path(parent) / 'config.json')['normalization'] == 'auxiliary' else 'native'
        second = predictions(parent, block, role, shared.CONDITIONS, parent_branch)
        lookup = {(row['image_id'], row['condition']): row for row in second}
        shared.require(set(lookup) == {(row['image_id'], row['condition']) for row in first}, 'Comparison ownership differs')
        left_metrics, right_metrics = shared.condition_metrics(first), shared.condition_metrics(second)
        for family, conditions in families.items():
            for condition in conditions:
                selected = [row for row in first if row['condition'] == condition]
                changes = {key: left_metrics[condition][key] - right_metrics[condition][key]
                           for key in ('auc', 'balanced_accuracy', 'bce', 'real_recall', 'AI_recall', 'AI_recall_at_FPR10', 'AI_recall_at_FPR5')}
                corrected = sum(row['prediction'] == row['label'] and lookup[(row['image_id'], condition)]['prediction'] != row['label'] for row in selected)
                damaged = sum(row['prediction'] != row['label'] and lookup[(row['image_id'], condition)]['prediction'] == row['label'] for row in selected)
                records.append({'block': block, 'family': family, 'condition': condition,
                                'candidate': left_metrics[condition], 'parent': right_metrics[condition],
                                'change': changes, 'corrected': corrected, 'damaged': damaged})
    effects = {family: {metric: float(np.mean([row['change'][metric] for row in records if row['family'] == family]))
                        for metric in records[0]['change']} for family in families}
    unseen_blocks = [float(np.mean([row['change']['auc'] for row in records if row['family'] == 'unseen' and row['block'] == block])) for block in (35, 40)]
    adverse = effects['native']['balanced_accuracy'] < -.02 or effects['geometry']['auc'] < -.05
    verdict = ('tradeoff' if adverse else 'supported_in_scope') if min(unseen_blocks) > 0 else 'inconclusive'
    if max(unseen_blocks) <= 0:
        verdict = 'not_supported_in_scope'
    result = {'candidate': candidate, 'parent': parent, 'role': role, 'branch': branch,
              'records': records, 'effects': effects, 'unseen_AUC_changes_by_block': unseen_blocks,
              'verdict': verdict, 'engineering_priority_not_statistical_proof': True, 'test_used': False}
    shared.save(destination, result)
    return result


def candidates(name):
    path = shared.STATE / 'delivery' / name / 'selection_freeze.json'
    if path.exists():
        return shared.load(path)['candidates']
    history = shared.load(shared.run_path(name) / 'history.json')
    choices = [('fixed40', history[-1]), ('native_BCE', min(history, key=lambda item: (item['selection']['bce'], item['block'])))]
    early = [item for item in history if 10 <= item['block'] <= 30 and item['selection']['balanced_accuracy'] >= .9]
    if early:
        choices.append(('early_platform', min(early, key=lambda item: item['selection']['bce'])))
    pressure = [item for item in history if item['processing'] and item['selection']['balanced_accuracy'] >= .9]
    if pressure:
        choices.append(('unseen_AUC', max(pressure, key=lambda item: np.mean([item['processing']['native'][condition]['auc'] for condition in shared.UNSEEN]))))
    selected = {}
    for purpose, item in choices:
        selected.setdefault(item['block'], {'block': item['block'], 'checkpoint_sha256': item['checkpoint_sha256'], 'roles': []})['roles'].append(purpose)
    shared.freeze(path, {'name': name, 'candidates': list(selected.values()), 'test_used': False, 'at': shared.timestamp()})
    return list(selected.values())


def curves(name):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot
    history = shared.load(shared.run_path(name) / 'history.json')
    figure, axes = pyplot.subplots(1, 3, figsize=(12, 3.5), layout='constrained')
    blocks = [item['block'] for item in history]
    axes[0].plot(blocks, [item['train_BCE'] for item in history], ':', label='Augmented train')
    axes[1].plot(blocks, [item['train_accuracy'] for item in history], ':', label='Encoded train')
    for axis, metric in zip(axes, ('bce', 'accuracy', 'auc')):
        for branch in history[-1]['branches']:
            axis.plot(blocks, [item['branches'][branch][metric] for item in history], label='Select600 ' + branch)
        axis.set(xlabel='175-update block', title=metric)
        axis.legend()
    figure.suptitle('V19 ' + name + '; ordinary; unsmoothed')
    destination = shared.STATE / 'figures'
    destination.mkdir(exist_ok=True)
    figure.savefig(destination / (name + '.png'), dpi=150)
    figure.savefig(destination / (name + '.pdf'))
    pyplot.close(figure)


def review(name):
    destination = shared.STATE / 'delivery' / name
    if (destination / 'replay.json').exists():
        return
    config = shared.load(shared.run_path(name) / 'config.json')
    branches = ('native', 'encoded') if config['normalization'] == 'auxiliary' else ('native',)
    states = []
    for selected in candidates(name):
        model, checkpoint = reference(name, selected['block'])
        shared.require(shared.digest(checkpoint) == selected['checkpoint_sha256'], 'Candidate checkpoint changed')
        for branch in branches:
            values = panel(model, shared.role('dev1200'), branch=branch,
                           context={'name': name, 'block': selected['block'], 'role': 'dev1200'})
            shared.table(destination / f'block{selected["block"]:03d}' / (branch + '_dev1200.csv'), values)
            before = shared.numeric(shared.read_rows(shared.run_path(name) / f'select/{branch}/block{selected["block"]:03d}.csv'))
            lookup = {row['image_id']: row for row in values}
            error = max(abs(row['logit'] - lookup[row['image_id']]['logit']) for row in before)
            shared.require(error == 0, 'V19 candidate replay mismatch')
            states.append({'block': selected['block'], 'branch': branch, 'maximum_error': error,
                           'dev1200': shared.metrics(values), 'checkpoint_sha256': shared.digest(checkpoint)})
        del model
        gc.collect()
        torch.cuda.empty_cache()
    for branch in branches:
        compare(name, branch=branch)
    shared.save(destination / 'replay.json', {'passed': True, 'states': states, 'test_used': False})
    curves(name)
    clear()
    shared.event('review_complete', name=name)


def bootstrap(candidate, parent, role, branch='native'):
    path = shared.STATE / 'synthesis' / f'{candidate}_vs_{parent}_{role}_{branch}_bootstrap.json'
    if path.exists():
        return shared.load(path)
    records = []
    for block in (35, 40):
        first = predictions(candidate, block, role, shared.UNSEEN, branch)
        other = predictions(parent, block, role, shared.UNSEEN, branch)
        identities = sorted({row['image_id'] for row in first})
        labels = {row['image_id']: row['label'] for row in first}
        ordered_ids = [identity for label in (0, 1) for identity in identities if labels[identity] == label]
        counts = [sum(labels[identity] == label for identity in ordered_ids) for label in (0, 1)]
        random = np.random.default_rng(19017)
        samples = np.stack([np.concatenate((random.integers(0, counts[0], counts[0]), random.integers(counts[0], sum(counts), counts[1]))) for repeat in range(2000)])
        changes = []
        for condition in shared.UNSEEN:
            left = {row['image_id']: row['logit'] for row in first if row['condition'] == condition}
            right = {row['image_id']: row['logit'] for row in other if row['condition'] == condition}
            left_values = np.array([left[identity] for identity in ordered_ids])
            right_values = np.array([right[identity] for identity in ordered_ids])
            estimates = []
            for offset in range(0, 2000, 100):
                selection = samples[offset:offset + 100]
                first_ranks = rankdata(left_values[selection], axis=1)
                second_ranks = rankdata(right_values[selection], axis=1)
                estimates.extend(((first_ranks[:, counts[0]:].sum(1) - second_ranks[:, counts[0]:].sum(1)) / (counts[0] * counts[1])).tolist())
            changes.append(estimates)
        distribution = np.mean(changes, axis=0)
        records.append({'block': block, 'unseen_macro_AUC_change_interval95': np.quantile(distribution, [.025, .975]).tolist()})
    result = {'candidate': candidate, 'parent': parent, 'role': role, 'states': records,
              'replicates': 2000, 'unit': 'original_ID_within_class', 'conditions_jointly_sampled': True,
              'exploratory_proxy_evidence': True}
    shared.save(path, result)
    return result

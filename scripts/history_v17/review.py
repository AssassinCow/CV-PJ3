from collections import defaultdict
import gc
import hashlib
import math

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from scipy.stats import spearmanr
import torch

from history_v17 import common as shared


def checkpoint_model(name, block):
    if name in ('REF_F_S', 'REF_T_F_S'):
        folder = shared.ROOT / ('runs/V16_T_F_S_s17' if name.startswith('REF_T') else 'runs/V16_F_S_s17')
        path = folder / f'checkpoints/raw/block{block:03d}.pt'
        model = shared.model_for('M')
    elif name in ('REF_B0', 'REF_B1'):
        if name == 'REF_B0':
            from training_pool_v7 import Baseline
            model = Baseline()
            path = shared.ROOT / f'runs/P68_B0_s17/checkpoints/raw/epoch{block:03d}.pt'
        else:
            from domain_v15.models import model_for
            model = model_for('B1')
            path = shared.ROOT / f'runs/V15_B1_s17/checkpoints/raw/block{block:03d}.pt'
    else:
        path = shared.run_path(name) / f'checkpoints/raw/block{block:03d}.pt'
        model = shared.model_for(shared.specification(name)['recipe'])
    state = torch.load(path, map_location='cpu', weights_only=False)
    model.load_state_dict(state['model'], strict=True)
    return model.cuda().eval().requires_grad_(False), path


def predictions(name, block, role, conditions=('A_raw',)):
    path = shared.STATE / 'comparisons' / name / f'block{block:03d}' / role / ('+'.join(conditions) + '.csv')
    if path.exists():
        receipt = shared.load(path.with_suffix('.json'))
        shared.require(shared.digest(path) == receipt['prediction_sha256'], 'Cached prediction changed')
        return shared.numeric(shared.read_rows(path))
    shared.status('matched_evaluation', name=name, block=block, role=role, conditions=list(conditions))
    model, checkpoint = checkpoint_model(name, block)
    values = shared.panel_predict(model, shared.role(role), conditions, {'name': name, 'block': block, 'role': role})
    shared.table(path, values)
    shared.save(path.with_suffix('.json'), {'prediction_sha256': shared.digest(path), 'checkpoint_sha256': shared.digest(checkpoint),
                'role_sha256': shared.digest(shared.STATE / 'roles' / (role + '.csv'))})
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return values


def condition_metrics(values):
    return {condition: shared.metrics([row for row in values if row['condition'] == condition])
            for condition in sorted({row['condition'] for row in values})}


def paired_summary(candidate, parent, role='select600'):
    families = {'pressure': shared.PRESSURE, 'wide': shared.NEW[:4], 'geometry': shared.NEW[4:]}
    findings, group_flags = [], []
    metadata = {row['image_id']: row for row in shared.role(role)}
    group_changes = defaultdict(list)
    for block in (35, 40):
        raw_left = predictions(candidate, block, role)
        raw_right = predictions(parent, block, role)
        raw_first, raw_second = shared.metrics(raw_left), shared.metrics(raw_right)
        row = {'block': block, 'native_BA': raw_first['balanced_accuracy'] - raw_second['balanced_accuracy'],
               'native_real_recall': raw_first['real_recall'] - raw_second['real_recall'],
               'native_AI_recall': raw_first['AI_recall'] - raw_second['AI_recall'], 'families': {}}
        all_conditions = [('A_raw', raw_left, raw_right)]
        for family, conditions in families.items():
            first = predictions(candidate, block, role, conditions)
            second = predictions(parent, block, role, conditions)
            metrics_left, metrics_right = condition_metrics(first), condition_metrics(second)
            row['families'][family] = {key: float(np.mean([metrics_left[condition][key] - metrics_right[condition][key]
                                                       for condition in conditions])) for key in ('auc', 'balanced_accuracy', 'real_recall', 'AI_recall')}
            all_conditions.extend((condition, [value for value in first if value['condition'] == condition],
                                   [value for value in second if value['condition'] == condition]) for condition in conditions)
        for condition, first, second in all_conditions:
            right = {value['image_id']: value for value in second}
            for group in ('128x128', '256x256', '512x512', '1024x1024'):
                members = [value for value in first if value['label'] == 1 and metadata[value['image_id']]['historical_size'] == group]
                if members:
                    excess = sum(value['prediction'] == 0 for value in members) - sum(right[value['image_id']]['prediction'] == 0 for value in members)
                    group_changes[(condition, group, len(members))].append(excess)
        findings.append(row)
    for (condition, group, images), changes in group_changes.items():
        limit = max(3, math.ceil(.10 * images))
        if len(changes) == 2 and all(value >= limit for value in changes):
            group_flags.append({'condition': condition, 'group': group, 'images': images, 'excess_misses_35_40': changes, 'limit': limit})
    families = {family: {key: float(np.mean([row['families'][family][key] for row in findings]))
                         for key in findings[0]['families'][family]} for family in findings[0]['families']}
    positive = [family for family in families if any(all(row['families'][family][key] > 0 for row in findings)
                                                   for key in ('auc', 'balanced_accuracy'))]
    native_ba = float(np.mean([row['native_BA'] for row in findings]))
    real_change = float(np.mean([row['native_real_recall'] for row in findings]))
    result = {'candidate': candidate, 'parent': parent, 'role': role, 'states': findings, 'families': families,
              'native_BA': native_ba, 'native_real_recall': real_change, 'positive_families': positive,
              'group_severe_flags': group_flags, 'strong': len(positive) >= 2 and native_ba >= -.01 and real_change >= -.02 and not group_flags,
              'has_signal': bool(positive), 'test_cal_target_used': False, 'engineering_not_significance': True}
    shared.save(shared.STATE / 'decisions' / (candidate + '_vs_' + parent + '.json'), result)
    return result


def candidates(name):
    path = shared.STATE / 'delivery' / name / 'selection_freeze.json'
    if path.exists():
        return shared.load(path)['candidates']
    history = shared.load(shared.run_path(name) / 'history.json')
    spec = shared.specification(name)
    last = 50 if spec['tail'] else 40
    definitions = [('fixed_end', next(row for row in history if row['block'] == last)),
                   ('native_BCE', min(history, key=lambda row: (row['selection']['bce'], row['block'])))]
    if not spec['tail']:
        early = [row for row in history if 10 <= row['block'] <= 30 and row['selection']['balanced_accuracy'] >= .90]
        if early:
            definitions.append(('early_platform_representative', min(early, key=lambda row: (row['selection']['bce'], row['block']))))
        robust = [row for row in history if all(condition in row['processing'] for condition in shared.PRESSURE)
                  and row['selection']['balanced_accuracy'] >= .90]
        if robust:
            definitions.append(('pressure_AUC_representative', max(robust, key=lambda row:
                                (np.mean([row['processing'][condition]['auc'] for condition in shared.PRESSURE]), -row['selection']['bce']))))
    result = {}
    for role, row in definitions:
        item = result.setdefault(row['block'], {'block': row['block'], 'roles': [], 'checkpoint_sha256': row['checkpoint_sha256']})
        item['roles'].append(role)
    shared.freeze(path, {'name': name, 'candidates': list(result.values()), 'test_cal_target_used': False, 'at': shared.timestamp()})
    return list(result.values())


def review(name):
    folder = shared.STATE / 'delivery' / name
    if (folder / 'replay.json').exists():
        return
    shared.setup(shared.specification(name)['seed'])
    replays = []
    for item in candidates(name):
        block = item['block']
        model, checkpoint = checkpoint_model(name, block)
        shared.require(shared.digest(checkpoint) == item['checkpoint_sha256'], 'Frozen weight changed')
        previous = shared.numeric(shared.read_rows(shared.run_path(name) / f'select/raw/block{block:03d}.csv'))
        values = shared.panel_predict(model, shared.role('select600'), ('A_raw',), {'name': name, 'block': block})
        shared.require([row['image_id'] for row in values] == [row['image_id'] for row in previous], 'Replay ID order mismatch')
        error = max(abs(left['logit'] - right['logit']) for left, right in zip(values, previous))
        shared.require(error == 0, 'Independent FP32 replay differs')
        shared.table(folder / f'block{block:03d}/select_replay.csv', values)
        dev = shared.panel_predict(model, shared.role('dev1200'), ('A_raw',), {'name': name, 'block': block})
        shared.table(folder / f'block{block:03d}/dev1200.csv', dev)
        shared.table(folder / f'block{block:03d}/dev_groups.csv', shared.groups(dev))
        boundary = shared.panel_predict(model, shared.role('select_panel256'), shared.BOUNDARIES, {'name': name, 'block': block})
        shared.table(folder / f'block{block:03d}/boundaries.csv', boundary)
        replays.append({'block': block, 'error': error, 'dev': shared.metrics(dev), 'boundaries': condition_metrics(boundary)})
        del model
        gc.collect()
        torch.cuda.empty_cache()
    shared.save(folder / 'replay.json', {'passed': True, 'states': replays, 'test_used': False})
    curves(name)


def transfer(name, parent='REF_T_F_S'):
    members = {row['image_id'] for row in shared.role(shared.specification(name)['fit_role'])}
    shared.require(not members & {row['image_id'] for row in shared.role('target627')}, 'Transfer target overlap')
    records = []
    for block in (35, 40):
        before = predictions(parent, block, 'target627', ('A_raw',) + shared.PRESSURE)
        after = predictions(name, block, 'target627', ('A_raw',) + shared.PRESSURE)
        first, second = condition_metrics(after), condition_metrics(before)
        for condition in first:
            records.append({'block': block, 'condition': condition, 'candidate': first[condition], 'parent': second[condition],
                            'AUC_change': first[condition]['auc'] - second[condition]['auc'],
                            'BA_change': first[condition]['balanced_accuracy'] - second[condition]['balanced_accuracy']})
    mean_auc = float(np.mean([row['AUC_change'] for row in records]))
    mean_ba = float(np.mean([row['BA_change'] for row in records]))
    result = {'name': name, 'parent': parent, 'states': records, 'mean_AUC_change': mean_auc, 'mean_BA_change': mean_ba,
              'supported': (mean_auc > 0 and mean_ba >= -.005) or (mean_ba > 0 and mean_auc >= -.005),
              'development_proxy_not_generator_holdout': True}
    shared.save(shared.STATE / 'transfer' / name / 'summary.json', result)
    return result


def calibrate(name, block=40):
    fitted = predictions(name, block, 'cal_fit300')
    logits = np.array([row['logit'] for row in fitted])
    labels = np.array([row['label'] for row in fitted])
    bias = float(minimize_scalar(lambda value: np.mean(np.logaddexp(0, logits + value) - labels * (logits + value)),
                                bounds=(-20, 20), method='bounded').x)
    result = {'bias': bias, 'fit_role': 'cal_fit300', 'deployed_to_test': False, 'conditions': []}
    for role in ('cal_check300', 'target627'):
        values = predictions(name, block, role, ('A_raw',) + shared.PRESSURE)
        changed = [{**row, 'logit': row['logit'] + bias, 'probability': float(expit(row['logit'] + bias)),
                    'prediction': int(row['logit'] + bias >= 0)} for row in values]
        result['conditions'].append({'role': role, 'before': condition_metrics(values), 'after': condition_metrics(changed)})
    shared.save(shared.STATE / 'calibration' / name / 'summary.json', result)


def curves(name):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot
    rows = shared.load(shared.run_path(name) / 'history.json')
    destination = shared.STATE / 'figures'
    destination.mkdir(exist_ok=True)
    figure, axes = pyplot.subplots(1, 3, figsize=(12, 3.5), layout='constrained')
    blocks = [row['block'] for row in rows]
    axes[0].plot(blocks, [row['train_BCE'] for row in rows], ':', label='Augmented train')
    axes[1].plot(blocks, [row['train_accuracy'] for row in rows], ':', label='Augmented train')
    for axis, key in zip(axes, ('bce', 'accuracy', 'auc')):
        axis.plot(blocks, [row['selection'][key] for row in rows], label='Native select600')
        axis.set_xlabel('175-update block')
        axis.set_title(key)
        axis.legend()
    figure.suptitle('V17 ' + name + '; ordinary weights; unsmoothed')
    figure.savefig(destination / (name + '_curves.png'), dpi=140)
    figure.savefig(destination / (name + '_curves.pdf'))
    pyplot.close(figure)


def test_distributions(name):
    folder = shared.STATE / 'test_distributions' / name
    if (folder / 'complete.json').exists():
        return shared.read_rows(folder / 'summary.csv')
    spec = shared.specification(name)
    shared.require(not spec['transfer'], 'Transfer trajectory does not infer test')
    blocks = sorted(({20, 30, *range(31, 41)} if not spec['tail'] else set(range(41, 51))) |
                    {row['block'] for row in candidates(name)})
    batches = shared.loader(shared.TestImages())
    previous, previous_block, summary = None, None, []
    for block in blocks:
        path = folder / f'block{block:03d}.csv'
        if path.exists():
            values = shared.numeric(shared.read_rows(path))
        else:
            model, checkpoint = checkpoint_model(name, block)
            values = shared.predict(model, batches, {'name': name, 'block': block, 'role': 'unlabeled_test'})
            shared.table(path, values)
            shared.save(path.with_suffix('.json'), {'checkpoint_sha256': shared.digest(checkpoint), 'predictions_sha256': shared.digest(path)})
            del model
            gc.collect()
            torch.cuda.empty_cache()
        scores = np.array([row['logit'] for row in values])
        record = {'name': name, 'block': block, 'predicted_real': int((scores < 0).sum()), 'predicted_AI': int((scores >= 0).sum()),
                  'logit_mean': float(scores.mean()), 'logit_q10': float(np.quantile(scores, .1)), 'logit_median': float(np.median(scores)),
                  'logit_q90': float(np.quantile(scores, .9)), 'test_accuracy': None}
        if previous is not None:
            shared.require([row['image_id'] for row in values] == [row['image_id'] for row in previous], 'Test ID order mismatch')
            before = np.array([row['logit'] for row in previous])
            record.update(block_gap=block - previous_block, flips=int(((scores >= 0) != (before >= 0)).sum()),
                          real_to_AI=int(((before < 0) & (scores >= 0)).sum()), AI_to_real=int(((before >= 0) & (scores < 0)).sum()),
                          mean_logit_change=float((scores - before).mean()), rank_spearman=float(spearmanr(scores, before).statistic))
        summary.append(record)
        previous, previous_block = values, block
    shared.table(folder / 'summary.csv', summary)
    shared.save(folder / 'complete.json', {'completed': True, 'choices_frozen_before_test': True, 'blocks': blocks})
    return summary


def submission(path, values):
    template = shared.read_rows(shared.old.base.bridge.current.DATA / 'sample_submission.csv')
    mapping = {row['image_id']: row for row in values}
    shared.require(len(values) == len(mapping) == len(template) == 1000 and set(mapping) == {row['image_id'] for row in template}, 'Submission template mismatch')
    shared.table(path, [{'image_id': row['image_id'], 'label': int(mapping[row['image_id']]['probability'] >= .5)} for row in template])
    return {'path': str(path.relative_to(shared.ROOT)), 'sha256': shared.digest(path), 'predicted_AI': sum(row['probability'] >= .5 for row in values)}


def deliver(primary, alternate=None):
    from evidence_v9_existing import location
    partner = {row['image_id']: row for row in shared.numeric(shared.read_rows(location('B0', 'test')))}
    items = candidates(primary)
    matched = 50 if shared.specification(primary)['tail'] else 40
    native = next(item['block'] for item in items if 'native_BCE' in item['roles'])
    work = [(primary, block) for block in sorted({matched, native})]
    if alternate:
        work.append((alternate, 50 if shared.specification(alternate)['tail'] else 40))
    catalog = []
    for name, block in work:
        path = shared.STATE / 'test_distributions' / name / f'block{block:03d}.csv'
        values = shared.numeric(shared.read_rows(path))
        combined = [{**row, 'probability': .5 * (row['probability'] + partner[row['image_id']]['probability'])} for row in values]
        for kind, rows in [('single', values), ('B0_equal', combined)]:
            proof = submission(shared.STATE / 'delivery/final' / f'submission_V17_{name}_block{block:03d}_{kind}.csv', rows)
            catalog.append({'name': name, 'block': block, 'system': kind, 'competition_accuracy': None, **proof})
    shared.require(len(catalog) <= 6, 'Final submission list exceeded six')
    shared.table(shared.STATE / 'submission_catalog.csv', catalog)
    return catalog

from collections import Counter
import gc
import hashlib
import json
import time

import numpy as np
from scipy.stats import rankdata, spearmanr
import torch

from normalization_v21 import common as shared
from normalization_v21.data import panel, clear, loader, predict
from normalization_v21.models import model_for

def checkpoint_path(name, block):
    if name.startswith('TC_') and block == 35:
        return shared.run_path(name.removeprefix('TC_')) / 'checkpoints/raw/block035.pt'
    if '_R_' in name:
        return shared.STATE / 'derived' / name / ('block%03d.pt' % block)
    if name in shared.SOURCES:
        return shared.ROOT / 'runs' / shared.SOURCES[name] / ('checkpoints/raw/block%03d.pt' % block)
    return shared.run_path(name) / ('checkpoints/raw/block%03d.pt' % block)

def reference(name, block):
    checkpoint = checkpoint_path(name, block)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    shared.require(saved.get('kind') == 'raw', 'V21 accepts ordinary weights only')
    config = shared.configuration(name + '_s17' if name in shared.SOURCES else name)
    model = model_for(config)
    model.load_state_dict(saved['model'], strict=True)
    return model.cuda().eval().requires_grad_(False), checkpoint

def branch_for(name):
    return 'encoded' if name.startswith('AE_') else 'native'

def prediction_path(name, block, role, conditions, branch):
    marker = hashlib.sha256('|'.join(conditions).encode()).hexdigest()[:12]
    return shared.STATE / 'predictions' / name / ('block%03d' % block) / role / branch / (marker + '.csv')

def predictions(name, block, role, conditions=shared.CONDITIONS, branch=None):
    branch = branch or branch_for(name)
    path = prediction_path(name, block, role, conditions, branch)
    checkpoint = checkpoint_path(name, block)
    if not path.exists() and name in shared.SOURCES:
        legacy_name = name + '_s17' if name.startswith('GN_') else name
        marker = hashlib.sha256('|'.join(conditions).encode()).hexdigest()[:12]
        legacy = shared.base.STATE / 'predictions' / legacy_name / ('block%03d' % block) / role / 'native' / (marker + '.csv')
        if legacy.exists():
            receipt = shared.load(legacy.with_suffix('.json'))
            shared.require(receipt['checkpoint_sha256'] == shared.digest(checkpoint) and receipt['predictions_sha256'] == shared.digest(legacy), 'Historical prediction identity mismatch')
            shared.require(receipt['role_sha256'] == shared.digest(shared.STATE / 'roles' / (role + '.csv')), 'Historical role identity mismatch')
            shared.table(path, shared.read_rows(legacy))
            shared.save(path.with_suffix('.json'), {**receipt, 'predictions_sha256': shared.digest(path), 'reused_from': str(legacy)})
    if path.exists():
        receipt = shared.load(path.with_suffix('.json'))
        shared.require(shared.digest(path) == receipt['predictions_sha256'] and shared.digest(checkpoint) == receipt['checkpoint_sha256'], 'V21 cached identity mismatch')
        return shared.numeric(shared.read_rows(path))
    model, checkpoint = reference(name, block)
    if role == 'test1000':
        shared.require((shared.STATE / 'delivery/pretest_freeze.json').exists(), 'Test inference before selection freeze')
        shared.require('_F0' in name, 'Proxy model cannot infer official test')
        rows = predict(model, loader(shared.old.previous.previous.TestImages()), branch, {'name': name, 'block': block, 'role': role})
    else:
        rows = panel(model, shared.role(role), conditions, branch, {'name': name, 'block': block, 'role': role})
    shared.table(path, rows)
    shared.save(path.with_suffix('.json'), {'checkpoint_sha256': shared.digest(checkpoint),
                'predictions_sha256': shared.digest(path), 'role_sha256': shared.digest(shared.STATE / 'roles' / (role + '.csv')),
                'branch': branch, 'conditions': conditions, 'FP32': True})
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return rows

def summary_row(name, fold, block, rows):
    values = shared.condition_metrics(rows)
    raw = values['A_raw']
    unseen = [values[condition] for condition in shared.UNSEEN]
    return {'name': name, 'fold': fold, 'block': block, 'branch': branch_for(name),
            'raw_BA': raw['balanced_accuracy'], 'raw_real_recall': raw['real_recall'],
            'raw_AI_recall': raw['AI_recall'], 'raw_BCE': raw['bce'], 'raw_AUC': raw['auc'],
            'U_AUC': float(np.mean([item['auc'] for item in unseen])),
            'U_BA': float(np.mean([item['balanced_accuracy'] for item in unseen])),
            'U_real_recall': float(np.mean([item['real_recall'] for item in unseen])),
            'U_AI_recall': float(np.mean([item['AI_recall'] for item in unseen]))}

def compare_bootstrap(name, parent, fold, blocks=(35, 40)):
    destination = shared.STATE / 'decisions' / (name + '_vs_' + parent + '.json')
    if destination.exists():
        return shared.load(destination)
    role = 'select600' if fold == 'F0' else 'holdout_' + fold + '_600'
    records = []
    for block in blocks:
        first = predictions(name, block, role)
        second = predictions(parent, block, role, branch='native')
        identities = sorted({row['image_id'] for row in first}, key=lambda identity: next(row['label'] for row in first if row['image_id'] == identity))
        labels = {row['image_id']: row['label'] for row in first}
        real = sum(labels[identity] == 0 for identity in identities)
        total = len(identities)
        random = np.random.default_rng(20017)
        samples = np.stack([np.r_[random.integers(0, real, real), random.integers(real, total, total - real)] for repeat in range(2000)])
        changes = []
        ba_changes = []
        for condition in shared.UNSEEN:
            left_lookup = {row['image_id']: row['logit'] for row in first if row['condition'] == condition}
            right_lookup = {row['image_id']: row['logit'] for row in second if row['condition'] == condition}
            left = np.array([left_lookup[identity] for identity in identities])
            right = np.array([right_lookup[identity] for identity in identities])
            estimates = []
            for offset in range(0, 2000, 100):
                selection = samples[offset:offset + 100]
                estimates.extend(((rankdata(left[selection], axis=1)[:, real:].sum(1) - rankdata(right[selection], axis=1)[:, real:].sum(1)) / (real * (total - real))).tolist())
            changes.append(estimates)
            correct_delta = ((left >= 0) == np.array([labels[identity] for identity in identities])) * 1. - ((right >= 0) == np.array([labels[identity] for identity in identities])) * 1.
            ba_changes.append(correct_delta[samples].mean(axis=1))
        candidate = summary_row(name, fold, block, first)
        baseline = summary_row(parent, fold, block, second)
        records.append({'block': block, 'candidate': candidate, 'parent': baseline,
                        'changes': {key: candidate[key] - baseline[key] for key in ('raw_BA', 'raw_real_recall', 'raw_AI_recall', 'U_AUC', 'U_BA')},
                        'U_AUC_change_interval95': np.quantile(np.mean(changes, axis=0), [.025, .975]).tolist()})
        records[-1]['U_BA_change_interval95'] = np.quantile(np.mean(ba_changes, axis=0), [.025, .975]).tolist()
    effects = {key: float(np.mean([item['changes'][key] for item in records])) for key in records[0]['changes']}
    supported = effects['U_AUC'] > 0 and effects['U_BA'] >= 0 and effects['raw_BA'] >= 0
    state_sensitive = any(item['changes']['U_AUC'] <= 0 for item in records)
    result = {'name': name, 'parent': parent, 'fold': fold, 'records': records, 'effects': effects,
              'supported_in_scope': supported, 'state_sensitive': state_sensitive,
              'test_used': False, 'bootstrap_replicates': 2000, 'unit': 'original ID within class; shared across conditions',
              'single_seed': True, 'proxy_not_generator_holdout': True}
    shared.save(destination, result)
    return result

def evaluate_route(name, fold):
    role = 'select600' if fold == 'F0' else 'holdout_' + fold + '_600'
    for block in (35, 40):
        predictions(name, block, role)
        if name.startswith('AE_'):
            predictions(name, block, role, branch='native')
    if fold != 'F0':
        predictions(name, 40, 'holdout_' + fold + '_854')
    predictions(name, 40, role, shared.GEOMETRY)
    return compare_bootstrap(name, 'FS_' + fold, fold)

from collections import Counter
import copy
import gc
import hashlib
import itertools
import math

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from scipy.stats import spearmanr
import torch

from history_v17 import review as old_review
from representation_v18 import common as shared


def reference(name, block=40):
    names = {'REF_M': 'REF_F_S', 'REF_T_M': 'REF_T_F_S', 'REF_L0': 'L0_s17', 'REF_B0': 'REF_B0',
             'REF_S0': 'S0_s17', 'REF_R0': 'R0_s17', 'REF_R029': 'R0_s29', 'REF_M29': 'M_s29', 'REF_T_R0': 'T_R0_s17'}
    if name in names:
        return old_review.checkpoint_model(names[name], block)
    if name == 'REF_T_B0':
        from transfer_v12_models import model_for
        model = model_for('D0')
        path = shared.ROOT / f'runs/V12_D0_s17/checkpoints/raw/epoch{block:03d}.pt'
    else:
        config = shared.configuration(name)
        model = shared.model_for(config)
        path = shared.run_path(name) / f'checkpoints/raw/block{block:03d}.pt'
    state = torch.load(path, map_location='cpu', weights_only=False)
    shared.require(state.get('kind', 'raw') == 'raw', 'Only ordinary weights are allowed')
    model.load_state_dict(state['model'], strict=True)
    return model.cuda().eval().requires_grad_(False), path


def fuse(first, second):
    lookup = {(row['image_id'], row['condition']): row for row in second}
    shared.require(set(lookup) == {(row['image_id'], row['condition']) for row in first}, 'Fusion IDs differ')
    result = []
    for row in first:
        other = lookup[(row['image_id'], row['condition'])]
        shared.require(row['label'] == other['label'], 'Fusion labels differ')
        probability = (row['probability'] + other['probability']) / 2
        clipped = min(max(probability, 1e-15), 1 - 1e-15)
        result.append({**row, 'probability': probability, 'logit': math.log(clipped / (1 - clipped)), 'prediction': int(probability >= .5)})
    return result


def release(model):
    del model
    shared.clear()
    gc.collect()
    torch.cuda.empty_cache()


def cached_diagnostic(label, model, members, conditions, flipped=False):
    path = shared.STATE / 'diagnostics' / label / ('flipped.csv' if flipped else 'raw.csv')
    if path.exists():
        return shared.numeric(shared.read_rows(path))
    values = shared.panel_predict(model, members, conditions, {'diagnostic': label}, flipped=flipped)
    shared.table(path, values)
    shared.save(path.with_suffix('.json'), {'predictions_sha256': shared.digest(path), 'conditions': list(conditions),
                'member_ids_sha256': hashlib.sha256('|'.join(row['image_id'] for row in members).encode()).hexdigest(), 'flipped_RGB': flipped})
    return values


def identity_check():
    path = shared.STATE / 'checks/reference_replay.json'
    if path.exists():
        shared.require(shared.load(path)['passed'], 'Invalid reference replay')
        return
    checks = []
    for name, source in [('REF_M', 'research/hypotheses_v16_20261202/delivery/F_S/raw_block040/dev1200.csv'),
                         ('REF_R0', 'research/history_v17_20261203/delivery/R0_s17/block040/dev1200.csv')]:
        model, checkpoint = reference(name)
        rows = cached_diagnostic('D0/' + name, model, shared.role('dev1200'), ('A_raw',))
        expected = {row['image_id']: row for row in shared.numeric(shared.read_rows(shared.ROOT / source))}
        differences = np.array([row['logit'] - expected[row['image_id']]['logit'] for row in rows])
        flips = [row['image_id'] for row in rows if row['prediction'] != expected[row['image_id']]['prediction']]
        shared.require(np.max(np.abs(differences)) == 0 and not flips, 'Frozen FP32 replay differs: ' + name)
        checks.append({'name': name, 'checkpoint_sha256': shared.digest(checkpoint), 'maximum_error': float(np.abs(differences).max()), 'flips': flips})
        release(model)
    shared.save(path, {'passed': True, 'states': checks, 'TF32': False, 'FP32': True, 'new_training': False})


def scale_probe():
    path = shared.STATE / 'diagnostics/D1/summary.csv'
    if (path.parent / 'complete.json').exists():
        return
    conditions = tuple(f'Dscale_{edge}_{chain}' for edge in (240, 248, 255, 256, 257, 264, 288, 320, 384, 480, 512) for chain in ('raw', 'mid'))
    summary, residuals = [], []
    for name in ('REF_M', 'REF_S0', 'REF_R0'):
        model, checkpoint = reference(name)
        missing = [condition for condition in conditions if not (shared.STATE / 'diagnostics/D1' / name / condition / 'raw.csv').exists()]
        if missing:
            collected = shared.panel_predict(model, shared.role('scale128'), missing, {'diagnostic': 'D1/batched/' + name})
            for condition in missing:
                destination = shared.STATE / 'diagnostics/D1' / name / condition / 'raw.csv'
                selected = [row for row in collected if row['condition'] == condition]
                shared.table(destination, selected)
                shared.save(destination.with_suffix('.json'), {'predictions_sha256': shared.digest(destination), 'conditions': [condition], 'flipped_RGB': False,
                            'batched_conditions': True, 'per_condition_images': 128, 'forward_batch': 8})
        for condition in conditions:
            values = cached_diagnostic('D1/' + name + '/' + condition, model, shared.role('scale128'), (condition,))
            summary.append({'name': name, 'condition': condition, 'checkpoint_sha256': shared.digest(checkpoint), **shared.metrics(values)})
            residual_path = shared.STATE / 'diagnostics/D1' / name / condition / 'residuals.csv'
            if residual_path.exists():
                residuals.extend(shared.read_rows(residual_path))
            else:
                local = []
                dataset = shared.EvaluationImages(shared.role('scale128'), (condition,))
                with shared.previous.old.base.bridge.inference_settings(), torch.inference_mode():
                    for offset in range(0, len(dataset), 8):
                        items = [dataset[index] for index in range(offset, min(offset + 8, len(dataset)))]
                        images = shared.previous.old.base.normalized(torch.stack([item['images'] for item in items]).cuda())
                        residual = images - model.lpd(images)
                        rms = residual.square().mean((-3, -2, -1)).sqrt().cpu().tolist()
                        zeros = (residual == 0).float().mean((-3, -2, -1)).cpu().tolist()
                        local.extend({'name': name, 'condition': condition, 'image_id': item['image_id'], 'label': item['label'],
                                      'RMS': rms[index], 'zero_fraction': zeros[index]} for index, item in enumerate(items))
                shared.table(residual_path, local)
                residuals.extend(local)
        release(model)
        shared.table(path, summary)
    shared.event('scale_diagnostic_complete', conditions=len(conditions), models=3)
    shared.table(path.parent / 'residual_statistics.csv', residuals)
    shared.save(path.parent / 'complete.json', {'completed': True, 'models': 3, 'conditions': len(conditions)})


def bn_probe():
    marker = shared.STATE / 'diagnostics/D2/complete.json'
    if marker.exists():
        return
    summaries = []
    members = shared.role('select_panel256')
    conditions = ('A_raw', 'A_mid420', 'R_mid')
    for name, first, second in (('REF_R0', 35, 36), ('REF_R0', 36, 40), ('REF_M', 39, 40)):
        left, left_path = reference(name, first)
        right, right_path = reference(name, second)
        states = {first: copy.deepcopy(left.state_dict()), second: copy.deepcopy(right.state_dict())}
        for weights, buffers in itertools.product((first, second), repeat=2):
            combined = {key: states[buffers][key] if key.endswith(('running_mean', 'running_var', 'num_batches_tracked')) else value
                        for key, value in states[weights].items()}
            left.load_state_dict(combined, strict=True)
            label = f'D2/swap/{name}_{first}_{second}_W{weights}_B{buffers}'
            values = cached_diagnostic(label, left, members, conditions)
            summaries.extend({'name': name, 'weight_block': weights, 'BN_block': buffers, 'pair': f'{first}_{second}',
                              'condition': condition, **metrics} for condition, metrics in shared.condition_metrics(values).items())
        release(left)
        release(right)
    fit = shared.role('fit6800')
    chosen = []
    for label in ('0', '1'):
        groups = {}
        for row in fit:
            if row['label'] == label:
                groups.setdefault(row['historical_group'], []).append(row)
        allocations = {key: int(len(values) * 512 / 3400) for key, values in groups.items()}
        remaining = 512 - sum(allocations.values())
        order = sorted(groups, key=lambda key: (-(len(groups[key]) * 512 / 3400 - allocations[key]), key))
        for key in order[:remaining]:
            allocations[key] += 1
        for key, values in groups.items():
            chosen.extend(sorted(values, key=lambda row: hashlib.sha256(('V18-BN|' + row['image_id']).encode()).hexdigest())[:allocations[key]])
    shared.require(Counter(row['label'] for row in chosen) == {'0': 512, '1': 512}, 'BN ownership quota')
    shared.table(shared.STATE / 'roles/BN_fit1024.csv', chosen)
    for name in ('REF_M', 'REF_R0'):
        source, checkpoint = reference(name)
        original = copy.deepcopy(source.state_dict())
        for recipe in ('M', 'raw_only'):
            source.load_state_dict(original)
            source.eval()
            modules = [module for module in source.modules() if isinstance(module, torch.nn.BatchNorm2d)]
            for module in modules:
                module.reset_running_stats()
                module.momentum = None
                module.train()
            sampler = shared.Sampler(chosen, 'M')
            dataset = shared.TrainingImages(chosen, 'M')
            seen = []
            with shared.previous.old.base.bridge.inference_settings(), torch.no_grad():
                for keys in itertools.islice(sampler, 32):
                    if recipe == 'raw_only':
                        keys = [(key[0], key[1], key[2], 'raw', 'raw', 'raw', 512, key[7], key[8]) for key in keys]
                    batch = shared.collate([dataset[key] for key in keys])
                    shared.forward(source, torch.stack(batch['images']).cuda())
                    seen.extend(batch['image_ids'])
            source.eval()
            shared.require(len(seen) == len(set(seen)) == 1024, 'BN calibration duplicate or missing IDs')
            shared.require(all(torch.equal(value, original[key]) for key, value in source.state_dict().items()
                               if not key.endswith(('running_mean', 'running_var', 'num_batches_tracked'))), 'BN reestimate changed parameters')
            values = cached_diagnostic('D2/reestimate/' + name + '_' + recipe, source, shared.role('select600'), ('A_raw',) + shared.PRESSURE + ('R_mid',))
            summaries.extend({'name': name, 'BN_recipe': recipe, 'condition': condition, **metrics}
                             for condition, metrics in shared.condition_metrics(values).items())
            shared.save_checkpoint(shared.STATE / f'diagnostics/D2/reestimate/{name}_{recipe}/ordinary_BN_reestimated.pt',
                                   {'model': shared.previous.old.base.bridge.state_cpu(source), 'kind': 'raw', 'source_checkpoint_sha256': shared.digest(checkpoint), 'fit_ids': seen})
        release(source)
    shared.table(shared.STATE / 'diagnostics/D2/summary.csv', summaries)
    shared.save(marker, {'completed': True, 'training_updates': 0, 'test_selection': False})


def tta_temperature():
    marker = shared.STATE / 'diagnostics/D3/complete.json'
    if marker.exists():
        return
    summaries, temperatures = [], []
    cached = {}
    conditions = ('A_raw',) + shared.PRESSURE
    for name, evaluation_role in (('REF_B0', 'select600'), ('REF_M', 'select600'), ('REF_T_B0', 'target627'), ('REF_T_M', 'target627')):
        model, checkpoint = reference(name)
        raw = cached_diagnostic('D3/' + name + '/' + evaluation_role, model, shared.role(evaluation_role), conditions)
        flipped = cached_diagnostic('D3/' + name + '/' + evaluation_role, model, shared.role(evaluation_role), conditions, flipped=True)
        averaged = fuse(raw, flipped)
        cached[name] = {'raw': raw, 'TTA': averaged}
        for kind, values in (('raw', raw), ('TTA', averaged)):
            summaries.extend({'name': name, 'kind': kind, 'role': evaluation_role, 'condition': condition, **metrics}
                             for condition, metrics in shared.condition_metrics(values).items())
        fitted = cached_diagnostic('D3/' + name + '/cal_fit300', model, shared.role('cal_fit300'), conditions)
        logits = np.array([row['logit'] for row in fitted])
        labels = np.array([row['label'] for row in fitted])
        objective = lambda log_temperature: np.mean(np.logaddexp(0, logits / math.exp(log_temperature)) - labels * logits / math.exp(log_temperature))
        temperature = float(math.exp(minimize_scalar(objective, bounds=(math.log(.1), math.log(10)), method='bounded').x))
        for role in ('cal_check300', evaluation_role):
            values = cached_diagnostic('D3/' + name + '/' + role, model, shared.role(role), conditions)
            calibrated = [{**row, 'logit': row['logit'] / temperature, 'probability': float(expit(row['logit'] / temperature))} for row in values]
            temperatures.extend({'name': name, 'temperature': temperature, 'role': role, 'condition': condition, **metrics}
                                for condition, metrics in shared.condition_metrics(calibrated).items())
        cached[name]['temperature'] = temperature
        release(model)
    for pair, role in ((('REF_B0', 'REF_M'), 'select600'), (('REF_T_B0', 'REF_T_M'), 'target627')):
        for kind in ('raw', 'TTA', 'temperature'):
            inputs = []
            for name in pair:
                if kind == 'temperature':
                    inputs.append([{**row, 'logit': row['logit'] / cached[name]['temperature'], 'probability': float(expit(row['logit'] / cached[name]['temperature']))} for row in cached[name]['raw']])
                else:
                    inputs.append(cached[name][kind])
            combined = fuse(*inputs)
            summaries.extend({'name': '+'.join(pair), 'kind': kind, 'role': role, 'condition': condition, **metrics}
                             for condition, metrics in shared.condition_metrics(combined).items())
            shared.table(shared.STATE / f'diagnostics/D3/fusion_{role}_{kind}.csv', combined)
    shared.table(shared.STATE / 'diagnostics/D3/summary.csv', summaries)
    shared.table(shared.STATE / 'diagnostics/D3/temperature_diagnostic.csv', temperatures)
    shared.save(marker, {'completed': True, 'training_updates': 0, 'temperature_deployed_to_test': False, 'temperature_bounds': [.1, 10], 'bounds_preregistered_before_fit': True})


def diagnose():
    from representation_v18.prepare import prepare
    prepare()
    shared.setup()
    for function in (identity_check, scale_probe, bn_probe, tta_temperature):
        shared.status('diagnostics', step=function.__name__)
        function()
        shared.event('diagnostic_completed', step=function.__name__)
    shared.save(shared.STATE / 'diagnostics/complete.json', {'completed': True, 'at': shared.timestamp(), 'formal_updates': 0})

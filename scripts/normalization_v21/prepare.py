from collections import Counter
import gc
import hashlib
import json
import shutil

import numpy as np
import torch
from torch import nn

from normalization_v21 import common as shared
from normalization_v21.data import Sampler, TrainingImages, EvaluationImages, collate, loader, normalized
from normalization_v21.models import model_for, SplitNorm
from normalization_v21.training import train_step

def prepare_roles():
    shared.base.verify()
    shared.freeze(shared.STATE / 'execution_plan.json', shared.load(shared.QUEUE))
    for source in (shared.base.STATE / 'roles').glob('*.csv'):
        destination = shared.STATE / 'roles' / source.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copyfile(source, destination)
        shared.require(shared.digest(source) == shared.digest(destination), 'Role identity changed')
    for fold in ('F1024', 'F128'):
        fit = shared.role('fit_' + fold)
        holdout = shared.role('holdout_' + fold + '_854')
        shared.require(len(fit) == 5946 and not {row['group_id'] for row in fit} & {row['group_id'] for row in holdout}, 'Proxy fold leakage')
        members = shared.role('holdout_' + fold + '_600')
        probe = []
        for label in (0, 1):
            selected = sorted((row for row in members if int(row['label']) == label), key=lambda row: hashlib.sha256(('V21-probe-21017|' + row['image_id']).encode()).hexdigest())
            probe.extend(selected[:128])
        shared.table(shared.STATE / 'roles' / ('probe_' + fold + '_256.csv'), probe)

def engineering():
    destination = shared.STATE / 'checks/engineering.json'
    if destination.exists():
        shared.require(shared.load(destination)['passed'], 'Prior engineering failure')
        return
    records = []
    for route in ('SN', 'GNE', 'GNR'):
        config = shared.configuration(route + '_F128_s17')
        shared.setup(17)
        original = model_for(shared.configuration('GN_F128_s17'))
        shared.setup(17)
        model = model_for(config)
        parameters = dict(original.named_parameters())
        checked = 0
        for name, value in model.named_parameters():
            if name in parameters:
                shared.require(torch.equal(value, parameters[name]), 'Common initialization differs: ' + name)
                checked += 1
        count = sum(value.numel() for value in model.parameters())
        shared.require(count == (126289 if route == 'SN' else 126330), 'Parameter budget changed')
        shared.require(sum(isinstance(module, SplitNorm) for module in model.modules()) == (12 if route == 'SN' else 0), 'Split replacement count')
        members = shared.role(config['fit_role'])
        sampler = Sampler(members, config)
        dataset = TrainingImages(members, config)
        batch = collate([dataset[key] for key in next(iter(sampler))])
        model = model.cuda()
        original = original.cuda().eval()
        images = normalized(torch.stack(batch['images'][:8]).cuda())
        model.eval()
        with torch.inference_mode():
            together = model(images)
            separate = torch.cat([model(image[None]) for image in images])
            shared.require(torch.allclose(together, separate, atol=3e-5, rtol=2e-5), 'Inference batch-size sensitivity')
            if route != 'SN':
                shared.require(torch.equal(together, original(images)), 'Zero-head GN initialization mismatch')
                for scale in (0., 1e-20, 1.):
                    output = model.describe(torch.full_like(images[:1], scale))
                    shared.require(bool(torch.isfinite(output['energy']).all()), 'Energy is nonfinite')
        initial, rng = shared.state_cpu(model), shared.snapshot_rng()
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        result = train_step(model, optimizer, batch, 1, config)
        expected = shared.state_cpu(model)
        model.load_state_dict(initial)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        shared.restore_rng(rng)
        train_step(model, optimizer, batch, 1, config)
        shared.require(all(torch.equal(value.cpu(), expected[name]) for name, value in model.state_dict().items()), 'Exact step replay failed')
        path = shared.STATE / 'checks' / (route + '_resume.pt')
        shared.save_checkpoint(path, {'model': shared.state_cpu(model), 'optimizer': optimizer.state_dict(), 'rng': shared.snapshot_rng()})
        train_step(model, optimizer, batch, 2, config)
        after = shared.state_cpu(model)
        energy_gradient = None
        if route != 'SN':
            energy_gradient = float(model.energy_head[0].weight.grad.abs().max())
            shared.require(energy_gradient > 0 and np.isfinite(energy_gradient), 'Energy hidden layer gradient missing after zero-head update')
        saved = torch.load(path, map_location='cpu', weights_only=False)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        shared.restore_rng(saved['rng'])
        train_step(model, optimizer, batch, 2, config)
        shared.require(all(torch.equal(value.cpu(), after[name]) for name, value in model.state_dict().items()), 'Serialized optimizer continuation failed')
        model.eval()
        with torch.inference_mode():
            description = model.describe(images)
        activation = {key: np.quantile(description[key].float().cpu().numpy(), [0., .25, .5, .75, 1.]).tolist() for key in ('energy', 'energy_pre', 'energy_hidden') if key in description}
        records.append({'route': route, 'parameters': count, 'common_initialization_tensors': checked, 'exact_replay': True, 'batch_eval_max_error': float((together - separate).abs().max()), 'energy_first_layer_gradient_step2': energy_gradient, 'activation_quantiles': activation, 'loss': result['loss']})
        shared.event('engineering_passed', **records[-1])
        del model, original, optimizer, batch, dataset, saved, expected, after, initial
        gc.collect()
        torch.cuda.empty_cache()
    shared.save(destination, {'passed': True, 'records': records, 'discarded_engineering_updates': 12, 'formal_updates': 0})

def mechanism():
    marker = shared.STATE / 'checks/mechanism_complete.json'
    if marker.exists():
        return
    energy_rows = []
    for role in ('select600', 'probe_F1024_256', 'probe_F128_256'):
        members = shared.role(role)
        metadata = {row['image_id']: row for row in members}
        config = shared.configuration('GN_F0_s17')
        operator = model_for(config).lpd.cuda().eval()
        with torch.inference_mode():
            for batch in loader(EvaluationImages(members, ('A_raw', 'U6', 'R_pre'))):
                images = normalized(torch.stack(batch['images']).cuda())
                residual = images - operator(images)
                mean = residual.mean((-2, -1)).cpu().numpy()
                rms = residual.square().mean((-2, -1)).sqrt().cpu().numpy()
                std = residual.std((-2, -1), correction=0).cpu().numpy()
                for index, identity in enumerate(batch['image_ids']):
                    row = {'role': role, 'image_id': identity, 'label': int(batch['labels'][index]), 'condition': batch['condition'][index], 'historical_size': metadata[identity]['historical_size']}
                    for channel in range(3):
                        row.update({kind + '_' + str(channel): float(values[index, channel]) for kind, values in (('mean', mean), ('RMS', rms), ('std', std))})
                    energy_rows.append(row)
        shared.status('mechanism_energy', role=role, rows=len(energy_rows))
        del operator
    shared.table(shared.STATE / 'diagnostics/mechanism_probe.csv', energy_rows)
    from normalization_v21.analysis import reference
    observations, summaries = [], []
    for fold in ('F1024', 'F128'):
        members = shared.role('probe_' + fold + '_256')
        for route in ('FS', 'GN'):
            for block in (35, 40):
                model, origin = reference(route + '_' + fold, block)
                reference_features = {}
                for gain in (1., .25, .5, 2., 4.):
                    records, activations = [], []
                    with torch.inference_mode():
                        for batch in loader(EvaluationImages(members, ('A_raw',))):
                            images = normalized(torch.stack(batch['images']).cuda())
                            residual = (images - model.lpd(images)) * gain
                            before = model.cbr1[0](residual)
                            after = model.cbr1[1](before)
                            pre_energy = before.square().mean((1, 2, 3)).sqrt()
                            post_energy = after.square().mean((1, 2, 3)).sqrt()
                            zero = (after <= 0).float().mean((1, 2, 3))
                            features = model.feature(model.cbr2(model.cbr1[2](after)))
                            pooled = model.avg_pool(features).flatten(1)
                            scores = model.logit(pooled).flatten()
                            if gain == 1.:
                                shared.require(torch.allclose(scores, model(images), atol=1e-5, rtol=1e-5), 'Gain1 replay mismatch')
                            for index, identity in enumerate(batch['image_ids']):
                                if gain == 1.:
                                    reference_features[identity] = pooled[index].clone()
                                cosine = torch.nn.functional.cosine_similarity(pooled[index], reference_features[identity], dim=0)
                                row = {'name': route + '_' + fold, 'block': block, 'gain': gain, 'image_id': identity, 'label': int(batch['labels'][index]), 'condition': 'gain_probe', 'logit': float(scores[index]), 'prediction': int(scores[index] >= 0), 'pre_norm_RMS': float(pre_energy[index]), 'post_norm_RMS': float(post_energy[index]), 'ReLU_zero_fraction': float(zero[index]), 'GAP_cosine_gain1': float(cosine)}
                                records.append(row)
                    observations.extend(records)
                    summaries.append({'name': route + '_' + fold, 'block': block, 'gain': gain, **shared.metrics(records), **{key: float(np.mean([row[key] for row in records])) for key in ('pre_norm_RMS', 'post_norm_RMS', 'ReLU_zero_fraction', 'GAP_cosine_gain1')}})
                    shared.table(shared.STATE / 'diagnostics/gain_response.csv', summaries)
                    shared.status('mechanism_gain', name=route + '_' + fold, block=block, gain=gain)
                del model
                gc.collect()
                torch.cuda.empty_cache()
    shared.table(shared.STATE / 'diagnostics/gain_predictions.csv', observations)
    shared.save(marker, {'completed': True, 'test_used': False, 'gain_is_diagnostic_not_augmentation': True, 'gain1_replay_passed': True})

def preflight():
    prepare_roles()
    shared.setup(17)
    engineering()
    shared.freeze_contract()
    shared.save(shared.STATE / 'checks/preflight.json', {'passed': True, 'at': shared.timestamp(), 'ordinary_only': True})
    mechanism()
    shared.event('preflight_complete')

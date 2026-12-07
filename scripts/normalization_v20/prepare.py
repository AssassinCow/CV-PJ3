from collections import Counter
import copy
import gc
import json
import sys
import time

import numpy as np
import torch
from torch import nn

from normalization_v20 import common as shared
from normalization_v20.data import Sampler, TrainingImages, collate, clear, normalized, panel
from normalization_v20.models import model_for
from normalization_v20.training import train_step

def prepare_roles():
    shared.old.verify()
    shared.freeze(shared.STATE / 'execution_plan.json', shared.load(shared.QUEUE))
    for origin in (shared.old.STATE / 'roles').glob('*.csv'):
        destination = shared.STATE / 'roles' / origin.name
        shared.table(destination, shared.read_rows(origin))
        shared.require(shared.digest(origin) == shared.digest(destination), 'Role serialization changed: ' + origin.name)
    for fold in ('F1024', 'F128'):
        train = shared.role('fit_' + fold)
        holdout = shared.role('holdout_' + fold + '_854')
        shared.require(len(train) == 5946 and len(holdout) == 854, 'Fold size mismatch')
        shared.require(not {row['group_id'] for row in train} & {row['group_id'] for row in holdout}, 'Fold group leakage')
    shared.save(shared.STATE / 'checks/roles.json', {'passed': True, 'source': str(shared.old.STATE / 'roles'),
                'row_order_preserved': True, 'proxy_folds_already_explored': True})

def engineering():
    destination = shared.STATE / 'checks/engineering.json'
    if destination.exists():
        return
    records = []
    for name in ('AE_F128_s17', 'GN_F0_s17', 'GN_F1024_s17', 'GN_F128_s17'):
        config = shared.configuration(name)
        shared.setup(17)
        bn = model_for({**config, 'normalization': 'shared'})
        shared.setup(17)
        model = model_for(config)
        original = dict(bn.named_parameters())
        checked = 0
        for key, value in model.named_parameters():
            if key in original and not ('.native.' in key or '.encoded.' in key):
                shared.require(torch.equal(value, original[key]), 'Non-BN initialization changed: ' + key)
                checked += 1
        if config['normalization'] == 'group':
            shared.require(sum(isinstance(module, nn.GroupNorm) for module in model.modules()) == 12, 'GN replacement count')
            shared.require(not any(isinstance(module, nn.BatchNorm2d) for module in model.modules()), 'Residual BatchNorm in GN')
        else:
            shared.require(sum(isinstance(module, nn.BatchNorm2d) for module in model.modules()) == 24, 'AuxBN count')
        members = shared.role(config['fit_role'])
        sampler = Sampler(members, config)
        keys = next(iter(sampler))
        dataset = TrainingImages(members, config)
        batch = collate([dataset[key] for key in keys])
        model = model.cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        initial = shared.state_cpu(model)
        rng = shared.snapshot_rng()
        result = train_step(model, optimizer, batch, 1, config)
        first = shared.state_cpu(model)
        model.load_state_dict(initial, strict=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        shared.restore_rng(rng)
        replay = train_step(model, optimizer, batch, 1, config)
        shared.require(all(torch.equal(first[key], value.cpu()) for key, value in model.state_dict().items()), 'Exact optimizer/RNG replay failed')
        shared.require(result['backward_calls'] == 4 and result['weight'] == 0., 'V20 update math changed')
        resume_path = shared.STATE / 'checks' / (name + '_resume_probe.pt')
        shared.save_checkpoint(resume_path, {'model': shared.state_cpu(model), 'optimizer': optimizer.state_dict(), 'rng': shared.snapshot_rng()})
        continued = train_step(model, optimizer, batch, 2, config)
        expected_state = shared.state_cpu(model)
        restored = torch.load(resume_path, map_location='cpu', weights_only=False)
        model.load_state_dict(restored['model'], strict=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        optimizer.load_state_dict(restored['optimizer'])
        shared.restore_rng(restored['rng'])
        repeated = train_step(model, optimizer, batch, 2, config)
        shared.require(all(torch.equal(expected_state[key], value.cpu()) for key, value in model.state_dict().items()), 'Serialized full-state continuation failed')
        model.eval()
        if config['normalization'] == 'auxiliary':
            buffers = {key: value.clone() for key, value in model.named_buffers() if '.native.' in key}
            with torch.inference_mode():
                model(normalized(torch.stack(batch['images'][:8]).cuda()), branch='encoded')
            shared.require(all(torch.equal(value, dict(model.named_buffers())[key]) for key, value in buffers.items()), 'Encoded eval polluted native buffers')
        records.append({'name': name, 'parameters': sum(value.numel() for value in model.parameters()),
                        'common_initialization_tensors': checked, 'exact_step_replay': True,
                        'loss': result['loss'], 'gradient': result['gradient'], 'test_used': False})
        shared.event('engineering_preflight_passed', **records[-1])
        del bn, model, optimizer, batch, dataset, first, initial
        gc.collect()
        torch.cuda.empty_cache()
    shared.save(destination, {'passed': True, 'records': records, 'discarded_preflight_updates': 16, 'formal_updates': 0})

def calibration_preflight():
    from normalization_v20.calibration import Moments
    random = torch.Generator().manual_seed(20017)
    sample = torch.randn(7, 3, 5, 5, generator=random, dtype=torch.float64)
    sample[3:] += 2.
    moments = Moments()
    moments.add(sample[:3], .375)
    moments.add(sample[3:], .625)
    weights = torch.tensor([.375] * 3 + [.625] * 4, dtype=torch.float64)[:, None, None, None]
    count = weights.sum() * 25
    exact_mean = (sample * weights).sum((0, 2, 3)) / count
    exact_var = ((sample - exact_mean[None, :, None, None]).square() * weights).sum((0, 2, 3)) / count
    shared.require(torch.allclose(moments.mean, exact_mean, atol=1e-12, rtol=1e-12), 'Weighted mean direct-concatenation test failed')
    shared.require(torch.allclose(moments.m2 / moments.count, exact_var, atol=1e-12, rtol=1e-12), 'Weighted between-batch variance test failed')
    shared.save(shared.STATE / 'checks/Welford_direct.json', {'passed': True, 'FP64_atol': 1e-12, 'unequal_batch_sizes_and_weights': True})
    from normalization_v20.analysis import reference
    from normalization_v20.calibration import recalibrate, batches, from_residual, manifest
    path = shared.STATE / 'checks/calibration.json'
    if path.exists():
        shared.require(shared.load(path)['passed'], 'Calibration preflight previously failed')
        return
    shared.freeze(shared.STATE / 'checks/calibration_tolerances.json',
                  {'moments_atol': .0005, 'moments_rtol': .0002, 'logits_atol': .003, 'logits_rtol': .0005,
                   'training_only_256': True, 'fixed_before_full_calibration': True})
    members = shared.role('diagnostic256')
    original, unused = reference('FS_F0', 40)
    grouped, sequential, changed_batch = [copy.deepcopy(original) for item in range(3)]
    reports = []
    for model, batch_size, reference_mode, reverse in ((grouped, 8, False, False), (sequential, 8, True, False), (changed_batch, 16, False, True)):
        reports.append(recalibrate(model, members, 'R_M', batch_size, reference_mode, reverse,
                                   {'name': 'preflight', 'batch_size': batch_size, 'reference': reference_mode}))
    differences = []
    reference_state = grouped.state_dict()
    for other in (sequential, changed_batch):
        maximum = 0.
        for key, value in other.state_dict().items():
            if key.endswith(('running_mean', 'running_var')):
                maximum = max(maximum, float((value - reference_state[key]).abs().max()))
                shared.require(torch.allclose(value, reference_state[key], atol=.0005, rtol=.0002), 'Calibration moment tolerance exceeded: ' + key)
        with torch.inference_mode():
            values, unused = next(iter(batches(members[:16], 'R_E', 8)))
            expected, actual = from_residual(grouped, values), from_residual(other, values)
        shared.require(torch.allclose(expected, actual, atol=.003, rtol=.0005), 'Calibration logit tolerance exceeded')
        differences.append({'maximum_moment_absolute_error': maximum, 'maximum_logit_error': float((expected - actual).abs().max()),
                            'threshold_disagreements': int(((expected >= 0) != (actual >= 0)).sum())})
    shared.save(path, {'passed': True, 'reports': reports, 'differences': differences, 'training_images_only': True})
    shared.event('calibration_preflight_passed', differences=differences)
    del original, grouped, sequential, changed_batch
    gc.collect()
    torch.cuda.empty_cache()

def freeze_contract():
    sources = dict(shared.old.load(shared.old.STATE / 'training_contract.json')['source_hashes'])
    for path in (shared.ROOT / 'scripts/normalization_v20').glob('*.py'):
        sources[str(path.relative_to(shared.ROOT))] = shared.digest(path)
    path = shared.STATE / 'training_contract.json'
    prior = shared.load(path) if path.exists() else None
    value = {
        'version': 'V20-plan-2', 'source_hashes': sources,
        'role_hashes': {str(path.relative_to(shared.ROOT)): shared.digest(path) for path in (shared.STATE / 'roles').glob('*.csv') if path.stem != 'test1000'},
        'plan_sha256': shared.digest(shared.PLAN), 'queue_sha256': shared.digest(shared.QUEUE),
        'ordinary_only': True, 'max_runs': 6, 'max_updates': 42000,
        'selection_test_used': False, 'conditional_seed_fold': 'F128', 'at': prior['at'] if prior else shared.timestamp()}
    if prior and prior != value:
        budget = shared.STATE / 'budget.json'
        shared.require(not budget.exists() or not shared.load(budget)['attempts'], 'Formal training contract cannot be amended after training starts')
        shared.freeze(shared.STATE / 'checks/contract_history' / (shared.digest(path) + '.json'), prior)
        shared.save(path, value)
        shared.event('pretraining_contract_amended', reason='preflight implementation repair; no formal updates')
    else:
        shared.freeze(path, value)

def preflight():
    prepare_roles()
    shared.setup(17)
    engineering()
    from normalization_v20.calibration import build_cache
    build_cache()
    calibration_preflight()
    freeze_contract()
    shared.save(shared.STATE / 'checks/preflight.json', {'passed': True, 'at': shared.timestamp()})
    shared.event('preflight_complete')


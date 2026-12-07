from collections import Counter
import copy
import gc
import hashlib
import json
import math
import sys
import time

import numpy as np
from PIL import features
import torch
from torch.nn import functional

from representation_v18.diagnostics import reference
from robust_single_v19 import common as shared
from robust_single_v19.data import Sampler, TrainingImages, collate, normalized, process
from robust_single_v19.models import BranchBatchNorm, Detector, alignment_loss, model_for
from robust_single_v19.training import train_step


def ordered(members, salt):
    return sorted(members, key=lambda row: hashlib.sha256((salt + '|' + row['image_id']).encode()).hexdigest())


def prepare_roles():
    shared.previous.verify()
    for name in ('fit6800', 'dev1200', 'select600', 'cal600', 'target627'):
        shared.table(shared.STATE / 'roles' / (name + '.csv'), shared.previous.role(name))
    fit = shared.role('fit6800')
    historical_fit = shared.previous.role('fit5946')
    historical_ids = {row['image_id'] for row in historical_fit}
    real = [row for row in fit if row['label'] == '0' and row['image_id'] not in historical_ids]
    shared.require(len(real) == 427, 'Real holdout count changed')
    real_main = ordered(real, 'V19-F1024-main')[:300]
    audits = []
    for fold, size in (('F1024', '1024x1024'), ('F128', '128x128')):
        generated = [row for row in fit if row['label'] == '1' and row['historical_size'] == size]
        excluded = real + generated
        excluded_ids = {row['image_id'] for row in excluded}
        training = historical_fit if fold == 'F1024' else [row for row in fit if row['image_id'] not in excluded_ids]
        main = real_main + ordered(generated, 'V19-' + fold + '-main')[:300]
        shared.require(len(generated) == 427 and len(training) == 5946 and len(main) == 600, 'Fold size changed')
        shared.require(Counter(row['label'] for row in training) == {'0': 2973, '1': 2973}, 'Fold class imbalance')
        shared.require(not {row['group_id'] for row in training} & {row['group_id'] for row in excluded}, 'Fold group leakage')
        shared.require(not {row['image_id'] for row in training} & {row['image_id'] for row in shared.role('dev1200')}, 'Dev leakage')
        shared.table(shared.STATE / 'roles' / ('fit_' + fold + '.csv'), training)
        shared.table(shared.STATE / 'roles' / ('holdout_' + fold + '_600.csv'), main)
        shared.table(shared.STATE / 'roles' / ('holdout_' + fold + '_854.csv'), excluded)
        audits.append({'fold': fold, 'fit': 5946, 'main': 600, 'complete': 854, 'classes_main': [300, 300]})
    common_ids = {row['image_id'] for row in shared.role('fit_F1024')} & {row['image_id'] for row in shared.role('fit_F128')}
    diagnosis = []
    for label in ('0', '1'):
        diagnosis.extend(ordered([row for row in fit if row['label'] == label and row['image_id'] in common_ids], 'V19-scale-diagnostic')[:128])
    shared.table(shared.STATE / 'roles/diagnostic256.csv', diagnosis)
    shared.require(len({row['group_id'] for row in fit + shared.role('dev1200')}) == 8000, 'Unexpected duplicate ownership')
    shared.save(shared.STATE / 'checks/roles.json', {'passed': True, 'folds': audits,
                'diagnostic_training_intersection_images': 256, 'F1024_original_order_preserved': True})


def gradient_vector(values, parameters):
    gradients = torch.autograd.grad(values, parameters, retain_graph=True, allow_unused=True)
    return torch.cat([gradient.float().flatten() for gradient in gradients if gradient is not None])


def scale_preflight():
    destination = shared.STATE / 'checks/preflight_scale.json'
    if destination.exists():
        shared.require(shared.load(destination)['passed'], 'Invalid scale check')
        return
    shared.setup(17)
    members = shared.role('diagnostic256')
    config = shared.configuration('P10_s17')
    keys = next(iter(Sampler(members, config)))
    dataset = TrainingImages(members, config)
    batches = []
    for batch_index in range(8):
        selected = members[batch_index * 16:batch_index * 16 + 16] + members[128 + batch_index * 16:128 + batch_index * 16 + 16]
        local = TrainingImages(selected, config)
        local_keys = next(iter(Sampler(selected, config)))
        batches.append(collate([local[key] for key in local_keys]))
    observations = []
    for block in (10, 20, 30, 40):
        shared.status('scale_preflight', checkpoint_block=block)
        model = Detector(config).cuda().eval()
        checkpoint = shared.ROOT / f'runs/V16_F_S_s17/checkpoints/raw/block{block:03d}.pt'
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=False)['model'], strict=True)
        parameters = [value for name, value in model.named_parameters() if not name.startswith('logit.')]
        before = shared.state_hash(model)
        for batch_index, batch in enumerate(batches):
            classification = 0.
            consistency = 0.
            accumulated_cls = None
            accumulated_sg = None
            order = [index for pair in zip(range(16), range(16, 32)) for index in pair]
            for offset in range(0, 32, 8):
                indices = order[offset:offset + 8]
                labels = batch['labels'][indices].cuda()
                native = model.describe(normalized(torch.stack([batch['native'][index] for index in indices]).cuda()))
                encoded = model.describe(normalized(torch.stack([batch['images'][index] for index in indices]).cuda()))
                loss_cls = (.375 * functional.binary_cross_entropy_with_logits(native['logits'], labels, reduction='sum')
                            + .625 * functional.binary_cross_entropy_with_logits(encoded['logits'], labels, reduction='sum')) / 32
                loss_sg = alignment_loss(native, encoded).sum() / 32
                first, second = gradient_vector(loss_cls, parameters), gradient_vector(loss_sg, parameters)
                accumulated_cls = first if accumulated_cls is None else accumulated_cls + first
                accumulated_sg = second if accumulated_sg is None else accumulated_sg + second
                classification += float(loss_cls.detach())
                consistency += float(loss_sg.detach())
                del native, encoded, first, second, loss_cls, loss_sg
            cls_norm, sg_norm = float(accumulated_cls.norm()), float(accumulated_sg.norm())
            shared.require(math.isfinite(cls_norm + sg_norm) and cls_norm > 1e-12, 'Invalid gradient scale')
            observations.append({'block': block, 'batch': batch_index, 'classification': classification,
                                 'consistency': consistency, 'classification_gradient': cls_norm,
                                 'consistency_gradient': sg_norm, 'unweighted_ratio': sg_norm / cls_norm,
                                 'gradient_cosine': float(functional.cosine_similarity(accumulated_cls[None], accumulated_sg[None]).item())})
            shared.event('scale_batch', **observations[-1])
        shared.require(shared.state_hash(model) == before, 'Scale diagnosis changed model')
        del model, accumulated_cls, accumulated_sg
        gc.collect()
        torch.cuda.empty_cache()
    ratios = np.array([row['unweighted_ratio'] for row in observations])
    shared.require(np.isfinite(ratios).all() and ratios.max() > 0, 'Zero consistency gradient')
    median = float(np.median(ratios))
    chosen = .2 if .1 <= .2 * median <= .5 else min((.05, .1, .2, .4), key=lambda weight: (abs(math.log(weight * median / .25)), weight))
    shared.save(destination, {'passed': True, 'selected_lambda': chosen, 'default_lambda': .2,
                'unweighted_ratio_median': median, 'weighted_ratio_median': chosen * median,
                'weighted_ratio_quantiles': np.quantile(chosen * ratios, [.1, .5, .9]).tolist(),
                'observations': observations, 'optimizer_steps': 0, 'training_images_only': True,
                'checkpoint_hashes': {str(block): shared.digest(shared.ROOT / f'runs/V16_F_S_s17/checkpoints/raw/block{block:03d}.pt') for block in (10, 20, 30, 40)}})
    shared.event('scale_preflight_complete', selected_lambda=chosen, weighted_ratio_median=chosen * median)


def numerical_preflight():
    from representation_v18.models import covariance_root
    shared.setup(17)
    outputs = []
    for rank in (0, 3, 32):
        values = torch.randn(2, 32, 10, 10, requires_grad=True)
        with torch.no_grad():
            values[:, rank:] = 0
        root = covariance_root(values)
        centered = values.double().flatten(2)
        centered = centered - centered.mean(2, keepdim=True)
        covariance = centered @ centered.transpose(1, 2) / (centered.shape[2] - 1)
        trace = covariance.diagonal(dim1=1, dim2=2).sum(1)
        covariance = covariance + (1e-4 * trace / 32)[:, None, None] * torch.eye(32)[None].double()
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        exact = (eigenvectors * eigenvalues.clamp_min(0).sqrt()[:, None]) @ eigenvectors.transpose(1, 2)
        root.square().sum().backward()
        shared.require(bool(torch.isfinite(values.grad).all()), 'Nonfinite covariance gradient')
        outputs.append({'rank': rank, 'relative_root_error': float((root.double() - exact).norm() / exact.norm().clamp_min(1e-12))})
    shared.save(shared.STATE / 'checks/statistical_numerics.json', {'passed': True, 'spectra': outputs, 'FP32_statistics': True})


def engineering_preflight():
    fit = shared.role('fit6800')
    base = shared.configuration('P00_s17')
    dataset = TrainingImages(fit, base)
    sampling = Sampler(fit, base)
    first_five = []
    for batch_index, keys in enumerate(sampling):
        first_five.extend((int(fit[key[0]]['label']), key[4], key[5]) for key in keys)
        if batch_index == 4:
            break
    for label in (0, 1):
        selected = [row for row in first_five if row[0] == label]
        shared.require(Counter(row[1] for row in selected) == {'JPEG95': 16, 'JPEG75': 64}, 'Paired quality quota')
        shared.require(Counter(row[2] for row in selected) == {'direct': 32, 'pre': 24, 'mid': 24}, 'Paired chain quota')
    checks = []
    for name in ('F1024_A_NM_s17', 'F1024_C_GAP32_s17', 'F1024_C_COV32_s17',
                 'H_MS_s17', 'H_MIX_s17', 'P00_s17', 'P10_s17', 'P01_s17', 'P11_s17', 'P_SYM_s17'):
        shared.status('engineering_preflight', name=name)
        shared.setup(17)
        config = shared.configuration(name)
        members = shared.role(config['fit_role'])
        keys = next(iter(Sampler(members, config)))
        dataset = TrainingImages(members, config)
        batch = collate([dataset[key] for key in keys])
        model = Detector(config).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        first = train_step(model, optimizer, batch, 1750, config)
        saved = {'model': shared.state_cpu(model), 'optimizer': copy.deepcopy(optimizer.state_dict()), 'rng': shared.snapshot_rng()}
        expected = train_step(model, optimizer, batch, 1751, config)
        expected_hash = shared.state_hash(model)
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        shared.restore_rng(saved['rng'])
        observed = train_step(model, optimizer, batch, 1751, config)
        shared.require(shared.state_hash(model) == expected_hash and torch.equal(expected['logits'], observed['logits']), 'Exact recovery failed: ' + name)
        shared.require(first['backward_calls'] == 4, 'Gradient accumulation changed')
        checks.append({'name': name, 'passed': True, 'exact_recovery': True,
                       'discarded_optimizer_updates': 3, 'first_loss': first['loss'],
                       'seconds': time.perf_counter() - started, 'peak_cuda_bytes': torch.cuda.max_memory_allocated(),
                       'parameters': sum(value.numel() for value in model.parameters()),
                       'view_forwards': first['view_forwards'], 'BN_momentum': config['BN_momentum']})
        shared.event('engineering_model_checked', **checks[-1])
        del model, optimizer, saved
        gc.collect()
        torch.cuda.empty_cache()
    shared.save(shared.STATE / 'checks/engineering.json', {'passed': True, 'models': checks,
                'discarded_optimizer_updates': 30, 'paired_quota_checked': True})


def prepare():
    proof = shared.STATE / 'checks/preflight.json'
    if proof.exists():
        shared.require(shared.load(proof)['passed'], 'Invalid V19 preflight')
        shared.verify()
        return
    shared.STATE.mkdir(parents=True, exist_ok=True)
    shared.status('preparing')
    plan = shared.load(shared.QUEUE)
    plan['execution_authorized'] = True
    plan['authorization'] = {'user_request': '实施实验', 'at': shared.timestamp()}
    plan['status'] = 'authorized_preflight'
    if not (shared.STATE / 'execution_plan.json').exists():
        shared.freeze(shared.STATE / 'execution_plan.json', plan)
    else:
        shared.require(shared.load(shared.STATE / 'execution_plan.json')['version'] == plan['version'], 'Execution plan version differs')
    prepare_roles()
    shared.require(features.check('webp'), 'Pillow WebP codec unavailable')
    numerical_preflight()
    scale_preflight()
    engineering_preflight()
    hashes = dict(shared.load(shared.previous.STATE / 'training_contract.json')['source_hashes'])
    paths = [shared.PLAN, shared.QUEUE, shared.STATE / 'execution_plan.json', shared.STATE / 'checks/preflight_scale.json']
    paths += sorted((shared.ROOT / 'scripts/robust_single_v19').glob('*.py'))
    paths += sorted((shared.STATE / 'roles').glob('*.csv'))
    hashes.update({str(path.relative_to(shared.ROOT)): shared.digest(path) for path in paths})
    shared.freeze(shared.STATE / 'training_contract.json', {'version': 'V19.1', 'source_hashes': hashes,
                  'ordinary_only': True, 'user_authorized': True, 'maximum_runs': 30,
                  'maximum_updates': 210000, 'at': shared.timestamp()})
    shared.save(proof, {'passed': True, 'discarded_preflight_updates': 30,
                'selected_lambda': shared.load(shared.STATE / 'checks/preflight_scale.json')['selected_lambda'],
                'EMA_states_created': 0, 'test_training': False, 'at': shared.timestamp()})
    shared.event('preflight_complete', ordinary_only=True, formal_updates=0)

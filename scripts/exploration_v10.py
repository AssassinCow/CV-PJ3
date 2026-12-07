import argparse
from collections import Counter
import copy
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
from PIL import Image
import torch
from torch.nn import functional
from torch.utils.data import Dataset

import exploration_v10_common as common
import exploration_v10_groups as grouping
from exploration_v10_models import model_for
import training_pool_v7 as parent
from exploration_v6_models import normalized
from evidence_v9_cache import processing


ROOT, STATE = common.ROOT, common.STATE
shared, bridge = parent.shared, parent.bridge


class EvaluationImages(Dataset):
    def __init__(self, requests):
        self.requests = requests
        common.require(requests and all(row['split'] in ('dev', 'audit') for row, condition in requests), 'Invalid V10 development role')
        self.indices = {row['image_id']: index for index, row in enumerate(common.load(bridge.current.STATE / 'train_metadata.json')['records'])}
        self.array = None

    def __len__(self):
        return len(self.requests)

    def __getitem__(self, index):
        row, condition = self.requests[index]
        if self.array is None:
            self.array = np.load(bridge.current.CACHE, mmap_mode='r')
        image = Image.fromarray(np.array(self.array[self.indices[row['image_id']]], copy=True))
        image = processing(image, condition)
        return {'images': parent.runtime.to_tensor(image).unsqueeze(0), 'label': int(row['label']),
                'image_id': row['image_id'], 'group_id': row['group_id'], 'condition': condition,
                'small_image': False, 'input_upsampled': False}


def forward(model, images):
    return (model(normalized(images), raw_images=images) if model.variant.startswith('X') else model(normalized(images))).flatten()


def predict(model, batches, microbatch=8):
    model.eval()
    rows = []
    with bridge.inference_settings(), torch.inference_mode():
        for batch in batches:
            images = batch['images'].cuda(non_blocking=True)
            logits = []
            for start in range(0, len(images), microbatch):
                model.context(batch['image_ids'][start:start + microbatch])
                logits.extend(forward(model, images[start:start + microbatch]).float().cpu().tolist())
            common.require(len(logits) == len(batch['image_ids']) and all(math.isfinite(value) for value in logits), 'Invalid V10 inference')
            for index, value in enumerate(logits):
                rows.append({'image_id': batch['image_ids'][index], 'label': int(batch['labels'][index]),
                             'condition': batch['conditions'][index], 'logit': value,
                             'probability': float(torch.sigmoid(torch.tensor(value, dtype=torch.float64))),
                             'prediction': int(value >= 0), 'view_count': 1,
                             'model_input_views': 2 if model.variant.startswith('X') else 1})
    return rows


def group_data():
    receipt = common.load(STATE / 'groups/verification.json')
    common.require(common.digest(STATE / 'groups/assignments.csv') == receipt['assignments_sha256'], 'Proxy assignments changed')
    rows = common.read_rows(STATE / 'groups/assignments.csv')
    mapping = {row['image_id']: row for row in rows}
    values = np.load(STATE / 'groups/normalization_and_centroids.npz')
    return mapping, values['counts'].astype(np.int64)


def alpha_for(step):
    return .5 * min(max((step + 1 - 875) / 875, 0), 1)


def update_q(probabilities, sums, counts, block, variant):
    if variant == 'G0' or not variant.startswith('G') or block < 5:
        return probabilities.copy()
    common.require(bool((counts > 0).all()), 'A group is absent from an entire175-update block')
    values = np.log(probabilities) + .1 * np.minimum(sums / counts, 4)
    values -= values.max(axis=1, keepdims=True)
    result = np.exp(values)
    result /= result.sum(axis=1, keepdims=True)
    result = .9 * result + .025
    common.require(np.isfinite(result).all() and np.allclose(result.sum(axis=1), 1), 'Invalid group robust weights')
    return result


def owners(batch, variant, mapping):
    key = 'sham_group' if variant == 'G2' else 'proxy_group'
    return np.asarray([int(mapping[identity][key]) for identity in batch['image_ids']], dtype=np.int64)


def train_step(model, optimizer, batch, rate, step, probabilities, counts, mapping, microbatch=8, use_amp=True):
    model.train()
    for group in optimizer.param_groups:
        group['lr'] = rate
    optimizer.zero_grad(set_to_none=True)
    labels_cpu = batch['labels'].numpy().astype(np.int64)
    groups = owners(batch, model.variant, mapping)
    alpha = alpha_for(step) if model.variant.startswith('G') else 0.
    weights = 3400 * probabilities[labels_cpu, groups] / counts[labels_cpu, groups] if model.variant.startswith('G') else np.ones(len(groups))
    coefficients = (1 - alpha) + alpha * weights
    images = batch['images'].cuda(non_blocking=True)
    labels = batch['labels'].cuda(non_blocking=True)
    coefficients_gpu = torch.as_tensor(coefficients, device='cuda', dtype=torch.float32)
    logits, losses = [], []
    total = 0.
    for start in range(0, len(labels), microbatch):
        model.context(batch['image_ids'][start:start + microbatch], step)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
            output = forward(model, images[start:start + microbatch])
            individual = functional.binary_cross_entropy_with_logits(output.float(), labels[start:start + microbatch], reduction='none')
            loss = (individual * coefficients_gpu[start:start + microbatch]).sum() / len(labels)
        common.require(bool(torch.isfinite(loss)), 'Nonfinite V10 training loss')
        loss.backward()
        total += float(loss.detach())
        logits.append(output.detach().float().cpu())
        losses.append(individual.detach().cpu())
    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
    optimizer.step()
    values = torch.cat(losses).numpy()
    return {'objective': total, 'gradient': float(gradient), 'logits': torch.cat(logits), 'individual_BCE': values,
            'proxy_groups': np.asarray([int(mapping[identity]['proxy_group']) for identity in batch['image_ids']]),
            'optimization_groups': groups, 'importance_weights': weights, 'coefficients': coefficients, 'alpha': alpha}


def sources():
    prior = common.load(parent.STATE / 'contract.json')['source_hashes']
    for name, expected in prior.items():
        common.require(common.digest(ROOT / name) == expected, 'Frozen parent changed: ' + name)
    files = [Path(__file__), ROOT / 'scripts/exploration_v10_models.py', ROOT / 'scripts/exploration_v10_common.py',
             ROOT / 'scripts/exploration_v10_groups.py', ROOT / 'scripts/evidence_v9_cache.py', common.PLAN,
             STATE / 'groups/assignments.csv', STATE / 'groups/normalization_and_centroids.npz']
    return {**prior, **common.source_hashes(files)}


def configuration(variant):
    contract = common.load(STATE / 'contract.json')
    common.require(contract['source_hashes'] == sources(), 'V10 frozen training sources changed')
    parent_config = common.load(parent.RUNS['B0'] / 'config.json')
    return {**parent_config, 'run_id': common.RUNS[variant].name, 'variant': variant,
            'model': 'NPR_GN32_cross_scale_relation' if variant.startswith('X') else 'NPR_GN32',
            'microbatch': contract['X_microbatch'] if variant.startswith('X') else 8,
            'source_and_dataset_hashes': contract['source_hashes'], 'group_weighting': variant if variant.startswith('G') else None,
            'model_input_views': 2 if variant.startswith('X') else 1,
            'selection_rule': 'raw_EMA_nativeBCE_plus_proxy_group_and_early_roles',
            'method_definition': str(common.PLAN.relative_to(ROOT)), 'processing_evaluation_epochs': list(common.PANEL_BLOCKS),
            'daily_processing_conditions': list(common.CONDITIONS), 'formal_updates': 7000,
            'pretrained': False, 'threshold': .5, 'initialization': 'random_seed17_no_checkpoint'}


def grouped_metrics(rows, mapping):
    result = []
    for label in (0, 1):
        for cluster in range(4):
            chosen = [row for row in rows if row['label'] == label and int(mapping[row['image_id']]['proxy_group']) == cluster]
            result.append({'label': label, 'proxy_group': cluster, 'images': len(chosen),
                           'class_recall': sum(row['prediction'] == label for row in chosen) / len(chosen) if chosen else None,
                           'BCE': shared.independent_metrics(chosen)['bce'] if chosen else None})
    valid = [row['class_recall'] for row in result if row['class_recall'] is not None]
    return {'groups': result, 'worst_group_recall': min(valid), 'macro_group_recall': float(np.mean(valid)),
            'missing_groups': sum(row['images'] == 0 for row in result)}


def accumulation_reference(variant, batch, mapping, counts):
    bridge.current.setup()
    model = model_for(variant).cuda().train()
    if variant.startswith('X'):
        with torch.no_grad():
            model.relation[-1].weight.fill_(.01)
    selected = [0, 16]
    images = batch['images'][selected].cuda()
    labels = batch['labels'][selected].cuda()
    identities = [batch['image_ids'][index] for index in selected]
    coefficients = []
    for index in selected:
        row = mapping[batch['image_ids'][index]]
        weight = 3400 * .25 / counts[int(row['label']), int(row['proxy_group'])]
        coefficients.append(.5 + .5 * weight if variant.startswith('G') else 1.)
    weights = torch.tensor(coefficients, device='cuda', dtype=torch.float32)
    references = None
    with bridge.inference_settings():
        for microbatch in (2, 1):
            model.zero_grad(set_to_none=True)
            for start in range(0, 2, microbatch):
                model.context(identities[start:start + microbatch], 1800)
                values = forward(model, images[start:start + microbatch])
                individual = functional.binary_cross_entropy_with_logits(values, labels[start:start + microbatch], reduction='none')
                (individual.mul(weights[start:start + microbatch]).sum() / 2).backward()
            observed = torch.cat([parameter.grad.flatten().cpu() for parameter in model.parameters() if parameter.grad is not None])
            if references is None:
                references = observed
            else:
                maximum = float((observed - references).abs().max())
                relative = float((observed - references).norm() / references.norm().clamp_min(1e-12))
                common.require(maximum < 1e-4 and relative < 2e-4, 'Per-original FP32 accumulated gradients differ')
    del model, images, observed, references
    torch.cuda.empty_cache()
    return {'variant': variant, 'batch_originals': 2, 'full_vs_microbatch': [2, 1], 'maximum_gradient_error': maximum,
            'relative_L2_gradient_error': relative, 'FP32_no_TF32': True, 'extra_optimizer_updates': 0}


def preflight():
    receipt = grouping.prepare()
    mapping, counts = group_data()
    training, development = common.roles()
    parent.bridge.current.setup()
    initial_parent = parent.Baseline()
    expected = common.load(parent.RUNS['B0'] / 'environment.json')['initial_weights_sha256']
    common.require(bridge.legacy.state_hash(initial_parent) == expected, 'B0 public initialization differs')
    initial_state = bridge.state_cpu(initial_parent)
    sampler = parent.StreamSampler(training)
    batches = shared.loader(parent.TrainingImages(training, 'G0'), sampler=sampler)
    batches.collate_fn = parent.collate
    iterator = iter(batches)
    first, second = next(iterator), next(iterator)
    common.require(Counter(first['labels'].tolist()) == {0.: 16, 1.: 16}, 'First batch class balance differs')
    common.require(Counter(first['condition']) == {'raw': 12, 'JPEG95': 4, 'JPEG75': 16}, 'First batch JPEG quota differs')
    checked = []
    x_microbatch = 8
    variants = common.VARIANTS if receipt['G_prerequisite_passed'] else tuple(value for value in common.VARIANTS if value.startswith('X'))
    x_initial_hash = None
    for variant in variants:
        parent.bridge.current.setup()
        model = model_for(variant).cuda()
        actual = model.state_dict()
        common.require(all(torch.equal(actual[name].cpu(), value) for name, value in initial_state.items()), 'Shared initial weights changed')
        initial_hash = bridge.legacy.state_hash(model)
        if variant.startswith('X'):
            if x_initial_hash is None:
                x_initial_hash = initial_hash
            common.require(initial_hash == x_initial_hash, 'Cross-scale matched initialization differs')
        with bridge.inference_settings(), torch.inference_mode():
            images = first['images'][:2].cuda()
            baseline = copy.deepcopy(initial_parent).cuda().eval()
            model.eval()
            model.context(first['image_ids'][:2])
            expected_output = baseline(normalized(images)).flatten()
            output = forward(model, images)
            difference = float((expected_output - output).abs().max())
            common.require(difference <= 1e-5, 'Zero relation initialization differs from high resolution path')
            repeated = forward(model, images)
            common.require(torch.equal(output, repeated), 'Fixed inference is not deterministic')
        del baseline, images, output, repeated
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        probabilities = np.full((2, 4), .25, dtype=np.float64)
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        try:
            first_result = train_step(model, optimizer, first, 3e-4, 1750, probabilities, counts, mapping,
                                      x_microbatch if variant.startswith('X') else 8)
        except torch.cuda.OutOfMemoryError:
            common.require(variant == 'X0' and x_microbatch == 8, 'Unexpected preflight OOM')
            common.event('preflight_resource_fallback', variant=variant, old_microbatch=8, new_microbatch=4)
            del model, optimizer
            gc.collect()
            torch.cuda.empty_cache()
            parent.bridge.current.setup()
            model = model_for(variant).cuda()
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
            x_microbatch = 4
            first_result = train_step(model, optimizer, first, 3e-4, 1750, probabilities, counts, mapping, 4)
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        sums = np.arange(8, dtype=np.float64).reshape(2, 4) + 1
        probabilities = update_q(probabilities, sums, np.ones((2, 4)), 5, variant)
        recovery = {'model': bridge.state_cpu(model), 'optimizer': copy.deepcopy(optimizer.state_dict()),
                    'rng': bridge.legacy.rng_state(), 'ema': bridge.state_cpu(ema), 'q': probabilities.copy(),
                    'loader_rng': batches.generator.get_state()}
        path = STATE / f'preflight/{variant}_recovery.pt'
        shared.checkpoint(path, recovery)
        second_result = train_step(model, optimizer, second, 3e-4, 1751, probabilities, counts, mapping,
                                  x_microbatch if variant.startswith('X') else 8)
        shared.update_ema(ema, model, 1752)
        after = bridge.legacy.state_hash(model)
        ema_after = bridge.legacy.state_hash(ema)
        content_gradient = None
        if variant.startswith('X'):
            content_gradient = float(model.projection.weight.grad.abs().sum())
            common.require(content_gradient > 0 and math.isfinite(content_gradient), 'Cross-scale projection has no gradient after relation opens')
        restored = torch.load(path, map_location='cpu', weights_only=False)
        model.load_state_dict(restored['model'])
        optimizer.load_state_dict(restored['optimizer'])
        ema.load_state_dict(restored['ema'])
        bridge.legacy.restore_rng(restored['rng'])
        probabilities = restored['q']
        replay = train_step(model, optimizer, second, 3e-4, 1751, probabilities, counts, mapping,
                            x_microbatch if variant.startswith('X') else 8)
        shared.update_ema(ema, model, 1752)
        common.require(after == bridge.legacy.state_hash(model) and ema_after == bridge.legacy.state_hash(ema)
                       and torch.equal(second_result['logits'], replay['logits']), 'Exact V10 disk recovery failed')
        common.require(all(first_parameter.data_ptr() != second_parameter.data_ptr() for first_parameter, second_parameter in zip(model.parameters(), ema.parameters())), 'EMA aliases raw parameters')
        checked.append({'variant': variant, 'passed': True, 'initial_weights_sha256': initial_hash,
                        'shared_initialization_sha256': expected, 'initial_output_max_error': difference,
                        'microbatch': x_microbatch if variant.startswith('X') else 8,
                        'parameters': sum(value.numel() for value in model.parameters()),
                        'first_loss': first_result['objective'], 'gradient': first_result['gradient'],
                        'projection_gradient_after_second_update': content_gradient,
                        'exact_model_optimizer_q_EMA_recovery': True, 'discarded_optimizer_updates': 3,
                        'three_update_seconds': time.monotonic() - started,
                        'peak_gpu_GiB': torch.cuda.max_memory_allocated() / 1024 ** 3})
        common.save(STATE / 'preflight/progress.json', {'checks': checked})
        common.event('preflight_variant_passed', variant=variant, microbatch=checked[-1]['microbatch'])
        del model, ema, optimizer, recovery, restored
        gc.collect()
        torch.cuda.empty_cache()
    for label in (0, 1):
        if receipt['G_prerequisite_passed']:
            probabilities = np.array([.1, .2, .3, .4])
            weights = 3400 * probabilities / counts[label]
            common.require(abs(np.dot(counts[label] / 3400, weights) - 1) < 1e-12, 'Importance expectation differs')
    blocks = torch.arange(16).reshape(1, 1, 4, 4).repeat_interleave(8, -2).repeat_interleave(8, -1).cuda().float()
    from exploration_v10_models import CrossScale
    orders = torch.arange(15, -1, -1, device='cuda').reshape(1, 16)
    rearranged = CrossScale.rearrange(blocks, orders)
    common.require(torch.equal(torch.sort(blocks.flatten()).values, torch.sort(rearranged.flatten()).values), 'Feature block coverage differs')
    common.require(torch.equal(CrossScale.rearrange(blocks, orders), CrossScale.rearrange(blocks.clone(), orders))
                   and not torch.equal(blocks, rearranged), 'Joint/misaligned permutation control failed')
    low = functional.avg_pool2d(torch.arange(512 * 512, dtype=torch.float32).reshape(1, 1, 512, 512).cuda(), 2, 2)
    common.require(float(low[0, 0, 0, 0]) == (0 + 1 + 512 + 513) / 4, 'Low-view pixel coordinate average differs')
    dev_loader = shared.loader(EvaluationImages([(row, 'raw') for row in development[:8]]), batch_size=8)
    saved = torch.load(parent.RUNS['B0'] / 'checkpoints/raw/epoch040.pt', map_location='cpu', weights_only=False)
    baseline = parent.Baseline().cuda().eval()
    baseline.load_state_dict(saved['model'])
    observed = predict(baseline, dev_loader)
    expected_rows = {row['image_id']: row for row in shared.numeric(common.read_rows(parent.RUNS['B0'] / 'dev/raw/epoch040.csv'))}
    error = max(abs(row['logit'] - expected_rows[row['image_id']]['logit']) for row in observed)
    common.require(error <= 1e-4, 'Frozen B0 FP32 input replay differs')
    accumulated = [accumulation_reference(value, first, mapping, counts) for value in (('G0', 'X1') if receipt['G_prerequisite_passed'] else ('X1',))]
    common.save(STATE / 'preflight/verification.json', {'passed': True, 'checks': checked, 'formal_weights_reinitialized': True,
                'discarded_optimizer_updates': 3 * len(checked), 'G_prerequisite_passed': receipt['G_prerequisite_passed'],
                'X_microbatch': x_microbatch, 'block_coverage_and_pixel_coordinates': True, 'B0_dev_FP32_max_error': error,
                'importance_weights_expectation': True, 'per_original_accumulation_reference': accumulated})
    common.freeze(STATE / 'contract.json', {'version': 'v10_execution_v1', 'seed': 17, 'core_variants': list(variants),
                  'formal_updates_each': 7000, 'monitor_seconds': 1200, 'X_microbatch': x_microbatch,
                  'source_hashes': sources(), 'threshold': .5, 'automatic_upload': False,
                  'conditional_additions_maximum': 3, 'known_best_competition_accuracy': .784})
    for name in sources():
        source = ROOT / name
        destination = STATE / 'source' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copyfile(source, destination)
    del baseline, saved, batches, iterator, dev_loader, initial_parent
    gc.collect()
    torch.cuda.empty_cache()
    common.event('preflight_completed', variants=list(variants), discarded_updates=3 * len(checked))


def train(variant, resume=False):
    target = common.RUNS[variant]
    if (target / 'result.json').exists():
        return
    config = configuration(variant)
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    common.require(resume or not (target / 'config.json').exists(), 'Existing V10 trajectory requires --resume')
    bridge.current.setup()
    model = model_for(variant).cuda()
    initial_hash = bridge.legacy.state_hash(model)
    expected = next(row for row in common.load(STATE / 'preflight/verification.json')['checks'] if row['variant'] == variant)
    common.require(initial_hash == expected['initial_weights_sha256'], 'Formal initialization differs')
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    training, development = common.roles()
    mapping, counts = group_data()
    probabilities = np.full((2, 4), .25, dtype=np.float64)
    sampler = parent.StreamSampler(training)
    train_loader = shared.loader(parent.TrainingImages(training, variant), sampler=sampler)
    train_loader.collate_fn = parent.collate
    from mechanism_v8 import subset
    panel = subset(development, 128)
    panel_ids = {row['image_id'] for row in panel}
    dev_loader = shared.loader(EvaluationImages([(row, 'raw') for row in development]))
    panel_loader = shared.loader(EvaluationImages([(row, condition) for condition in common.CONDITIONS[1:] for row in panel]))
    test_loader = shared.loader(parent.experiment.TestImages(common.read_rows(bridge.current.STATE / 'test_manifest.csv')))
    template = common.read_rows(common.DATA / 'sample_submission.csv')
    expected_orders = {int(row['epoch']): row['sample_order_sha256'] for row in common.read_rows(parent.STATE / 'planned_sampling.csv')}
    history = bridge.read_metrics(target / 'metrics.jsonl') if (target / 'metrics.jsonl').exists() else []
    start, step, offset = 0, 0, 0.
    if resume and (target / 'last.pt').exists():
        saved = torch.load(target / 'last.pt', map_location='cpu', weights_only=False)
        common.require(saved['configuration_sha256'] == config_hash, 'V10 resume configuration differs')
        model.load_state_dict(saved['model'])
        ema.load_state_dict(saved['ema'])
        optimizer.load_state_dict(saved['optimizer'])
        train_loader.generator.set_state(saved['loader_rng'])
        bridge.legacy.restore_rng(saved['rng'])
        probabilities = saved['q']
        start, step, offset = saved['epoch'], saved['global_step'], saved['wall_seconds']
        if len(history) == start - 1:
            common.append(target / 'metrics.jsonl', saved['record'])
            history.append(saved['record'])
        common.require(len(history) == start and step == 175 * start, 'V10 recovery counters differ')
        del saved
    else:
        common.require(not history, 'Metrics exist without a recoverable state')
        common.save(target / 'config.json', config)
        common.save(target / 'environment.json', {'python': sys.executable, 'torch': torch.__version__, 'GPU': torch.cuda.get_device_name(0),
                    'initial_weights_sha256': initial_hash, 'pretrained': False, 'configuration_sha256': config_hash})
    previous = {kind: shared.numeric(common.read_rows(target / f'test/{kind}/epoch{start:03d}.csv')) if start else None for kind in ('raw', 'ema')}
    summaries = [row for row in common.read_rows(target / 'test_epoch_distribution.csv') if int(row['epoch']) <= start] if (target / 'test_epoch_distribution.csv').exists() else []
    incumbent = shared.numeric(common.read_rows(ROOT / 'research/competition_feedback_20261129/B0_40_FR18_equal_probability/test_predictions.csv'))
    started = time.monotonic()
    common.event('training_started', variant=variant, start_block=start, updates=7000, microbatch=config['microbatch'])
    with parent.runtime.run_lock(target):
        for block_index in range(start, 40):
            block, block_started = block_index + 1, time.monotonic()
            sampler.epoch = block_index
            torch.cuda.reset_peak_memory_stats()
            total, total_bce, correct, images_seen, maximum_gradient = 0., 0., 0, 0, 0.
            exposure = []
            group_sums = np.zeros((2, 4), dtype=np.float64)
            group_seen = np.zeros((2, 4), dtype=np.int64)
            q_used = probabilities.copy()
            for batch_index, batch in enumerate(train_loader):
                rate = parent.experiment.rate_for(config, step)
                result = train_step(model, optimizer, batch, rate, step, probabilities, counts, mapping, config['microbatch'])
                step += 1
                shared.update_ema(ema, model, step)
                total += result['objective'] * len(batch['labels'])
                total_bce += float(result['individual_BCE'].sum())
                images_seen += len(batch['labels'])
                correct += int(((result['logits'] >= 0) == (batch['labels'] >= .5)).sum())
                maximum_gradient = max(maximum_gradient, result['gradient'])
                entries = parent.experiment.expose_rows(batch, block, batch_index + 1)
                for index, row in enumerate(entries):
                    label, cluster = int(row['label']), int(result['optimization_groups'][index])
                    group_sums[label, cluster] += result['individual_BCE'][index]
                    group_seen[label, cluster] += 1
                    row.update(global_step=step, data_epoch=batch['data_epoch'][index], data_epoch_batch=batch['data_epoch_batch'][index],
                               proxy_group=int(result['proxy_groups'][index]), optimization_group=cluster,
                               BCE=float(result['individual_BCE'][index]), importance_weight=float(result['importance_weights'][index]),
                               loss_coefficient=float(result['coefficients'][index]), alpha=result['alpha'],
                               permutation_context_step=step - 1 if variant in ('X2', 'X3') else None)
                exposure.extend(entries)
                if batch_index % 10 == 0:
                    common.status('training', variant=variant, evaluation_block=block, global_step=step,
                                  batch=batch_index + 1, latest_objective=result['objective'], latest_BCE=float(result['individual_BCE'].mean()), q=probabilities.tolist())
                if block == 1 and batch_index == 0:
                    common.save(target / 'first_batch_review.json', {'passed': True, 'objective': result['objective'], 'gradient': result['gradient'],
                                'classes': dict(Counter(batch['labels'].tolist())), 'JPEG': dict(Counter(batch['condition'])), 'alpha': result['alpha']})
                    common.event('first_batch_checked', variant=variant, loss=result['objective'], gradient=result['gradient'])
            common.require(images_seen == 5600 and step == 175 * block and sampler.fingerprint() == expected_orders[block], 'V10 parent exposure stream differs')
            common.table(target / f'exposure/epoch{block:03d}.csv', exposure)
            probabilities = update_q(probabilities, group_sums, group_seen, block, variant)
            common.save(target / f'groups/epoch{block:03d}.json', {'q_used': q_used.tolist(), 'q_next': probabilities.tolist(),
                        'optimization_group_BCE': (group_sums / np.maximum(group_seen, 1)).tolist(), 'group_exposures': group_seen.tolist(),
                        'weight_effective_sample_size': float(sum(row['loss_coefficient'] for row in exposure) ** 2 / sum(row['loss_coefficient'] ** 2 for row in exposure))})
            record = {'variant': variant, 'epoch': block, 'global_step': step, 'evaluation_unit': '175_update_block', 'at': common.timestamp(),
                      'train_images': images_seen, 'train_bce': total_bce / images_seen, 'train_objective': total / images_seen,
                      'train_accuracy': correct / images_seen, 'learning_rate': rate, 'gradient_norm_max': maximum_gradient,
                      'training_seconds': time.monotonic() - block_started, 'sample_order_sha256': sampler.fingerprint(),
                      'q_used': q_used.tolist(), 'q_next': probabilities.tolist(), 'EMA_active': block > 5, 'weights': {}}
            raw_test = None
            for kind, evaluated in (('raw', model), ('ema', ema)):
                payload = {'model': bridge.state_cpu(evaluated), 'kind': kind, 'epoch': block, 'global_step': step, 'config': config,
                           'configuration_sha256': config_hash, 'EMA_active': kind == 'ema' and block > 5}
                common.require(all(bool(torch.isfinite(value).all()) for value in payload['model'].values()), 'Nonfinite V10 checkpoint')
                path = target / f'checkpoints/{kind}/epoch{block:03d}.pt'
                shared.checkpoint(path, payload)
                checkpoint_hash, state_hash = common.digest(path), bridge.digest(payload['model'])
                common.status('development_evaluation', variant=variant, evaluation_block=block, kind=kind, global_step=step)
                if kind == 'ema' and block <= 5:
                    native, diagnostics, tests = raw_native, raw_diagnostics, raw_test
                else:
                    native = predict(evaluated, dev_loader)
                    processed = predict(evaluated, panel_loader) if block in common.PANEL_BLOCKS else []
                    diagnostics = [row for row in native if row['image_id'] in panel_ids] + processed
                    common.status('test_inference', variant=variant, evaluation_block=block, kind=kind, global_step=step)
                    tests = predict(evaluated, test_loader)
                common.require([row['image_id'] for row in native] == [row['image_id'] for row in development], 'Development identity differs')
                shared.check_test(tests, template)
                if kind == 'raw':
                    raw_native, raw_diagnostics, raw_test = native, diagnostics, tests
                for name, rows in (('dev', native), ('diagnostics', diagnostics), ('test', tests)):
                    common.table(target / f'{name}/{kind}/epoch{block:03d}.csv', rows)
                metric = shared.independent_metrics(native)
                conditions = {condition: shared.independent_metrics([row for row in diagnostics if row['condition'] == condition]) for condition in dict.fromkeys(row['condition'] for row in diagnostics)}
                groups = grouped_metrics(native, mapping)
                common.save(target / f'dev_groups/{kind}/epoch{block:03d}.json', groups)
                record['weights'][kind] = {'dev': metric, 'groups': groups, 'conditions': conditions,
                                           'boundary_bce': float(np.mean([conditions[condition]['bce'] for condition in common.CONDITIONS[1:]])) if block in common.PANEL_BLOCKS else None,
                                           'checkpoint_sha256': checkpoint_hash, 'model_state_sha256': state_hash}
                summary = shared.test_summary(variant, kind, block, tests, previous[kind], raw_test, incumbent)
                summary.update(global_step=step, dev_accuracy=metric['accuracy'], dev_bce=metric['bce'], dev_auc=metric['auc'],
                               dev_real_recall=metric['real_recall'], dev_AI_recall=metric['fake_recall'],
                               worst_group_recall=groups['worst_group_recall'], train_accuracy=record['train_accuracy'], train_bce=record['train_bce'])
                summaries.append(summary)
                previous[kind] = tests
                common.save(target / f'verification/{kind}/epoch{block:03d}.json', {'passed': True, 'kind': kind, 'epoch': block,
                            'checkpoint_sha256': checkpoint_hash, 'model_state_sha256': state_hash,
                            'configuration_sha256': config_hash, 'test_predictions_sha256': common.digest(target / f'test/{kind}/epoch{block:03d}.csv'),
                            'threshold': .5, 'test_labels_available': False})
            record.update(epoch_seconds=time.monotonic() - block_started, wall_seconds=offset + time.monotonic() - started,
                          peak_gpu_GiB=torch.cuda.max_memory_allocated() / 1024 ** 3)
            saved = {'model': bridge.state_cpu(model), 'ema': bridge.state_cpu(ema), 'optimizer': optimizer.state_dict(),
                     'q': probabilities, 'rng': bridge.legacy.rng_state(), 'loader_rng': train_loader.generator.get_state(),
                     'epoch': block, 'global_step': step, 'configuration_sha256': config_hash, 'wall_seconds': record['wall_seconds'], 'record': record}
            shared.checkpoint(target / 'last.pt', saved)
            common.append(target / 'metrics.jsonl', record)
            history.append(record)
            common.table(target / 'test_epoch_distribution.csv', summaries)
            shared.metrics_table(target, history)
            common.status('block_complete', variant=variant, evaluation_block=block, global_step=step,
                          raw_dev=record['weights']['raw']['dev'], EMA_dev=record['weights']['ema']['dev'],
                          raw_AI=summaries[-2]['predicted_AI'], EMA_AI=summaries[-1]['predicted_AI'],
                          elapsed_seconds=record['wall_seconds'], block_seconds=record['epoch_seconds'])
            common.event('block_complete', variant=variant, block=block, step=step, raw_accuracy=record['weights']['raw']['dev']['accuracy'],
                         EMA_accuracy=record['weights']['ema']['dev']['accuracy'], raw_AI=summaries[-2]['predicted_AI'], EMA_AI=summaries[-1]['predicted_AI'])
            if block == 1:
                common.save(target / 'first_epoch_review.json', {'passed': True, 'updates': 175, 'dev_images': 1200, 'test_images': 1000})
            del saved, payload
    common.save(target / 'result.json', {'completed': True, 'updates': step, 'evaluation_blocks': 40, 'training_pool': 6800,
                'original_exposures': 224000, 'competition_accuracy': None, 'elapsed_seconds': history[-1]['wall_seconds']})
    del model, ema, optimizer, train_loader, dev_loader, panel_loader, test_loader
    gc.collect()
    torch.cuda.empty_cache()
    common.event('training_completed', variant=variant, updates=step)


def queue(resume=False):
    contract = common.load(STATE / 'contract.json')
    for variant in contract['core_variants']:
        train(variant, resume)
        result = subprocess.run([sys.executable, '-u', 'scripts/exploration_v10_review.py', 'variant', '--variant', variant], cwd=ROOT)
        common.require(result.returncode == 0, 'V10 completed-variant review failed: ' + variant)
    result = subprocess.run([sys.executable, '-u', 'scripts/exploration_v10_review.py', 'finish'], cwd=ROOT)
    common.require(result.returncode == 0, 'V10 final review failed')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('prepare', 'queue', 'train'))
    parser.add_argument('--variant', choices=common.VARIANTS)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    stop, worker = common.start_monitor()
    try:
        if args.command == 'prepare':
            preflight()
        elif args.command == 'queue':
            queue(args.resume)
        else:
            common.require(args.variant, 'Missing variant')
            train(args.variant, args.resume)
    except BaseException as error:
        failure = {'at': common.timestamp(), 'pid': __import__('os').getpid(), 'error': repr(error), 'traceback': traceback.format_exc()}
        common.append(STATE / 'failures.jsonl', failure)
        common.save(STATE / 'failure_latest.json', failure)
        common.status('failed', error=repr(error))
        raise
    finally:
        stop.set()
        worker.join(timeout=2)


if __name__ == '__main__':
    main()

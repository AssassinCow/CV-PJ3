import argparse
from collections import Counter, defaultdict
import copy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import numpy as np
from PIL import Image
from scipy.stats import spearmanr
import torch
from torch import nn

import processing_bridge_v2 as bridge
import processing_bridge_v2_distribution as distribution
from processing_bridge_v2_review import independent_metrics
from audit_competition_update import DATA, read_csv, require, save_json, write_csv
from canonical95 import run_lock
from src.data import file_sha256, sample_rng, to_tensor
from src.models import build_model


STATE = ROOT / 'research/next_round_v3_20261126'
RUNS = {
    'GJ': 'NX3R1_GJ_nprGN32_native512_J0_micro8_s17',
    'SJ': 'NX3_SJ_nprBN_native512_scaleonly_s17',
    'LJ': 'NX3_LJ_nprBN_native512_J0_earlyLR_s17',
}
DAILY_CONDITIONS = bridge.history.BOUNDARIES


def folder(variant):
    return ROOT / 'runs' / RUNS[variant]


def status(phase, **values):
    save_json(STATE / 'status.json', {'phase': phase, 'at': bridge.timestamp(), 'pid': os.getpid(), **values})


def event(name, **values):
    value = {'event': name, 'at': bridge.timestamp(), **values}
    bridge.append_json(STATE / 'events.jsonl', value)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def effective_condition(variant, original):
    require(variant in RUNS and original in bridge.history.QUOTA, 'Unknown processing slot')
    if variant == 'SJ':
        return 'resize_half_restore' if 'resize' in original else 'raw'
    return bridge.effective_condition('J0', original)


class Images(bridge.BridgeImages):
    def __getitem__(self, key):
        index, epoch, batch_index, original = key
        condition = effective_condition(self.variant, original)
        image = bridge.history.history(self._image(index), condition)
        if sample_rng(17, epoch, index, 11).random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        require(image.size == (512, 512), 'Native geometry differs')
        row = self.rows[index]
        return {'images': to_tensor(image).unsqueeze(0), 'label': int(row['label']),
                'image_id': row['image_id'], 'group_id': row['group_id'], 'small_image': False,
                'input_upsampled': False, 'condition': condition, 'original_condition': original}


def replace_bn(module):
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            require(child.num_features % 32 == 0 and child.affine, 'Cannot replace BN with GN32')
            replacement = nn.GroupNorm(32, child.num_features, eps=child.eps, affine=True)
            with torch.no_grad():
                replacement.weight.copy_(child.weight)
                replacement.bias.copy_(child.bias)
            setattr(module, name, replacement)
            count += 1
        else:
            count += replace_bn(child)
    return count


def model_for(variant):
    model = build_model('npr')
    if variant == 'GJ':
        before = {name: value.detach().clone() for name, value in model.named_parameters()}
        rng_before = torch.get_rng_state().clone()
        require(replace_bn(model) == 24, 'Expected all24 BN replacements')
        require(torch.equal(rng_before, torch.get_rng_state()), 'GN construction consumed RNG')
        require(all(torch.equal(before[name], value) for name, value in model.named_parameters()),
                'GN replacement changed shared parameters')
        require(not any(isinstance(child, nn.BatchNorm2d) for child in model.modules()), 'BN remains in GJ')
    return model


def configuration(variant):
    base = bridge.load_json(bridge.directory('J0') / 'config.json')
    paths = [Path(__file__), STATE / 'contract.json', bridge.current.MANIFEST,
             ROOT / 'scripts/processing_bridge_v2.py', ROOT / 'scripts/processing_bridge_v2_distribution.py',
             ROOT / 'scripts/processing_bridge_v2_review.py', ROOT / 'scripts/history_control_v1.py',
             ROOT / 'scripts/full_image_v1.py', ROOT / 'scripts/updated_competition.py',
             bridge.history.STATE / 'panels.json']
    paths += sorted((ROOT / 'src').rglob('*.py'))
    return {**base, 'run_id': RUNS[variant], 'variant': variant, 'execution_stop_epoch': 40,
            'model': 'npr_gn32' if variant == 'GJ' else 'npr',
            'normalization': 'GroupNorm32' if variant == 'GJ' else 'BatchNorm2d',
            'microbatch': 8 if variant == 'GJ' else 32,
            'gradient_accumulation': 4 if variant == 'GJ' else 1,
            'history_mixture': dict(Counter(effective_condition(variant, slot) for slot in bridge.history.QUOTA)),
            'lr_multiplier_start_epoch': 6 if variant == 'LJ' else 31,
            'lr_multiplier': 0.25, 'schedule_horizon_epochs': 150,
            'daily_processing_conditions': list(DAILY_CONDITIONS),
            'processing_evaluation_epochs': list(bridge.EVALUATION_EPOCHS),
            'checkpoint_retention': 'all40_model_only_plus_one_full_last',
            'source_and_dataset_hashes': {str(path.relative_to(ROOT)): file_sha256(path) for path in paths}}


def rate_for(config, step):
    start = (config['lr_multiplier_start_epoch'] - 1) * 175
    return bridge.legacy.learning_rate(config, step, 26250, 875) * (0.25 if step >= start else 1.0)


def optimizer_for(model):
    return torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)


def train_step(model, optimizer, batch, rate, variant):
    if variant != 'GJ':
        return bridge.train_step(model, optimizer, batch, rate)
    model.train()
    for group in optimizer.param_groups:
        group['lr'] = rate
    optimizer.zero_grad(set_to_none=True)
    mean, std = bridge.normalization()
    labels = batch['labels'].cuda(non_blocking=True)
    images = batch['images'].cuda(non_blocking=True)
    all_logits, total_loss = [], 0.0
    for start in range(0, len(labels), 8):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model((images[start:start + 8] - mean) / std).flatten()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits.float(), labels[start:start + 8], reduction='sum') / len(labels)
        require(bool(torch.isfinite(loss)), 'Nonfinite GN loss')
        loss.backward()
        all_logits.append(logits.detach().float().cpu())
        total_loss += float(loss.detach())
    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
    optimizer.step()
    logits = torch.cat(all_logits)
    losses = torch.nn.functional.binary_cross_entropy_with_logits(logits, batch['labels'], reduction='none')
    return total_loss, float(gradient), logits, losses


def gn_accumulation_check(model):
    inputs = torch.linspace(-2, 2, 32 * 3 * 128 * 128, device='cuda').reshape(32, 3, 128, 128)
    labels = torch.tensor([0.0, 1.0] * 16, device='cuda')
    model.train()
    with bridge.inference_settings():
        model.zero_grad(set_to_none=True)
        full_logits = model(inputs).flatten()
        full_loss = torch.nn.functional.binary_cross_entropy_with_logits(full_logits, labels)
        full_loss.backward()
        gradients = {name: parameter.grad.detach().clone() for name, parameter in model.named_parameters()}
        model.zero_grad(set_to_none=True)
        partial_logits, partial_loss = [], 0.0
        for start in range(0, 32, 8):
            logits = model(inputs[start:start + 8]).flatten()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels[start:start + 8], reduction='sum') / 32
            loss.backward()
            partial_logits.append(logits.detach())
            partial_loss += float(loss.detach())
        difference = float((full_logits.detach() - torch.cat(partial_logits)).abs().max())
        gradient_max_difference = max(float((parameter.grad - gradients[name]).abs().max())
                                      for name, parameter in model.named_parameters())
        require(difference <= 2e-5 and abs(float(full_loss.detach()) - partial_loss) <= 2e-6,
                'GN fullbatch/microbatch FP32 outputs or losses differ')
        require(all(torch.allclose(parameter.grad, gradients[name], rtol=2e-3, atol=2e-5)
                    for name, parameter in model.named_parameters()), 'GN accumulated gradients differ')
    model.zero_grad(set_to_none=True)
    return {'passed': True, 'probe_images': 32, 'probe_size': 128, 'precision': 'FP32',
            'fullbatch': 32, 'microbatch': 8, 'loss_denominator': 32,
            'max_logit_difference': difference, 'max_gradient_difference': gradient_max_difference,
            'normalization': 'GN is per-image; no cross-image statistics or running buffers'}


def prepare():
    proposal = bridge.load_json(STATE / 'proposal.json')
    require(proposal['seed'] == 17 and proposal['core_new_updates'] == 28000, 'Original proposal differs')
    contract = {
        'version': 'next_round_v3_remaining', 'authorization': 'User requested remaining experiments after MR/FR',
        'proposal_sha256': file_sha256(STATE / 'proposal.json'), 'queue': list(RUNS),
        'new_trainings': 3, 'new_epochs': 120, 'new_formal_updates': 21000, 'seed': 17,
        'completed_architectures_not_retrained': ['MR', 'FR'], 'target_competition_accuracy_gt': 0.669,
        'primary_selection_epochs': list(bridge.EVALUATION_EPOCHS),
        'primary_selection': 'meanBCE_of_two_existing_boundaries_then_rawBCE_then_earlier',
        'test_inference': 'all40_after_each_training_and_candidate_freeze; native512_FP32_threshold0.5',
        'test_distribution_for_selection': False, 'automatic_upload': False, 'monitor_minutes': 20,
        'extra_seeds_folds_full8000_retraining': False, 'new_FR_BN_recalibration': False,
        'new_FR_LR_branch': False, 'pretrained_external_or_test_training': False,
        'execution_gate': 'correctness_and_finite_values; no_Kaggle_quota_gate',
        'runtime_repair': 'GJ micro8 accumulation4; same effective32 and per-image GN; fullbatch attempt archived',
    }
    path = STATE / 'contract.json'
    require(not path.exists() or bridge.load_json(path) == contract, 'Existing contract differs')
    save_json(path, contract)
    require(bridge.load_json(bridge.directory('J0') / 'config.json') == bridge.configuration('J0'),
            'Frozen J0 sources changed')
    cache = bridge.load_json(bridge.current.STATE / 'rgb_cache.json')
    require(file_sha256(bridge.current.CACHE) == cache['cache_sha256'], 'RGB cache differs')
    fit = bridge.current.read_split(bridge.current.MANIFEST, 'train')
    development, selected = bridge.panels()
    tests = read_csv(bridge.current.STATE / 'test_manifest.csv')
    require(not ({row['image_id'] for row in fit} & {row['image_id'] for row in development + tests}),
            'Train/development/test overlap')
    sampler = bridge.history.HistorySampler(fit, 32, 17)
    expected = {row['epoch']: row for row in bridge.read_metrics(bridge.directory('J0') / 'metrics.jsonl')}
    for epoch in range(40):
        sampler.epoch = epoch
        require(sampler.fingerprint() == expected[epoch + 1]['sample_order_sha256'], 'Exposure order differs')
        exposure = []
        for batch in sampler:
            exposure.extend(key[0] for key in batch)
            for label in (0, 1):
                slots = [key[3] for key in batch if int(fit[key[0]]['label']) == label]
                for variant in RUNS:
                    quota = Counter(effective_condition(variant, slot) for slot in slots)
                    required = {'raw': 8, 'resize_half_restore': 8} if variant == 'SJ' else {'raw': 6, 'JPEG95': 2, 'JPEG75': 8}
                    require(quota == required, 'Class-symmetric quota differs')
        require(len(exposure) == len(set(exposure)) == 5600, 'Wrong epoch exposure')
    sampler.epoch = 0
    keys = list(sampler)[:2]
    checks = []
    for variant in RUNS:
        status('preflight', variant=variant)
        config = configuration(variant)
        config_path = STATE / f'configuration_{variant}.json'
        require(not config_path.exists() or bridge.load_json(config_path) == config, 'Prepared config differs')
        save_json(config_path, config)
        bridge.current.setup()
        baseline = build_model('npr')
        baseline_hash = bridge.legacy.state_hash(baseline)
        require(baseline_hash == bridge.load_json(bridge.directory('J0') / 'environment.json')['initial_weights_sha256'],
                'Parent initialization differs')
        baseline_parameters = bridge.digest(dict(baseline.named_parameters()))
        del baseline
        bridge.current.setup()
        model = model_for(variant).cuda()
        require(bridge.digest(dict(model.named_parameters())) == baseline_parameters, 'Common trainable initialization differs')
        initialization = bridge.legacy.state_hash(model)
        accumulation = gn_accumulation_check(model) if variant == 'GJ' else None
        dataset = Images(fit, variant)
        batches = [bridge.training_collate([dataset[key] for key in batch]) for batch in keys]
        inputs = []
        for key, actual in zip(keys[0], batches[0]['images']):
            original = dataset._image(key[0])
            condition = effective_condition(variant, key[3])
            transformed = bridge.history.history(original, condition)
            if sample_rng(17, key[1], key[0], 11).random() < 0.5:
                transformed = transformed.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            require(torch.equal(actual, to_tensor(transformed)), 'Pixel processing differs')
            inputs.append({'image_id': fit[key[0]]['image_id'], 'slot': key[3], 'condition': condition,
                           'jpeg_count': int(condition.startswith('JPEG')), 'resize_count': 2 if 'resize' in condition else 0})
        loaded = next(iter(bridge.loader(Images(fit, variant), sampler=[keys[0]])))
        require(torch.equal(loaded['images'], batches[0]['images']), 'Worker pixels differ')
        optimizer = optimizer_for(model)
        torch.cuda.reset_peak_memory_stats()
        step_started = time.monotonic()
        first = train_step(model, optimizer, batches[0], rate_for(config, 0), variant)
        first_seconds = time.monotonic() - step_started
        require(first[1] > 0, 'No gradient')
        saved = {'model': bridge.state_cpu(model), 'optimizer': copy.deepcopy(optimizer.state_dict()),
                 'rng': bridge.legacy.rng_state()}
        disk = STATE / f'preflight_state_{variant}.pt'
        bridge.legacy.atomic_checkpoint(disk, saved)
        recovered = torch.load(disk, map_location='cpu', weights_only=False)
        require(bridge.digest(recovered['model']) == bridge.digest(saved['model']), 'Checkpoint roundtrip differs')
        second = train_step(model, optimizer, batches[1], rate_for(config, 1), variant)
        expected_hash = bridge.legacy.state_hash(model)
        model.load_state_dict(recovered['model'])
        optimizer.load_state_dict(recovered['optimizer'])
        bridge.legacy.restore_rng(recovered['rng'])
        replay = train_step(model, optimizer, batches[1], rate_for(config, 1), variant)
        require(second[:2] == replay[:2] and bridge.legacy.state_hash(model) == expected_hash, 'Restored update differs')
        probe = bridge.loader(bridge.full.FullEvaluation([(row, 'raw') for row in selected[:8]]), batch_size=8)
        before_rng = bridge.legacy.rng_state()['torch'].clone()
        observed = bridge.predict(model, probe, forward_batch=8)
        repeated = bridge.predict(model, probe, forward_batch=4)
        difference = max(abs(first_row['logit'] - second_row['logit']) for first_row, second_row in zip(observed, repeated))
        require(difference <= 1e-4 and torch.equal(before_rng, bridge.legacy.rng_state()['torch']), 'FP32 replay/RNG differs')
        check = {'variant': variant, 'passed': True, 'initial_weights_sha256': initialization,
                 'common_trainable_initialization_sha256': baseline_parameters,
                 'parameters': sum(value.numel() for value in model.parameters()),
                 'BN_count': sum(isinstance(child, nn.BatchNorm2d) for child in model.modules()),
                 'GN_count': sum(isinstance(child, nn.GroupNorm) for child in model.modules()),
                 'first_loss': first[0], 'first_gradient': first[1], 'resume_identical': True,
                 'first_update_seconds': first_seconds, 'peak_gpu_gib': torch.cuda.max_memory_allocated() / 1024 ** 3,
                 'GN_accumulation_check': accumulation,
                 'FP32_batch_replay_max_difference': difference, 'input_checks': inputs,
                 'preflight_updates_not_formal_training': 3}
        checks.append(check)
        event('preflight_passed', variant=variant, parameters=check['parameters'])
        del model, optimizer, dataset, batches, loaded, probe, saved, recovered
        gc.collect()
        torch.cuda.empty_cache()
    save_json(STATE / 'preflight.json', {'passed': True, 'variants': checks,
              'all40_exposure_orders_and_class_quotas_verified': True, 'cache_verified': True})


def compare_previous(before_rows, after_rows):
    require([row['image_id'] for row in before_rows] == [row['image_id'] for row in after_rows], 'Adjacent IDs differ')
    before = np.array([float(row['logit']) for row in before_rows])
    after = np.array([float(row['logit']) for row in after_rows])
    labels = np.array([int(row['label']) for row in after_rows])
    means = [float(np.mean((after - before)[labels == label])) for label in (0, 1)]
    return {'flips': int(np.sum((before >= 0) != (after >= 0))),
            'spearman': float(spearmanr(before, after).statistic),
            'common_logit_change': float(np.mean(means)), 'separation_change': means[1] - means[0]}


def train(variant, resume):
    checked = bridge.load_json(STATE / 'preflight.json')
    require(checked['passed'], 'Preflight required')
    config_path = STATE / f'configuration_{variant}.json'
    config = bridge.load_json(config_path)
    require(config == configuration(variant), 'Frozen configuration differs')
    config_hash = file_sha256(config_path)
    target = folder(variant)
    target.mkdir(parents=True, exist_ok=True)
    (target / 'checkpoints').mkdir(exist_ok=True)
    require(not (target / 'result.json').exists(), 'Training already completed')
    require(resume or not (target / 'config.json').exists(), 'Existing run requires resume')
    bridge.current.setup()
    model = model_for(variant).cuda()
    preflight = next(row for row in checked['variants'] if row['variant'] == variant)
    require(bridge.legacy.state_hash(model) == preflight['initial_weights_sha256'], 'Initialization differs')
    optimizer = optimizer_for(model)
    fit = bridge.current.read_split(bridge.current.MANIFEST, 'train')
    development, selected = bridge.panels()
    panel_ids = {row['image_id'] for row in selected}
    sampler = bridge.history.HistorySampler(fit, 32, 17)
    training_loader = bridge.loader(Images(fit, variant), sampler=sampler)
    dev_loader = bridge.loader(bridge.full.FullEvaluation([(row, 'raw') for row in development]))
    daily_loader = bridge.loader(bridge.full.FullEvaluation([(row, condition) for condition in DAILY_CONDITIONS for row in selected]))
    extra_conditions = [condition for condition in bridge.CONDITIONS[1:] if condition not in DAILY_CONDITIONS]
    extra_loader = bridge.loader(bridge.full.FullEvaluation([(row, condition) for condition in extra_conditions for row in selected]))
    best_native, best_boundary, start_epoch, global_step, offset = None, None, 0, 0, 0.0
    if resume:
        saved = torch.load(target / 'last.pt', map_location='cpu', weights_only=False)
        require(saved['configuration_sha256'] == config_hash, 'Resume configuration differs')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        bridge.legacy.restore_rng(saved['rng'])
        training_loader.generator.set_state(saved['loader_rng'])
        start_epoch, global_step, offset = saved['epoch'], saved['global_step'], saved['wall_seconds']
        best_native, best_boundary = saved['best_native'], saved['best_boundary']
        require([row['epoch'] for row in bridge.read_metrics(target / 'metrics.jsonl')] == list(range(1, start_epoch + 1)),
                'Metrics not aligned with durable resume')
    else:
        save_json(target / 'config.json', config)
        save_json(target / 'environment.json', {'python': sys.version, 'torch': torch.__version__,
                  'gpu': torch.cuda.get_device_name(0), 'initial_weights_sha256': bridge.legacy.state_hash(model),
                  'parameters': preflight['parameters'], 'pretrained': False, 'configuration_sha256': config_hash})
    parent_records = {row['epoch']: row for row in bridge.read_metrics(bridge.directory('J0') / 'metrics.jsonl')}
    previous_raw = read_csv(target / f'dev/epoch{start_epoch:03d}.csv') if start_epoch else None
    previous_panel = read_csv(target / f'diagnostics/epoch{start_epoch:03d}.csv') if start_epoch else None
    previous_bn = {name: value.detach().cpu().clone() for name, value in model.state_dict().items() if 'running_' in name}
    started, heartbeat = time.monotonic(), 0.0
    with run_lock(target):
        for epoch in range(start_epoch, 40):
            sampler.epoch = epoch
            epoch_started = time.monotonic()
            loss_sum, correct, count, maximum_gradient = 0.0, 0, 0, 0.0
            exposure = []
            slots = defaultdict(lambda: {'images': 0, 'loss_sum': 0.0, 'correct': 0})
            torch.cuda.reset_peak_memory_stats()
            for batch_index, batch in enumerate(training_loader):
                rate = rate_for(config, global_step)
                loss, gradient, logits, losses = train_step(model, optimizer, batch, rate, variant)
                global_step += 1
                loss_sum += loss * len(batch['labels'])
                correctness = (logits >= 0) == (batch['labels'] >= 0.5)
                correct += int(correctness.sum())
                count += len(batch['labels'])
                maximum_gradient = max(maximum_gradient, gradient)
                exposure.extend(batch['image_ids'])
                for index, (label, original) in enumerate(zip(batch['labels'].tolist(), batch['original_conditions'])):
                    entry = slots[f'label{int(label)}:{original}']
                    entry['images'] += 1
                    entry['loss_sum'] += float(losses[index])
                    entry['correct'] += int(correctness[index])
                if epoch == 0 and batch_index == 0:
                    save_json(target / 'first_batch_review.json', {'passed': True, 'loss': loss, 'gradient': gradient,
                              'class_counts': dict(Counter(batch['labels'].tolist())),
                              'processing': dict(Counter(batch['conditions'])), 'originals': 32})
                if time.monotonic() - heartbeat >= 60:
                    status('training', variant=variant, epoch=epoch + 1, batch=batch_index + 1,
                           global_step=global_step, loss=loss, gradient=gradient)
                    heartbeat = time.monotonic()
            require(count == len(set(exposure)) == 5600 and global_step == (epoch + 1) * 175, 'Wrong exposure/update count')
            require(sampler.fingerprint() == parent_records[epoch + 1]['sample_order_sha256'], 'Original order differs')
            status('validation', variant=variant, epoch=epoch + 1)
            raw = bridge.predict(model, dev_loader)
            require([row['image_id'] for row in raw] == [row['image_id'] for row in development], 'Development order differs')
            write_csv(target / f'dev/epoch{epoch + 1:03d}.csv', raw)
            processed = bridge.predict(model, daily_loader)
            if epoch + 1 in bridge.EVALUATION_EPOCHS:
                processed += bridge.predict(model, extra_loader)
            panel = [row for row in raw if row['image_id'] in panel_ids] + processed
            write_csv(target / f'diagnostics/epoch{epoch + 1:03d}.csv', panel)
            values = bridge.history.metrics(raw)
            diagnostic = bridge.history.summarize(panel)
            boundary_bce = float(np.mean([diagnostic[name]['bce'] for name in DAILY_CONDITIONS]))
            boundary_key = (boundary_bce, values['bce'], epoch + 1)
            if best_native is None or (values['bce'], epoch + 1) < tuple(best_native['key']):
                best_native = {'epoch': epoch + 1, 'key': [values['bce'], epoch + 1]}
            if epoch + 1 in bridge.EVALUATION_EPOCHS and (best_boundary is None or boundary_key < tuple(best_boundary['key'])):
                best_boundary = {'epoch': epoch + 1, 'key': list(boundary_key)}
            volatility = {}
            if previous_raw:
                volatility['raw_dev1200'] = compare_previous(previous_raw, raw)
                for condition in ('raw', *DAILY_CONDITIONS):
                    volatility[condition] = compare_previous(
                        [row for row in previous_panel if row['condition'] == condition],
                        [row for row in panel if row['condition'] == condition])
            bn = {name: value.detach().cpu().clone() for name, value in model.state_dict().items() if 'running_' in name}
            bn_change = {kind: math.sqrt(sum(float(((value.float() - previous_bn[name].float()) ** 2).sum())
                            for name, value in bn.items() if kind in name)) for kind in ('running_mean', 'running_var')}
            record = {'variant': variant, 'run_id': RUNS[variant], 'epoch': epoch + 1, 'global_step': global_step,
                      'at': bridge.timestamp(), 'train_bce': loss_sum / count, 'train_accuracy': correct / count,
                      'train_images': count, 'dev': values, 'conditions': diagnostic, 'boundary_bce': boundary_bce,
                      'eligible_for_primary': epoch + 1 in bridge.EVALUATION_EPOCHS,
                      'learning_rate': rate, 'gradient_norm_max': maximum_gradient,
                      'BN_running_change_l2': bn_change, 'adjacent': volatility, 'training_slots': dict(slots),
                      'sample_order_sha256': sampler.fingerprint(), 'epoch_seconds': time.monotonic() - epoch_started,
                      'wall_seconds': offset + time.monotonic() - started,
                      'peak_gpu_gib': torch.cuda.max_memory_allocated() / 1024 ** 3}
            if variant == 'LJ' and epoch < 5:
                parent = parent_records[epoch + 1]
                require(record['train_bce'] == parent['train_bce'] and record['train_accuracy'] == parent['train_accuracy'],
                        'LJ first5 training replay differs')
                original_raw = read_csv(bridge.directory('J0') / f'dev/epoch{epoch + 1:03d}.csv')
                difference = max(abs(row['logit'] - float(old['logit'])) for row, old in zip(raw, original_raw))
                require(difference == 0.0, 'LJ first5 dev replay differs')
                if epoch == 4:
                    parent_saved = torch.load(bridge.directory('J0') / 'checkpoints/epoch005.pt', map_location='cpu', weights_only=False)
                    require(bridge.digest(parent_saved['model']) == bridge.legacy.state_hash(model), 'LJ epoch5 tensors differ')
                    save_json(target / 'first5_replay_review.json', {'passed': True, 'epochs': 5, 'updates_counted': 875,
                              'training_metrics_and_dev_logits_identical': True, 'epoch5_model_tensors_identical': True})
            payload = {'model': bridge.state_cpu(model), 'epoch': epoch + 1, 'global_step': global_step,
                       'record': record, 'config': config, 'configuration_sha256': config_hash}
            require(all(bool(torch.isfinite(value).all()) for value in payload['model'].values()), 'Nonfinite model state')
            bridge.legacy.atomic_checkpoint(target / f'checkpoints/epoch{epoch + 1:03d}.pt', payload)
            bridge.legacy.atomic_checkpoint(target / 'last.pt', {**payload, 'optimizer': optimizer.state_dict(),
                'scaler': {}, 'rng': bridge.legacy.rng_state(), 'loader_rng': training_loader.generator.get_state(),
                'wall_seconds': record['wall_seconds'], 'best_native': best_native, 'best_boundary': best_boundary})
            bridge.append_json(target / 'metrics.jsonl', record)
            save_json(target / 'selection.json', {'best_native': best_native, 'best_boundary': best_boundary,
                      'fixed_epoch': 20, 'test_not_used_for_selection': True})
            save_json(target / 'status.json', {'phase': 'epoch_complete', **record})
            event('epoch_complete', variant=variant, epoch=epoch + 1, train_accuracy=record['train_accuracy'],
                  raw_accuracy=values['accuracy'], boundary_bce=boundary_bce, seconds=record['epoch_seconds'])
            if epoch == 0:
                save_json(target / 'first_epoch_review.json', {'passed': True, 'originals': count, 'updates': 175,
                          'dev_images': len(raw), 'processing_images': len(processed), 'all_single_view': True})
            previous_raw, previous_panel, previous_bn = raw, panel, bn
    save_json(target / 'result.json', {'completed': True, 'variant': variant, 'epochs': 40, 'global_step': global_step,
              'best_native': best_native, 'best_boundary': best_boundary,
              'wall_seconds': offset + time.monotonic() - started, 'competition_accuracy': None})
    event('training_completed', variant=variant, updates=global_step)


def deliver(variant):
    target = folder(variant)
    require(bridge.load_json(target / 'result.json')['global_step'] == 7000, 'Incomplete training')
    require(bridge.load_json(target / 'config.json') == configuration(variant), 'Frozen source differs')
    selection = bridge.load_json(target / 'selection.json')
    registered = []
    for role, epoch in [('primary', selection['best_boundary']['epoch']), ('fixed020', 20)]:
        source = target / f'checkpoints/epoch{epoch:03d}.pt'
        registered.append({'role': role, 'epoch': epoch, 'checkpoint': str(source.relative_to(ROOT)),
                           'checkpoint_sha256': file_sha256(source)})
    output = STATE / 'delivery' / variant
    freeze_path = output / 'freeze_before_test.json'
    freeze = {'variant': variant, 'selection': selection, 'candidates': registered,
              'inference': 'native512 strictFP32 threshold0.5', 'test_ratio_used_for_selection': False}
    require(not freeze_path.exists() or bridge.load_json(freeze_path) == freeze, 'Freeze differs')
    save_json(freeze_path, freeze)
    bridge.current.setup()
    development, selected = bridge.panels()
    panel_ids = {row['image_id'] for row in selected}
    tests = read_csv(bridge.current.STATE / 'test_manifest.csv')
    template = read_csv(DATA / 'sample_submission.csv')
    test_loader = bridge.loader(bridge.full.FullTest(tests))
    probe_loader = bridge.loader(bridge.full.FullEvaluation([(row, 'raw') for row in development[:8]]), batch_size=8)
    records = bridge.read_metrics(target / 'metrics.jsonl')
    previous, summaries = None, []
    wide = [{'image_id': row['image_id']} for row in template]
    manifests, candidates = [], []
    for record in records:
        epoch = record['epoch']
        status('test_inference', variant=variant, epoch=epoch)
        source = target / f'checkpoints/epoch{epoch:03d}.pt'
        source_hash = file_sha256(source)
        saved = torch.load(source, map_location='cpu', weights_only=False)
        require(saved['epoch'] == epoch and saved['global_step'] == epoch * 175, 'Wrong snapshot')
        model_hash = bridge.digest(saved['model'])
        manifest = {'variant': variant, 'epoch': epoch, 'path': str(source.relative_to(ROOT)),
                    'sha256': source_hash, 'model_state_sha256': model_hash}
        manifests.append(manifest)
        epoch_dir = output / 'all_epochs' / f'epoch{epoch:03d}'
        receipt_path = epoch_dir / 'verification.json'
        if receipt_path.exists():
            receipt = bridge.load_json(receipt_path)
            require(receipt['checkpoint_sha256'] == source_hash, 'Cached snapshot differs')
            require(file_sha256(epoch_dir / 'test_predictions.csv') == receipt['predictions_sha256'], 'Cached predictions differ')
            rows = distribution.numeric(read_csv(epoch_dir / 'test_predictions.csv'))
        else:
            model = model_for(variant).cuda()
            model.load_state_dict(saved['model'], strict=True)
            observed = bridge.predict(model, probe_loader, forward_batch=4)
            recorded = {row['image_id']: row for row in read_csv(target / f'dev/epoch{epoch:03d}.csv')}
            difference = max(abs(row['logit'] - float(recorded[row['image_id']]['logit'])) for row in observed)
            require(difference <= 1e-4, 'Dev replay differs')
            rows = bridge.predict(model, test_loader)
            distribution.validate_predictions(rows, template)
            write_csv(epoch_dir / 'test_predictions.csv', rows)
            receipt = {'variant': variant, 'epoch': epoch, 'checkpoint_sha256': source_hash,
                       'model_state_sha256': model_hash, 'rows': len(rows), 'threshold': 0.5,
                       'dev_probe_max_difference': difference, 'predictions_sha256': file_sha256(epoch_dir / 'test_predictions.csv'),
                       'test_labels_available': False, 'selection_changed': False}
            save_json(receipt_path, receipt)
            del model
            torch.cuda.empty_cache()
        distribution.validate_predictions(rows, template)
        summary = distribution.summarize(variant, epoch, rows, previous)
        summary['previous_epoch'] = summary.pop('previous_saved_epoch')
        summary['flips_vs_previous_epoch'] = summary.pop('flips_vs_previous_saved')
        summary.update({'train_accuracy': record['train_accuracy'], 'train_bce': record['train_bce'],
                        'raw_dev_accuracy': record['dev']['accuracy'], 'raw_dev_bce': record['dev']['bce'],
                        'raw_dev_auc': record['dev']['auc'], 'learning_rate': record['learning_rate']})
        summaries.append(summary)
        for joined, row in zip(wide, rows):
            for field in ('prediction', 'probability', 'logit'):
                joined[f'epoch{epoch:03d}_{field}'] = row[field]
        for candidate in [item for item in registered if item['epoch'] == epoch]:
            candidate_dir = output / candidate['role']
            submission = candidate_dir / f'submission_{variant}_{candidate["role"]}_epoch{epoch:03d}_s17.csv'
            write_csv(submission, [{'image_id': row['image_id'], 'label': row['prediction']} for row in rows])
            write_csv(candidate_dir / 'test_predictions.csv', rows)
            requests = [(row, 'raw') for row in development]
            requests += [(row, condition) for condition in bridge.CONDITIONS[1:] for row in selected]
            model = model_for(variant).cuda()
            model.load_state_dict(saved['model'])
            dev_predictions = bridge.predict(model, bridge.loader(bridge.full.FullEvaluation(requests)))
            raw = [row for row in dev_predictions if row['condition'] == 'raw']
            archived = read_csv(target / f'dev/epoch{epoch:03d}.csv')
            dev_difference = max(abs(row['logit'] - float(old['logit'])) for row, old in zip(raw, archived))
            require(dev_difference <= 1e-4, 'Candidate dev replay differs')
            write_csv(candidate_dir / 'development_predictions.csv', dev_predictions)
            candidate_receipt = {**candidate, 'variant': variant, 'model_state_sha256': model_hash,
                                 'native_dev': independent_metrics(raw),
                                 'conditions': bridge.history.summarize([row for row in dev_predictions if row['image_id'] in panel_ids]),
                                 'source_groups': bridge.history.grouped_metrics(raw, development),
                                 'prediction_counts': dict(Counter(str(row['prediction']) for row in rows)),
                                 'submission': str(submission.relative_to(ROOT)), 'submission_sha256': file_sha256(submission),
                                 'dev_replay_max_difference': dev_difference, 'competition_accuracy': None,
                                 'automatic_upload': False}
            save_json(candidate_dir / 'verification.json', candidate_receipt)
            candidates.append(candidate_receipt)
            del model
            torch.cuda.empty_cache()
        write_csv(output / 'distribution_partial.csv', summaries)
        previous = (epoch, rows)
        del saved
    write_csv(STATE / f'checkpoint_manifest_{variant}.csv', manifests)
    write_csv(output / f'distribution_{variant}.csv', summaries)
    write_csv(output / f'per_image_{variant}.csv', wide)
    save_json(output / 'summary.json', {'variant': variant, 'candidates': candidates, 'all40_test_passes': True,
              'threshold': 0.5, 'test_labels_available': False, 'competition_accuracy': None})
    event('delivery_completed', variant=variant, test_passes=40, candidates=len(candidates))


def verify(variant):
    target = folder(variant)
    records = bridge.read_metrics(target / 'metrics.jsonl')
    require([row['epoch'] for row in records] == list(range(1, 41)), 'Incomplete training log')
    require(bridge.load_json(target / 'config.json') == configuration(variant), 'Config changed')
    parent = {row['epoch']: row for row in bridge.read_metrics(bridge.directory('J0') / 'metrics.jsonl')}
    expected_ids = [row['image_id'] for row in bridge.current.read_split(bridge.current.MANIFEST, 'dev')]
    keys, native_keys = [], []
    manifests = read_csv(STATE / f'checkpoint_manifest_{variant}.csv')
    require(len(manifests) == 40, 'Missing checkpoint manifest')
    delivery = STATE / 'delivery' / variant
    previous = None
    saved_summary = read_csv(delivery / f'distribution_{variant}.csv')
    template = read_csv(DATA / 'sample_submission.csv')
    for record, manifest, saved_row in zip(records, manifests, saved_summary):
        epoch = record['epoch']
        require(record['global_step'] == epoch * 175 and record['train_images'] == 5600, 'Exposure differs')
        require(record['sample_order_sha256'] == parent[epoch]['sample_order_sha256'], 'Order differs')
        require(abs(record['learning_rate'] - rate_for(configuration(variant), epoch * 175 - 1)) < 1e-15, 'LR differs')
        raw = read_csv(target / f'dev/epoch{epoch:03d}.csv')
        require([row['image_id'] for row in raw] == expected_ids, 'Dev IDs differ')
        for metric, value in independent_metrics(raw).items():
            require(abs(value - record['dev'][metric]) < 1e-10, 'Independent dev metric differs')
        panel = read_csv(target / f'diagnostics/epoch{epoch:03d}.csv')
        grouped = defaultdict(list)
        for row in panel:
            grouped[row['condition']].append(row)
        for condition, rows in grouped.items():
            require(Counter(row['label'] for row in rows) == {'0': 128, '1': 128}, 'Diagnostic class quota differs')
            for metric, value in independent_metrics(rows).items():
                require(abs(value - record['conditions'][condition][metric]) < 1e-10, 'Independent panel metric differs')
        if epoch in bridge.EVALUATION_EPOCHS:
            keys.append((record['boundary_bce'], record['dev']['bce'], epoch))
        native_keys.append((record['dev']['bce'], epoch))
        require(file_sha256(ROOT / manifest['path']) == manifest['sha256'], 'Checkpoint file changed')
        saved = torch.load(ROOT / manifest['path'], map_location='cpu', weights_only=False)
        require(bridge.digest(saved['model']) == manifest['model_state_sha256'], 'Tensor hash changed')
        require(all(bool(torch.isfinite(value).all()) for value in saved['model'].values()), 'Nonfinite snapshot')
        predictions_path = delivery / 'all_epochs' / f'epoch{epoch:03d}' / 'test_predictions.csv'
        rows = distribution.numeric(read_csv(predictions_path))
        distribution.validate_predictions(rows, template)
        receipt = bridge.load_json(predictions_path.with_name('verification.json'))
        require(file_sha256(predictions_path) == receipt['predictions_sha256'], 'Predictions hash changed')
        values = distribution.summarize(variant, epoch, rows, previous)
        for metric in ('predicted_real', 'predicted_AI', 'real_to_AI', 'AI_to_real'):
            require(str(values[metric]) == saved_row[metric], 'Independent distribution recount differs')
        require(str(values['flips_vs_previous_saved']) == saved_row['flips_vs_previous_epoch'], 'Adjacent flips differ')
        previous = (epoch, rows)
        del saved
    selection = bridge.load_json(target / 'selection.json')
    require(min(keys)[2] == selection['best_boundary']['epoch'], 'Primary selection mismatch')
    require(min(native_keys)[1] == selection['best_native']['epoch'], 'Native selection mismatch')
    last = torch.load(target / 'last.pt', map_location='cpu', weights_only=False)
    require(last['epoch'] == 40 and last['global_step'] == 7000 and last['optimizer'] and last['rng'] and last['loader_rng'] is not None,
            'Incomplete resume state')
    require(bridge.digest(last['model']) == manifests[-1]['model_state_sha256'], 'Last checkpoint differs')
    summary = bridge.load_json(delivery / 'summary.json')
    for candidate in summary['candidates']:
        path = ROOT / candidate['submission']
        require(file_sha256(path) == candidate['submission_sha256'], 'Submission changed')
        rows = read_csv(path)
        predictions = read_csv(path.parent / 'test_predictions.csv')
        require(len(rows) == 1000 and list(rows[0]) == ['image_id', 'label'], 'Submission format differs')
        require([row['image_id'] for row in rows] == [row['image_id'] for row in template], 'Template order differs')
        require(all(int(row['label']) == int(float(prediction['logit']) >= 0) for row, prediction in zip(rows, predictions)),
                'Submission threshold differs')
    if variant == 'LJ':
        require(bridge.load_json(target / 'first5_replay_review.json')['passed'], 'Missing LJ replay verification')
    receipt = {'passed': True, 'variant': variant, 'epochs': 40, 'formal_updates': 7000,
               'all40_metrics_snapshots_and_test_passes_verified': True, 'competition_accuracy': None}
    save_json(STATE / f'independent_review_{variant}.json', receipt)
    event('independent_review_completed', **receipt)
    return receipt


def report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    candidates, mechanisms, side_by_side = [], [], []
    comparisons = {}
    for variant in RUNS:
        reviews = bridge.load_json(STATE / f'independent_review_{variant}.json')
        require(reviews['passed'], 'Independent review missing')
        records = bridge.read_metrics(folder(variant) / 'metrics.jsonl')
        summary = bridge.load_json(STATE / 'delivery' / variant / 'summary.json')
        comparisons[variant] = read_csv(STATE / 'delivery' / variant / f'distribution_{variant}.csv')
        for row in summary['candidates']:
            candidates.append({'variant': variant, 'role': row['role'], 'epoch': row['epoch'],
                               'dev_accuracy': row['native_dev']['accuracy'], 'dev_bce': row['native_dev']['bce'],
                               'dev_auc': row['native_dev']['auc'],
                               'boundary_bce': float(np.mean([row['conditions'][name]['bce'] for name in DAILY_CONDITIONS])),
                               'predicted_real': row['prediction_counts'].get('0', 0),
                               'predicted_AI': row['prediction_counts'].get('1', 0),
                               'competition_accuracy': '', 'verdict': 'inconclusive_for_competition', 'submission': row['submission']})
        for record in records:
            if record['epoch'] in (20, 35, 40):
                for condition, values in record['conditions'].items():
                    mechanisms.append({'variant': variant, 'epoch': record['epoch'], 'condition': condition,
                                       **{name: values[name] for name in ('accuracy', 'bce', 'auc', 'real_recall', 'fake_recall')}})
        with plt.rc_context({'font.size': 10, 'pdf.fonttype': 42}):
            figure, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout='constrained')
            for prefix, label, color, line in [('train', 'Training (augmented)', '#0072B2', '-'),
                                               ('dev', 'Validation (raw)', '#D55E00', '--')]:
                accuracy = [row['train_accuracy'] if prefix == 'train' else row['dev']['accuracy'] for row in records]
                losses = [row['train_bce'] if prefix == 'train' else row['dev']['bce'] for row in records]
                epochs = [row['epoch'] for row in records]
                axes[0].plot(epochs, np.array(accuracy) * 100, color=color, linestyle=line, marker='o', markersize=3, label=label)
                axes[1].plot(epochs, losses, color=color, linestyle=line, marker='o', markersize=3, label=label)
            axes[0].set(ylabel='Accuracy (%)', ylim=(0, 100))
            axes[1].set(ylabel='Binary cross-entropy', ylim=(0, None))
            for axis in axes:
                axis.set(xlabel='Epoch', xlim=(0, 41))
                axis.grid(alpha=0.2)
                axis.legend()
            figure.suptitle(f'{variant} | seed17 | native512 | all40epochs | no smoothing\n'
                            'Training: augmented, train mode; validation: raw, eval mode, FP32')
            figure.savefig(STATE / f'{variant}_training_validation.png', dpi=125, facecolor='white')
            figure.savefig(STATE / f'{variant}_training_validation.pdf')
            plt.close(figure)
    for reference in ('R0', 'J0'):
        for record in bridge.read_metrics(bridge.directory(reference) / 'metrics.jsonl'):
            if record['epoch'] in (20, 35, 40):
                for condition, values in record['conditions'].items():
                    mechanisms.append({'variant': reference, 'epoch': record['epoch'], 'condition': condition,
                                       **{name: values[name] for name in ('accuracy', 'bce', 'auc', 'real_recall', 'fake_recall')}})
    for epoch in (20, 35, 40):
        path = bridge.STATE / f'reference/epoch{epoch:03d}.json'
        if path.exists():
            reference = bridge.load_json(path)
            for condition, values in reference['conditions'].items():
                mechanisms.append({'variant': 'H', 'epoch': epoch, 'condition': condition,
                                   **{name: values[name] for name in ('accuracy', 'bce', 'auc', 'real_recall', 'fake_recall')}})
    for epoch in range(1, 41):
        row = {'epoch': epoch}
        for variant in RUNS:
            value = comparisons[variant][epoch - 1]
            for field in ('predicted_real', 'predicted_AI', 'mean_AI_probability', 'flips_vs_previous_epoch'):
                row[f'{variant}_{field}'] = value[field]
        side_by_side.append(row)
    write_csv(STATE / 'candidate_comparison.csv', candidates)
    write_csv(STATE / 'fixed_epoch_mechanism_comparison.csv', mechanisms)
    write_csv(STATE / 'test_distribution_side_by_side.csv', side_by_side)
    lines = ['# 原方案剩余三项实验结果', '', '三项各seed17、40轮/7000更新，全部原生512输入。',
             'MR/FR没有重训；没有执行新FR的BN重估或低学习率分支；没有自动提交。', '',
             '| 实验 | 候选 | 轮次 | 原图开发准确率 | 原图BCE | 边界BCE | 预测真实/AI | 比赛 |',
             '|---|---|---:|---:|---:|---:|---|---|']
    for row in candidates:
        lines.append(f'| {row["variant"]} | {row["role"]} | {row["epoch"]} | {row["dev_accuracy"]:.2%} | '
                     f'{row["dev_bce"]:.4f} | {row["boundary_bce"]:.4f} | {row["predicted_real"]}/{row["predicted_AI"]} | 未知 |')
    lines += ['', 'GJ=全部24个BN换GN32；SJ=仅0.5缩小恢复，无新增JPEG；LJ=J0配方第6轮起学习率乘0.25。',
              'LJ前5轮已与J0逐图logit、训练指标和第5轮张量核对一致，875次更新计入预算。',
              '每项40份轻量快照及一个完整last、40轮测试逐图预测和分布表均保留。',
              '测试分布、开发指标不能证明比赛提高；当前已报告最好仍为0.669，新候选比赛结论均为证据不足。', '',
              '## 提交文件', '']
    lines += [f'- {row["variant"]} {row["role"]} epoch{row["epoch"]}: `{row["submission"]}`' for row in candidates]
    (STATE / '剩余实验结果与提交说明.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    save_json(STATE / 'final_review.json', {'passed': True, 'new_trainings': 3, 'epochs': 120,
              'new_formal_updates': 21000, 'preflight_updates': 18,
              'GN_accumulation_checks': 'one full32 and four micro8 backward passes; no optimizer update',
              'interrupted_fullbatch_GJ': 'archived before first completed epoch; exact completed-update count unavailable',
              'all_epoch_test_passes': 120,
              'competition_improvement_verified': False, 'reported_incumbent': 0.669,
              'MR_FR_retrained': False, 'FR_BN_recalibration_or_LR_branch': False})
    status('completed_verified', variants=list(RUNS), new_formal_updates=21000, all_epoch_test_passes=120)
    event('remaining_queue_completed', variants=list(RUNS))


def monitor(stop):
    while not stop.wait(1200):
        try:
            gpu = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader'],
                                 capture_output=True, text=True, timeout=10).stdout.strip()
            bridge.append_json(STATE / 'monitor_20min.jsonl', {'at': bridge.timestamp(),
                               'status': bridge.load_json(STATE / 'status.json'), 'GPU': gpu})
        except Exception as error:
            bridge.append_json(STATE / 'monitor_errors.jsonl', {'at': bridge.timestamp(), 'error': repr(error)})


def execute(name, arguments):
    status('starting_' + name)
    with (STATE / f'console_{name}.log').open('a', encoding='utf-8') as handle:
        child = subprocess.Popen([sys.executable, '-u', str(Path(__file__)), *arguments], cwd=ROOT,
                                 stdout=handle, stderr=subprocess.STDOUT)
        event('process_started', stage=name, child_pid=child.pid)
        require(child.wait() == 0, 'Stage failed: ' + name)


def queue(resume):
    stop = threading.Event()
    thread = threading.Thread(target=monitor, args=(stop,), daemon=True)
    thread.start()
    try:
        with run_lock(STATE / 'remaining_queue'):
            if not (STATE / 'preflight.json').exists():
                execute('prepare', ['prepare'])
            for variant in RUNS:
                if not (folder(variant) / 'result.json').exists():
                    arguments = ['train', '--variant', variant]
                    if resume and (folder(variant) / 'last.pt').exists():
                        arguments.append('--resume')
                    execute('train_' + variant, arguments)
                if not (STATE / 'delivery' / variant / 'summary.json').exists():
                    execute('deliver_' + variant, ['deliver', '--variant', variant])
                if not (STATE / f'independent_review_{variant}.json').exists():
                    execute('verify_' + variant, ['verify', '--variant', variant])
            execute('report', ['report'])
    finally:
        stop.set()
        thread.join(timeout=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('prepare', 'train', 'deliver', 'verify', 'report', 'queue'))
    parser.add_argument('--variant', choices=tuple(RUNS))
    parser.add_argument('--resume', action='store_true')
    arguments = parser.parse_args()
    STATE.mkdir(parents=True, exist_ok=True)
    try:
        if arguments.command == 'queue':
            queue(arguments.resume)
        elif arguments.command == 'prepare':
            prepare()
        elif arguments.command == 'report':
            report()
        else:
            require(arguments.variant in RUNS, 'Variant required')
            if arguments.command == 'train':
                train(arguments.variant, arguments.resume)
            elif arguments.command == 'deliver':
                deliver(arguments.variant)
            else:
                verify(arguments.variant)
    except Exception as error:
        failure = {'at': bridge.timestamp(), 'command': arguments.command, 'variant': arguments.variant,
                   'error': repr(error), 'traceback': traceback.format_exc()}
        bridge.append_json(STATE / 'failures.jsonl', failure)
        status('failed', **failure)
        raise


if __name__ == '__main__':
    main()

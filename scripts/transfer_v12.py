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
import threading
import time
import traceback

import numpy as np
from PIL import Image
import torch
from torch.nn import functional

import transfer_v12_common as common
from transfer_v12_models import model_for, phase_image


ROOT, STATE = common.ROOT, common.STATE
parent, shared, bridge = common.parent, common.shared, common.bridge


def sources():
    prior = common.load(parent.STATE / 'contract.json')['source_hashes']
    for name, expected in prior.items():
        common.require(common.digest(ROOT / name) == expected, 'Frozen B0 dependency changed: ' + name)
    files = [Path(__file__), ROOT / 'scripts/transfer_v12_common.py', ROOT / 'scripts/transfer_v12_models.py', common.PLAN,
             ROOT / 'scripts/evidence_v9_common.py']
    files.extend(sorted(common.SPLITS.glob('*.csv')))
    files.extend([ROOT / 'research/competition_update_20261125/training_content_identity.csv', ROOT / 'splits/manifest.csv'])
    return {**prior, **common.source_hashes(files)}


def configuration(variant):
    contract = common.load(STATE / 'contract.json')
    common.require(contract['source_hashes'] == sources(), 'Frozen V12 mathematical sources changed')
    fit = common.training(variant)
    parent_config = common.load(parent.RUNS['B0'] / 'config.json')
    return {**parent_config, 'run_id': common.RUNS[variant].name, 'variant': variant,
            'manifest': str((common.SPLITS / ('fit6800.csv' if variant.endswith('68') else 'fit_C0.csv' if variant == 'C0' else 'fit_D0.csv')).relative_to(ROOT)),
            'source_and_dataset_hashes': contract['source_hashes'], 'training_originals': len(fit), 'development_originals': 1200,
            'selection_originals': 600, 'calibration_originals': 600, 'target_unseen_originals': 0 if variant.endswith('68') else 627,
            'updates_per_data_epoch': math.ceil(len(fit) / 32), 'unique_originals_per_data_epoch': len(fit),
            'padded_exposures_per_data_epoch': math.ceil(len(fit) / 32) * 32,
            'formal_updates': 7000, 'execution_stop_updates': 7000, 'formal_exposures': 224000,
            'model': 'NPR_GN32' if variant in ('C0', 'D0') else 'NPR_GN32_plus_' + ('phase' if variant.startswith('P') else 'NPR_control'),
            'selection_rule': 'select600_BCE_raw_EMA_plus_raw20_early_raw35_matched', 'processing_evaluation_epochs': list(common.PROCESS_BLOCKS),
            'daily_processing_conditions': list(common.CONDITIONS), 'microbatch': 8, 'model_input_views': 1,
            'target_is_proxy_export_not_verified_generator': True, 'threshold': .5, 'pretrained': False,
            'initialization': 'random_seed17_no_checkpoint', 'method_definition': str(common.PLAN.relative_to(ROOT)),
            'paired_slot_stream': True, 'monitor_every_seconds': 1200, 'test_threshold_or_calibration_fitting': False}


def train_step(model, optimizer, batch, rate, step, microbatch=8, amp=True):
    model.train()
    for group in optimizer.param_groups:
        group['lr'] = rate
    optimizer.zero_grad(set_to_none=True)
    images = batch['images'].cuda(non_blocking=True)
    labels = batch['labels'].cuda(non_blocking=True)
    total, outputs, individual = 0., [], []
    for start in range(0, len(labels), microbatch):
        model.context(batch['image_ids'][start:start + microbatch], step)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
            logits = common.forward(model, images[start:start + microbatch])
            losses = functional.binary_cross_entropy_with_logits(logits.float(), labels[start:start + microbatch], reduction='none')
            loss = losses.sum() / len(labels)
        common.require(bool(torch.isfinite(loss)), 'Nonfinite V12 objective')
        loss.backward()
        total += float(loss.detach())
        outputs.append(logits.detach().float().cpu())
        individual.append(losses.detach().cpu())
    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
    branch_gradient = float(model.supplement[0].weight.grad.abs().sum()) if hasattr(model, 'supplement') else None
    optimizer.step()
    return {'objective': total, 'gradient': float(gradient), 'logits': torch.cat(outputs),
            'individual_BCE': torch.cat(individual), 'branch_gradient': branch_gradient}


def accumulation_check(variant, batch):
    bridge.current.setup()
    model = model_for(variant).cuda().train()
    selected = [0, 16]
    images = batch['images'][selected].cuda()
    labels = batch['labels'][selected].cuda()
    reference = None
    with bridge.inference_settings():
        for size in (2, 1):
            model.zero_grad(set_to_none=True)
            for start in range(0, 2, size):
                logits = common.forward(model, images[start:start + size])
                (functional.binary_cross_entropy_with_logits(logits, labels[start:start + size], reduction='sum') / 2).backward()
            observed = torch.cat([value.grad.flatten().cpu() for value in model.parameters() if value.grad is not None])
            if reference is None:
                reference = observed
            else:
                maximum = float((observed - reference).abs().max())
                relative = float((observed - reference).norm() / reference.norm().clamp_min(1e-12))
                common.require(maximum < 1e-4 and relative < 2e-4, 'FP32 accumulated gradient mismatch')
    del model, images, reference, observed
    gc.collect()
    torch.cuda.empty_cache()
    return {'variant': variant, 'maximum_gradient_error': maximum, 'relative_L2_gradient_error': relative}


def prepare():
    if (STATE / 'contract.json').exists():
        common.require(common.load(STATE / 'contract.json')['source_hashes'] == sources(), 'Existing V12 contract differs')
        common.event('existing_preflight_reused')
        return
    common.status('preflight_roles')
    role_receipt = common.prepare_roles()
    common.require(shutil.disk_usage(ROOT).free >= 12 * 1024 ** 3, 'Less than12GiB free for V12; no deletion authorized')
    cache_receipt = common.load(bridge.current.STATE / 'rgb_cache.json')
    common.require(common.digest(bridge.current.CACHE) == cache_receipt['cache_sha256'], 'Lossless RGB cache changed')
    samplers = {name: common.Sampler(common.training(name)) for name in ('C0', 'D0')}
    exposure, planned = {name: Counter() for name in samplers}, []
    coverage_cycle = set()
    for block in range(40):
        for sampler in samplers.values():
            sampler.epoch = block
        first, second = list(samplers['C0']), list(samplers['D0'])
        common.require(first == second, 'Paired slot/processing streams differ')
        for keys in first:
            for label in (0, 1):
                selected = [key for key in keys if samplers['C0'].rows[key[0]]['label'] == str(label)]
                common.require(Counter(bridge.effective_condition('J0', key[3]) for key in selected) == {'raw': 6, 'JPEG95': 2, 'JPEG75': 8}, 'Class JPEG quota mismatch')
            for key in keys:
                for name, sampler in samplers.items():
                    exposure[name][sampler.rows[key[0]]['image_id']] += 1
                if key[1] == 0:
                    coverage_cycle.add(key[0])
        planned.append({'block': block + 1, 'sample_slot_sha256': samplers['C0'].fingerprint()})
    common.require(len(coverage_cycle) == 5946 and all(len(values) == 5946 and sum(values.values()) == 224000 for values in exposure.values()), 'Missing full-cycle or full-run exposure')
    common.table(STATE / 'planned_stream.csv', planned)
    for name, values in exposure.items():
        common.table(STATE / f'planned_exposure_{name}.csv', [{'image_id': identity, 'exposures': count} for identity, count in values.items()])
    training = common.training('C0')
    sampler = common.Sampler(training)
    dataset = parent.TrainingImages(training, 'C0')
    keys = list(sampler)[:2]
    first, second = [parent.collate([dataset[key] for key in group]) for group in keys]
    other_dataset = parent.TrainingImages(common.training('D0'), 'D0')
    other_first = parent.collate([other_dataset[key] for key in keys[0]])
    shared_count = 0
    for index, identity in enumerate(first['image_ids']):
        if identity == other_first['image_ids'][index]:
            common.require(torch.equal(first['images'][index], other_first['images'][index]), 'Shared slot pixels differ')
            shared_count += 1
    for name in ('raw', 'JPEG85', 'resize075_actual', 'resize075_JPEG85_actual', 'JPEG85_resize075_actual'):
        image = common.EvaluationImages(common.role('target627')[:1], name)[0]['images']
        common.require(image.shape[-1] == (384 if '075' in name else 512), 'Actual resize unexpectedly restored or padded')
    bridge.current.setup()
    baseline = parent.Baseline()
    initial_state = bridge.state_cpu(baseline)
    expected = common.load(parent.RUNS['B0'] / 'environment.json')['initial_weights_sha256']
    common.require(bridge.legacy.state_hash(baseline) == expected, 'B0 random initialization changed')
    checks = []
    for variant in ('C0', 'D0', 'N0', 'P0'):
        bridge.current.setup()
        model = model_for(variant).cuda()
        common.require(all(torch.equal(model.state_dict()[name].cpu(), value) for name, value in initial_state.items()), 'Shared NPR initialization mismatch')
        initial_hash = bridge.legacy.state_hash(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        started = time.monotonic()
        result = train_step(model, optimizer, first, 1e-5, 0)
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        saved = {'model': bridge.state_cpu(model), 'ema': bridge.state_cpu(ema), 'optimizer': copy.deepcopy(optimizer.state_dict()), 'rng': bridge.legacy.rng_state()}
        path = STATE / f'preflight/{variant}_recovery.pt'
        shared.checkpoint(path, saved)
        expected_result = train_step(model, optimizer, second, 1e-5, 1)
        shared.update_ema(ema, model, 876)
        expected_model, expected_ema = bridge.legacy.state_hash(model), bridge.legacy.state_hash(ema)
        restored = torch.load(path, map_location='cpu', weights_only=False)
        model.load_state_dict(restored['model'])
        ema.load_state_dict(restored['ema'])
        optimizer.load_state_dict(restored['optimizer'])
        bridge.legacy.restore_rng(restored['rng'])
        repeated = train_step(model, optimizer, second, 1e-5, 1)
        shared.update_ema(ema, model, 876)
        common.require(bridge.legacy.state_hash(model) == expected_model and bridge.legacy.state_hash(ema) == expected_ema
                       and torch.equal(expected_result['logits'], repeated['logits']), 'Exact model/optimizer/EMA recovery failed')
        common.require(all(first_value.data_ptr() != second_value.data_ptr() for first_value, second_value in zip(model.parameters(), ema.parameters())), 'EMA aliases raw state')
        if hasattr(model, 'supplement'):
            common.require(result['branch_gradient'] > 0, 'Supplement branch has no initial gradient')
        model.eval()
        with bridge.inference_settings(), torch.inference_mode():
            for size in (320, 384, 512):
                images = functional.interpolate(first['images'][:1].cuda(), size=(size, size), mode='bilinear', align_corners=False)
                values = common.forward(model, images)
                common.require(torch.isfinite(values).all(), 'Invalid variable-size forward')
                common.require(torch.equal(values, common.forward(model, images)), 'Fixed inference not deterministic')
        checks.append({'variant': variant, 'initial_weights_sha256': initial_hash, 'exact_restore': True, 'discarded_optimizer_updates': 3,
                       'parameters': sum(value.numel() for value in model.parameters()), 'branch_gradient': result['branch_gradient'],
                       'three_update_seconds': time.monotonic() - started})
        common.save(STATE / 'preflight/progress.json', {'checks': checks})
        common.event('preflight_variant_passed', **checks[-1])
        del model, ema, optimizer, saved, restored
        gc.collect()
        torch.cuda.empty_cache()
    values = torch.rand(2, 3, 64, 64, device='cuda') * .6 + .2
    block_offsets = torch.rand(2, 3, 32, 32, device='cuda').repeat_interleave(2, -2).repeat_interleave(2, -1) * .1
    residual_error = float((baseline.residual(values) - baseline.residual(values + block_offsets)).abs().max())
    phase_difference = float((phase_image(values) - phase_image(values + block_offsets)).abs().mean())
    common.require(residual_error < 1e-6 and phase_difference > 1e-5, 'Representation information control failed')
    for image in (torch.zeros_like(values), torch.ones_like(values), values * 1e-6):
        common.require(torch.isfinite(phase_image(image)).all(), 'Nonfinite phase on constant/weak texture')
    common.require(checks[0]['initial_weights_sha256'] == checks[1]['initial_weights_sha256'], 'C0/D0 initial states differ')
    common.require(checks[2]['initial_weights_sha256'] == checks[3]['initial_weights_sha256'], 'N0/P0 initial states differ')
    accumulated = [accumulation_check(name, first) for name in ('C0', 'P0')]
    bridge.current.setup()
    replay = model_for('C0').cuda().eval()
    snapshot = torch.load(parent.RUNS['B0'] / 'checkpoints/raw/epoch040.pt', map_location='cpu', weights_only=False)
    replay.load_state_dict(snapshot['model'], strict=True)
    rows = common.role('dev1200')[:8]
    replayed = common.predict(replay, shared.loader(common.EvaluationImages(rows), batch_size=8))
    reference = {row['image_id']: row for row in common.read_rows(parent.RUNS['B0'] / 'dev/raw/epoch040.csv')}
    replay_error = max(abs(row['logit'] - float(reference[row['image_id']]['logit'])) for row in replayed)
    common.require(replay_error < 1e-4, 'Frozen B0 FP32 pixel replay failed')
    verification = {'passed': True, 'checks': checks, 'roles': role_receipt, 'discarded_optimizer_updates': 12,
                    'per_original_accumulation': accumulated, 'paired_shared_first_batch_images': shared_count,
                    'paired_all7000_slot_keys_equal': True, 'residual_block_offset_error': residual_error,
                    'phase_block_offset_difference': phase_difference, 'B0_FP32_replay_error': replay_error,
                    'formal_trajectories_randomly_reinitialized': True}
    common.save(STATE / 'preflight/verification.json', verification)
    contract = {'version': 'v12_execution_v1', 'authorized': True, 'authorization': 'User实施afterPJ3v12plan',
                'seed': 17, 'source_hashes': sources(), 'core': ['C0', 'D0'], 'conditional_B': ['N0', 'P0'],
                'conditional_C': ['N68', 'P68'], 'formal_updates_each': 7000, 'formal_updates_maximum': 42000,
                'monitor_seconds': 1200, 'threshold': .5, 'automatic_upload': False, 'test_calibration': False,
                'known_best_competition_accuracy': .784, 'proxy_not_generator_holdout': True, 'prepared_at': common.timestamp()}
    common.freeze(STATE / 'contract.json', contract)
    for name in contract['source_hashes']:
        destination = STATE / 'source' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copyfile(ROOT / name, destination)
    del replay, snapshot, baseline, first, second, other_first, dataset, other_dataset
    gc.collect()
    torch.cuda.empty_cache()
    common.status('preflight_passed')
    common.event('preflight_completed', discarded_optimizer_updates=12)


def train(variant, resume=False):
    folder = common.RUNS[variant]
    if (folder / 'result.json').exists():
        return
    config = configuration(variant)
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    common.require(resume or not (folder / 'config.json').exists(), 'Existing run requires --resume')
    bridge.current.setup()
    model = model_for(variant).cuda()
    initial_hash = bridge.legacy.state_hash(model)
    reference_variant = 'N0' if variant == 'N68' else 'P0' if variant == 'P68' else variant
    checked = next(row for row in common.load(STATE / 'preflight/verification.json')['checks'] if row['variant'] == reference_variant)
    common.require(initial_hash == checked['initial_weights_sha256'], 'Formal initial state differs from preflight')
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    training = common.training(variant)
    training_indices = {row['image_id']: index for index, row in enumerate(training)}
    sampler = common.Sampler(training)
    train_loader = shared.loader(parent.TrainingImages(training, variant), sampler=sampler)
    train_loader.collate_fn = parent.collate
    development, target = common.role('dev1200'), common.role('target627')
    dev_loader = shared.loader(common.EvaluationImages(development), batch_size=8)
    target_loader = None if variant.endswith('68') else shared.loader(common.EvaluationImages(target), batch_size=8)
    if variant.endswith('68'):
        panel = sum([common.ordered([row for row in development if row['label'] == label], 'v12_deploy_processing')[:128] for label in ('0', '1')], [])
    else:
        panel = common.role('panel256')
    panel_loaders = {condition: shared.loader(common.EvaluationImages(panel, condition), batch_size=8) for condition in common.CONDITIONS[1:]}
    test_rows = common.read_rows(bridge.current.STATE / 'test_manifest.csv')
    test_loader = shared.loader(parent.experiment.TestImages(test_rows), batch_size=8)
    template = common.read_rows(common.parent.experiment.runtime.DATA / 'sample_submission.csv')
    select_ids = {row['image_id'] for row in common.role('select600')}
    cal_ids = {row['image_id'] for row in common.role('cal600')}
    history = bridge.read_metrics(folder / 'metrics.jsonl') if (folder / 'metrics.jsonl').exists() else []
    summaries = common.read_rows(folder / 'test_epoch_distribution.csv') if (folder / 'test_epoch_distribution.csv').exists() else []
    start, step, offset = 0, 0, 0.
    if resume and (folder / 'last.pt').exists():
        saved = torch.load(folder / 'last.pt', map_location='cpu', weights_only=False)
        common.require(saved['configuration_sha256'] == config_hash, 'Resume contract mismatch')
        model.load_state_dict(saved['model'])
        ema.load_state_dict(saved['ema'])
        optimizer.load_state_dict(saved['optimizer'])
        train_loader.generator.set_state(saved['loader_rng'])
        bridge.legacy.restore_rng(saved['rng'])
        start, step, offset = saved['block'], saved['global_step'], saved['wall_seconds']
        if len(history) == start - 1:
            common.append(folder / 'metrics.jsonl', saved['record'])
            history.append(saved['record'])
        common.require(len(history) == start and step == 175 * start, 'Resume counters mismatch')
        summaries = [row for row in summaries if int(row['block']) <= start]
        del saved
    else:
        common.require(not history, 'Metrics without recovery state')
        common.save(folder / 'config.json', config)
        common.save(folder / 'environment.json', {'python': sys.executable, 'torch': torch.__version__, 'GPU': torch.cuda.get_device_name(0),
                    'initial_weights_sha256': initial_hash, 'configuration_sha256': config_hash})
    previous = {kind: common.numeric(common.read_rows(folder / f'test/{kind}/epoch{start:03d}.csv')) if start else None for kind in ('raw', 'ema')}
    started = time.monotonic()
    common.event('training_started', variant=variant, start_block=start, training_images=len(training), total_updates=7000)
    with parent.runtime.run_lock(folder):
        for block_index in range(start, 40):
            block, block_started = block_index + 1, time.monotonic()
            sampler.epoch = block_index
            total, correct, seen, maximum_gradient = 0., 0, 0, 0.
            exposure = []
            for batch_index, batch in enumerate(train_loader):
                rate = parent.experiment.rate_for(config, step)
                result = train_step(model, optimizer, batch, rate, step)
                step += 1
                shared.update_ema(ema, model, step)
                total += result['objective'] * len(batch['labels'])
                correct += int(((result['logits'] >= 0) == (batch['labels'] >= .5)).sum())
                seen += len(batch['labels'])
                maximum_gradient = max(maximum_gradient, result['gradient'])
                common.require(Counter(batch['labels'].tolist()) == {0.: 16, 1.: 16}, 'Formal class quota changed')
                for index, identity in enumerate(batch['image_ids']):
                    exposure.append({'image_id': identity, 'label': int(batch['labels'][index]), 'global_step': step,
                                     'slot': training_indices[identity],
                                     'data_cycle': batch['data_epoch'][index], 'condition': batch['condition'][index],
                                     'flipped': batch['flipped'][index], 'jpeg_count': batch['jpeg_count'][index],
                                     'BCE': float(result['individual_BCE'][index])})
                if batch_index % 10 == 0:
                    common.status('training', variant=variant, block=block, global_step=step, batch=batch_index + 1,
                                  latest_loss=result['objective'], branch_gradient=result['branch_gradient'])
                if block == 1 and batch_index == 0:
                    common.save(folder / 'first_batch_review.json', {'passed': True, 'loss': result['objective'], 'gradient': result['gradient'],
                                'branch_gradient': result['branch_gradient'], 'class_counts': dict(Counter(batch['labels'].tolist())),
                                'JPEG_counts': dict(Counter(batch['condition']))})
                    common.event('first_batch_checked', variant=variant, loss=result['objective'], branch_gradient=result['branch_gradient'])
            common.require(seen == 5600 and step == block * 175, 'Formal exposure count mismatch')
            common.table(folder / f'exposure/epoch{block:03d}.csv', exposure)
            record = {'variant': variant, 'block': block, 'epoch': block, 'global_step': step, 'at': common.timestamp(), 'train_exposures': seen,
                      'train_bce': total / seen, 'train_accuracy': correct / seen, 'learning_rate': rate, 'gradient_norm_max': maximum_gradient,
                      'training_seconds': time.monotonic() - block_started, 'sample_slot_sha256': sampler.fingerprint(), 'weights': {}}
            raw_cache = None
            for kind, evaluated in (('raw', model), ('ema', ema)):
                checkpoint = folder / f'checkpoints/{kind}/epoch{block:03d}.pt'
                payload = {'model': bridge.state_cpu(evaluated), 'kind': kind, 'block': block, 'epoch': block, 'global_step': step,
                           'configuration_sha256': config_hash, 'config': config, 'EMA_active': kind == 'ema' and block > 5}
                common.require(all(torch.isfinite(value).all() for value in payload['model'].values()), 'Nonfinite saved state')
                shared.checkpoint(checkpoint, payload)
                common.status('evaluation', variant=variant, block=block, global_step=step, kind=kind)
                if kind == 'ema' and block <= 5:
                    native, tests, diagnostic, processed = raw_cache
                else:
                    native = common.predict(evaluated, dev_loader)
                    tests = common.predict(evaluated, test_loader)
                    diagnostic = common.predict(evaluated, target_loader) if target_loader is not None and block in common.TARGET_BLOCKS else []
                    processed = sum([common.predict(evaluated, batches) for batches in panel_loaders.values()], []) if block in common.PROCESS_BLOCKS else []
                if kind == 'raw':
                    raw_cache = native, tests, diagnostic, processed
                common.require([row['image_id'] for row in native] == [row['image_id'] for row in development], 'Development order changed')
                shared.check_test(tests, template)
                for role_name, rows in (('dev', native), ('test', tests), ('target', diagnostic), ('processing', processed)):
                    if rows:
                        common.table(folder / f'{role_name}/{kind}/epoch{block:03d}.csv', rows)
                scores = {'dev': common.metrics(native), 'select': common.metrics([row for row in native if row['image_id'] in select_ids]),
                          'cal': common.metrics([row for row in native if row['image_id'] in cal_ids]),
                          'target': common.metrics(diagnostic) if diagnostic else None,
                          'processing': {condition: common.metrics([row for row in processed if row['condition'] == condition]) for condition in common.CONDITIONS[1:]} if processed else {},
                          'checkpoint_sha256': common.digest(checkpoint)}
                record['weights'][kind] = scores
                summary = common.distribution(variant, kind, block, tests, previous[kind])
                summary.update(dev_accuracy=scores['dev']['accuracy'], dev_bce=scores['dev']['bce'], dev_auc=scores['dev']['auc'],
                               select_bce=scores['select']['bce'], train_bce=record['train_bce'], train_accuracy=record['train_accuracy'])
                summaries.append(summary)
                previous[kind] = tests
                common.save(folder / f'verification/{kind}/epoch{block:03d}.json', {'passed': True, 'checkpoint_sha256': scores['checkpoint_sha256'],
                            'test_predictions_sha256': common.digest(folder / f'test/{kind}/epoch{block:03d}.csv'),
                            'dev_predictions_sha256': common.digest(folder / f'dev/{kind}/epoch{block:03d}.csv'), 'threshold': .5, 'test_labels_used': False})
            record.update(block_seconds=time.monotonic() - block_started, wall_seconds=offset + time.monotonic() - started)
            recovery = {'model': bridge.state_cpu(model), 'ema': bridge.state_cpu(ema), 'optimizer': optimizer.state_dict(), 'rng': bridge.legacy.rng_state(),
                        'loader_rng': train_loader.generator.get_state(), 'block': block, 'global_step': step, 'configuration_sha256': config_hash,
                        'wall_seconds': record['wall_seconds'], 'record': record}
            shared.checkpoint(folder / 'last.pt', recovery)
            common.append(folder / 'metrics.jsonl', record)
            history.append(record)
            common.table(folder / 'test_epoch_distribution.csv', summaries)
            common.table(folder / 'metrics.csv', [{'block': row['block'], 'global_step': row['global_step'], 'kind': kind, 'train_bce': row['train_bce'],
                         'train_accuracy': row['train_accuracy'], **row['weights'][kind]['dev'], 'select_bce': row['weights'][kind]['select']['bce'],
                         'target_auc': row['weights'][kind]['target']['auc'] if row['weights'][kind]['target'] else None} for row in history for kind in ('raw', 'ema')])
            common.status('block_complete', variant=variant, block=block, global_step=step, raw_dev=record['weights']['raw']['dev'],
                          EMA_dev=record['weights']['ema']['dev'], raw_target=record['weights']['raw']['target'],
                          raw_AI=int(summaries[-2]['predicted_AI']), EMA_AI=int(summaries[-1]['predicted_AI']), block_seconds=record['block_seconds'])
            common.event('block_complete', variant=variant, block=block, step=step, raw_dev_accuracy=record['weights']['raw']['dev']['accuracy'],
                         EMA_dev_accuracy=record['weights']['ema']['dev']['accuracy'], raw_AI=int(summaries[-2]['predicted_AI']), EMA_AI=int(summaries[-1]['predicted_AI']))
            if block == 1:
                common.save(folder / 'first_evaluation_review.json', {'passed': True, 'dev_images': 1200, 'test_images': 1000,
                            'target_images': len(diagnostic), 'updates': step, 'select_images': 600, 'cal_images': 600})
            del recovery, payload
    counts = Counter()
    for path in sorted((folder / 'exposure').glob('epoch*.csv')):
        counts.update(row['image_id'] for row in common.read_rows(path))
    common.require(len(counts) == len(training) and sum(counts.values()) == 224000, 'Final actual coverage differs')
    common.table(folder / 'actual_coverage.csv', [{'image_id': row['image_id'], 'exposures': counts[row['image_id']]} for row in training])
    common.save(folder / 'result.json', {'completed': True, 'updates': step, 'training_images': len(training), 'original_exposures': 224000,
                'minimum_exposures': min(counts.values()), 'maximum_exposures': max(counts.values()), 'elapsed_seconds': history[-1]['wall_seconds'], 'competition_accuracy': None})
    del model, ema, optimizer, train_loader, dev_loader, target_loader, panel_loaders, test_loader
    gc.collect()
    torch.cuda.empty_cache()
    common.event('training_completed', variant=variant, updates=step)


def queue(resume):
    from transfer_v12_review import stage_review, variant_review
    for stage, variants in (('A', ('C0', 'D0')), ('B', ('N0', 'P0')), ('C', ('N68', 'P68'))):
        for variant in variants:
            train(variant, resume)
            variant_review(variant)
        decision = stage_review(stage)
        if not decision['continue']:
            break
    common.save(STATE / 'completion.json', {'completed': True, 'last_stage': stage, 'decision': decision,
                'completed_variants': [name for name in common.VARIANTS if (common.RUNS[name] / 'result.json').exists()],
                'competition_best_unchanged': .784, 'automatic_upload': False, 'at': common.timestamp()})
    common.status('completed', last_stage=stage, decision=decision)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('prepare', 'train', 'queue', 'review'))
    parser.add_argument('--variant', choices=common.VARIANTS)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    stop = threading.Event()
    monitor = threading.Thread(target=common.monitor, args=(stop,), daemon=True)
    monitor.start()
    try:
        if args.command == 'prepare':
            prepare()
        elif args.command == 'train':
            common.require(args.variant, 'Missing variant')
            train(args.variant, args.resume)
        elif args.command == 'review':
            from transfer_v12_review import variant_review
            variant_review(args.variant)
        else:
            prepare()
            queue(args.resume)
    except BaseException as error:
        common.append(STATE / 'failures.jsonl', {'at': common.timestamp(), 'error': repr(error), 'traceback': traceback.format_exc()})
        common.status('failed', error=repr(error))
        raise
    finally:
        stop.set()
        monitor.join(timeout=2)


if __name__ == '__main__':
    main()

import argparse
from collections import Counter
import copy
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
from pathlib import Path
import threading
import time
import traceback

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional
from torch.utils.data import DataLoader, Dataset

import training_pool_v7 as pool
from mechanism_v8_models import final_head, model_for


ROOT = pool.ROOT
STATE = ROOT / 'research/mechanism_v8_20261129'
MANIFEST = pool.MANIFEST
VARIANTS = ('FRB68', 'FN68', 'AN68', 'FGN_FN', 'FGN_AN')
RUNS = {name: ROOT / f'runs/V8_{name}_s17' for name in VARIANTS}
shared, bridge, runtime = pool.shared, pool.bridge, pool.runtime
require, table, save_json, read_csv = pool.require, pool.table, pool.save_json, pool.read_csv
normalized = pool.experiment.normalized


def event(name, **values):
    value = {'event': name, 'at': bridge.timestamp(), **values}
    bridge.append_json(STATE / 'events.jsonl', value)
    print(json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True)


def status(phase, **values):
    save_json(STATE / 'status.json', {'phase': phase, 'at': bridge.timestamp(), 'pid': __import__('os').getpid(), **values})


def subset(rows, count):
    return [row for label in (0, 1) for row in sorted(
        [row for row in rows if int(row['label']) == label],
        key=lambda row: hashlib.sha256(f'17|{row["image_id"]}|V8-fit-probe'.encode()).digest())[:count]]


class ProbeImages(Dataset):
    def __init__(self, rows):
        self.rows = rows
        metadata = bridge.load_json(bridge.current.STATE / 'train_metadata.json')['records']
        self.indices = {row['image_id']: index for index, row in enumerate(metadata)}
        self.array = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        if self.array is None:
            self.array = np.load(bridge.current.CACHE, mmap_mode='r')
        pixels = np.array(self.array[self.indices[row['image_id']]], copy=True)
        return {'images': runtime.to_tensor(Image.fromarray(pixels)).unsqueeze(0),
                'label': int(row['label']), 'image_id': row['image_id'], 'group_id': row['group_id'],
                'condition': 'raw', 'small_image': False, 'input_upsampled': False}


def loader(dataset, sampler=None, batch_size=16):
    return shared.loader(dataset, sampler=sampler, batch_size=batch_size)


def fit_rows():
    return bridge.current.read_split(MANIFEST, 'train')


def collect_features(model, batches):
    model.eval()
    model.collect_features = True
    features, logits, identities, labels = [], [], [], []
    with bridge.inference_settings(), torch.inference_mode():
        for batch in batches:
            for start in range(0, len(batch['image_ids']), 8):
                values = model(normalized(batch['images'][start:start + 8].cuda())).flatten()
                features.append(model.probe_features)
                logits.extend(values.cpu().tolist())
            identities.extend(batch['image_ids'])
            labels.extend(batch['labels'].tolist())
    model.collect_features = False
    return identities, np.asarray(labels, dtype=np.int64), torch.cat(features).numpy(), np.asarray(logits)


def initialize_scale(model, batches):
    if model.norm_mode == 'linear':
        return {'mode': 'linear', 'feature_radius': 1.0, 'weight_radius': 1.0}
    random_state = bridge.legacy.rng_state()
    identities, labels, features, logits = collect_features(model, batches)
    feature_radius = float(np.linalg.norm(features, axis=1).mean())
    weight_radius = float(final_head(model).weight.detach().float().norm())
    require(feature_radius > 1e-6 and weight_radius > 1e-6, 'Degenerate initial norm')
    model.feature_radius.fill_(feature_radius)
    model.weight_radius.fill_(weight_radius)
    bridge.legacy.restore_rng(random_state)
    return {'mode': model.norm_mode, 'feature_radius': feature_radius, 'weight_radius': weight_radius,
            'fit_probe_images': len(identities), 'fit_probe_ID_sha256': hashlib.sha256('\n'.join(identities).encode()).hexdigest(),
            'uses_development_or_test': False, 'initial_scale_is_frozen': True}


def predict(model, batches, forward_batch=8):
    return pool.predict(model, batches, forward_batch)


def optimizer_for(model):
    if model.family == 'ferret':
        return torch.optim.Adam(model.parameters(), lr=2e-4, betas=(0.937, 0.999), weight_decay=5e-4)
    return torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)


def rate_for(model, config, step):
    return 2e-4 if model.family == 'ferret' else shared.rate_for(config, step)


def train_step(model, optimizer, batch, rate, step):
    model.train()
    for group in optimizer.param_groups:
        group['lr'] = rate
    optimizer.zero_grad(set_to_none=True)
    images, labels = batch['images'].cuda(non_blocking=True), batch['labels'].cuda(non_blocking=True)
    microbatch = 32 if model.family == 'ferret' else 8
    outputs, loss_sum = [], 0.0
    for start in range(0, len(labels), microbatch):
        model.context(batch['image_ids'][start:start + microbatch], step)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            values = model(normalized(images[start:start + microbatch])).flatten()
            loss = functional.binary_cross_entropy_with_logits(values.float(), labels[start:start + microbatch], reduction='sum') / len(labels)
        require(bool(torch.isfinite(loss)), 'Nonfinite training loss')
        loss.backward()
        loss_sum += float(loss.detach())
        outputs.append(values.detach().float().cpu())
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf') if model.family == 'ferret' else 10,
                                         error_if_nonfinite=True)
    optimizer.step()
    return loss_sum, float(norm), torch.cat(outputs)


def update_ema(ema, model, step):
    shared.update_ema(ema, model, step)
    with torch.no_grad():
        for target, source in zip(ema.buffers(), model.buffers()):
            target.copy_(source)


def calibration_batches(rows):
    selected = subset(rows, 256)
    positions = {row['image_id']: index for index, row in enumerate(rows)}
    by_label = [[row for row in selected if int(row['label']) == label] for label in (0, 1)]
    keys = []
    for batch in range(16):
        entries = []
        for label in (0, 1):
            order = runtime.sample_rng(17, 0, batch, 19200 + label).permutation(16)
            for offset, condition in enumerate(order):
                row = by_label[label][batch * 16 + offset]
                entries.append((positions[row['image_id']], 0, batch, bridge.history.QUOTA[int(condition)], 512, 0))
        keys.append(entries)
    dataset = pool.TrainingImages(rows, 'FRB68')
    batches = DataLoader(dataset, batch_sampler=keys, num_workers=0, collate_fn=pool.collate)
    return selected, batches


def reestimate_bn(model, batches):
    result = copy.deepcopy(model).eval()
    modules = [module for module in result.modules() if isinstance(module, nn.BatchNorm2d)]
    require(modules, 'BN recalibration requested on a non-BN model')
    for module in modules:
        module.reset_running_stats()
        module.momentum = None
        module.train()
    seen = []
    with bridge.inference_settings(), torch.no_grad():
        for batch in batches:
            require(len(batch['image_ids']) == 32, 'BN calibration batch must contain32 originals')
            result(normalized(batch['images'].cuda()))
            seen.extend(batch['image_ids'])
    result.eval()
    require(len(seen) == len(set(seen)) == 512, 'BN calibration ownership mismatch')
    return result


def sources():
    files = [Path(__file__), ROOT / 'scripts/mechanism_v8_models.py', ROOT / 'scripts/mechanism_v8_diagnose.py',
             ROOT / 'scripts/mechanism_v8_post.py', STATE / '6-8小时实验方案.md', MANIFEST]
    old = bridge.load_json(pool.STATE / 'contract.json')['source_hashes']
    files.extend(ROOT / path for path in old)
    return {str(path.relative_to(ROOT)): runtime.file_sha256(path) for path in dict.fromkeys(files)}


def configuration(variant):
    contract = bridge.load_json(STATE / 'contract.json')
    require(sources() == contract['source_hashes'], 'Frozen V8 sources changed')
    parent = bridge.load_json(pool.RUNS['F1' if variant.startswith('F') and variant != 'FN68' else 'B0'] / 'config.json')
    ferret = variant in ('FRB68', 'FGN_FN', 'FGN_AN')
    if not ferret:
        parent = bridge.load_json(pool.RUNS['B0'] / 'config.json')
    return {**parent, 'run_id': RUNS[variant].name, 'variant': variant, 'seed': 17,
            'execution_stop_updates': 7000, 'training_originals': 6800, 'development_originals': 1200,
            'source_and_dataset_hashes': contract['source_hashes'], 'head_norm_mode': 'feature' if variant in ('FN68', 'FGN_FN') else 'angle' if variant in ('AN68', 'FGN_AN') else 'linear',
            'normalization': 'BatchNorm2d' if variant == 'FRB68' else 'GroupNorm8' if ferret else 'GroupNorm32',
            'model': 'ferret' if ferret else 'NPR', 'microbatch': 32 if ferret else 8,
            'BN_primary_protocol': 'fit512_reestimated' if variant == 'FRB68' else None,
            'initialization': 'random_seed17_no_checkpoint', 'pretrained': False, 'threshold': 0.5,
            'method_definition': 'research/mechanism_v8_20261129/6-8小时实验方案.md'}


def remaining_seconds():
    budget = bridge.load_json(STATE / 'budget.json')
    return (datetime.fromisoformat(budget['deadline_UTC']) - datetime.now(timezone.utc)).total_seconds()


def prepare():
    require(not any((folder / 'config.json').exists() for folder in RUNS.values()), 'V8 formal trajectories already exist')
    require(bridge.load_json(STATE / 'D0/verification.json')['passed'], 'Complete D0 before preflight')
    previous_sources = bridge.load_json(pool.STATE / 'contract.json')['source_hashes']
    require(all(runtime.file_sha256(ROOT / name) == digest for name, digest in previous_sources.items()), 'Parent sources changed')
    rows = fit_rows()
    development, panel = bridge.panels()
    tests = read_csv(bridge.current.STATE / 'test_manifest.csv')
    require([len(rows), len(development), len(tests)] == [6800, 1200, 1000], 'Dataset role count differs')
    require(not ({row['image_id'] for row in rows} & {row['image_id'] for row in development + tests}), 'Role leakage')
    table(STATE / 'planned_sampling.csv', read_csv(pool.STATE / 'planned_sampling.csv'))
    probe = loader(ProbeImages(subset(rows, 128)))
    selected_calibration, calibration = calibration_batches(rows)
    table(STATE / 'BN_calibration_IDs.csv', selected_calibration)
    contract = {'authorized': True, 'seed': 17, 'core': ['FRB68', 'FN68', 'AN68'], 'conditional': ['FGN_FN', 'FGN_AN'],
                'source_hashes': sources(), 'training_pool': 6800, 'development': 1200, 'updates_per_model': 7000,
                'threshold': 0.5, 'no_test_training': True, 'automatic_upload': False,
                'BN_calibration_images': 512, 'budget': bridge.load_json(STATE / 'budget.json')}
    save_json(STATE / 'contract.json', contract)
    import shutil
    for name in contract['source_hashes']:
        destination = STATE / 'source' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, destination)
    sampler = pool.StreamSampler(rows)
    dataset = pool.TrainingImages(rows, 'FN68')
    batch = pool.collate([dataset[key] for key in next(iter(sampler))])
    checks, initial_hashes, scales = [], {}, {}
    for variant in VARIANTS:
        status('preflight', variant=variant)
        bridge.current.setup()
        model = model_for(variant).cuda()
        baseline = None
        if variant in ('FN68', 'AN68'):
            bridge.current.setup()
            baseline = pool.model_for('B0').cuda()
        elif variant in ('FRB68', 'FGN_FN', 'FGN_AN'):
            bridge.current.setup()
            baseline = pool.model_for('F1').cuda()
        expected = dict(baseline.named_parameters())
        require(all(name in expected and torch.equal(parameter, expected[name]) for name, parameter in model.named_parameters()),
                'Public initial parameters differ')
        del baseline
        scales[variant] = initialize_scale(model, probe)
        initial_hashes[variant] = bridge.legacy.state_hash(model)
        if variant == 'AN68':
            bridge.current.setup()
            first = model_for('FN68').cuda().eval()
            first.load_state_dict(model.state_dict())
            model.eval()
            with bridge.inference_settings(), torch.no_grad():
                images = normalized(batch['images'][:8].cuda())
                maximum_error = float((first(images) - model(images)).abs().max())
            require(maximum_error <= 1e-5, 'Initial feature/angle head outputs differ')
            del first, images
        optimizer = optimizer_for(model)
        rate = 2e-4 if model.family == 'ferret' else 1e-5
        first = train_step(model, optimizer, batch, rate, 0)
        saved = {'model': bridge.state_cpu(model), 'optimizer': copy.deepcopy(optimizer.state_dict()), 'rng': bridge.legacy.rng_state()}
        path = STATE / f'preflight/{variant}_recovery.pt'
        shared.checkpoint(path, saved)
        restored = torch.load(path, map_location='cpu', weights_only=False)
        second = train_step(model, optimizer, batch, rate, 1)
        expected_state = bridge.legacy.state_hash(model)
        model.load_state_dict(restored['model'])
        optimizer.load_state_dict(restored['optimizer'])
        bridge.legacy.restore_rng(restored['rng'])
        replay = train_step(model, optimizer, batch, rate, 1)
        require(second[:2] == replay[:2] and torch.equal(second[2], replay[2]), 'V8 exact recovery output differs')
        require(bridge.legacy.state_hash(model) == expected_state, 'V8 optimizer recovery state differs')
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        require(all(first_value.data_ptr() != second_value.data_ptr() for first_value, second_value in zip(model.parameters(), ema.parameters())),
                'EMA shares mutable storage')
        if variant == 'FRB68':
            before = bridge.legacy.state_hash(model)
            calibrated = reestimate_bn(model, calibration)
            require(bridge.legacy.state_hash(model) == before, 'BN recalibration mutated the training model')
            require(all(not module.training for module in calibrated.modules()), 'BN recalibration left training mode')
            require(all(int(module.num_batches_tracked) == 16 for module in calibrated.modules() if isinstance(module, nn.BatchNorm2d)),
                    'BN calibration batch count differs')
            del calibrated
        checks.append({'variant': variant, 'passed': True, 'resume_exact': True, 'first_loss': first[0],
                       'gradient_norm': first[1], 'preflight_updates': 3,
                       'public_initial_parameters_match_parent': True,
                       'fit_only_scale': scales[variant]})
        save_json(STATE / 'preflight_progress.json', {'checks': checks})
        del model, ema, optimizer, saved, restored
        gc.collect()
        torch.cuda.empty_cache()
    save_json(STATE / 'preflight.json', {'passed': True, 'checks': checks, 'initial_hashes': initial_hashes,
              'scales': scales, 'preflight_updates': 15, 'formal_training_uses_preflight_weights': False,
              'BN_calibration_training_only': True, 'initial_FN_AN_equivalence_max_error': maximum_error})
    del probe, calibration, batch, dataset
    gc.collect()
    torch.cuda.empty_cache()
    status('preflight_completed')
    event('preflight_completed', models=len(checks), preflight_updates=15)


def evaluate_state(variant, kind, model, block, config, config_hash, dev_loader, daily_loader,
                   test_loader, development, panel_ids, template):
    target = RUNS[variant]
    source = target / f'checkpoints/{kind}/epoch{block:03d}.pt'
    payload = {'model': bridge.state_cpu(model), 'kind': kind, 'epoch': block, 'global_step': block * 175,
               'evaluation_unit': '175_update_block', 'config': config, 'configuration_sha256': config_hash,
               'EMA_active': kind.startswith('ema') and block > 5}
    require(all(bool(torch.isfinite(value).all()) for value in payload['model'].values()), 'Nonfinite state')
    shared.checkpoint(source, payload)
    checkpoint_hash, model_hash = runtime.file_sha256(source), bridge.digest(payload['model'])
    status('development_evaluation', variant=variant, evaluation_block=block, kind=kind, global_step=block * 175)
    native = predict(model, dev_loader)
    processed = predict(model, daily_loader) if block in runtime.PANEL_EPOCHS else []
    diagnostics = [row for row in native if row['image_id'] in panel_ids] + processed
    status('test_inference', variant=variant, evaluation_block=block, kind=kind, global_step=block * 175)
    tests = predict(model, test_loader)
    require([row['image_id'] for row in native] == [row['image_id'] for row in development], 'V8 development IDs changed')
    shared.check_test(tests, template)
    for name, values in [('dev', native), ('diagnostics', diagnostics), ('test', tests)]:
        table(target / f'{name}/{kind}/epoch{block:03d}.csv', values)
    conditions = {condition: shared.independent_metrics([row for row in diagnostics if row['condition'] == condition])
                  for condition in dict.fromkeys(row['condition'] for row in diagnostics)}
    boundary = float(np.mean([conditions[condition]['bce'] for condition in shared.BOUNDARIES])) if block in runtime.PANEL_EPOCHS else None
    metrics = {'dev': shared.independent_metrics(native), 'conditions': conditions, 'boundary_bce': boundary,
               'model_state_sha256': model_hash, 'checkpoint_sha256': checkpoint_hash}
    save_json(target / f'verification/{kind}/epoch{block:03d}.json', {'passed': True, 'variant': variant, 'kind': kind,
              'epoch': block, 'checkpoint_sha256': checkpoint_hash, 'model_state_sha256': model_hash,
              'configuration_sha256': config_hash, 'test_predictions_sha256': runtime.file_sha256(target / f'test/{kind}/epoch{block:03d}.csv'),
              'test_labels_available': False, 'threshold': 0.5})
    return metrics, tests, payload['model']


def train(variant, resume=False):
    target = RUNS[variant]
    if (target / 'result.json').exists():
        return True
    config = configuration(variant)
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    require(resume or not (target / 'config.json').exists(), 'Existing V8 run requires --resume')
    target.mkdir(parents=True, exist_ok=True)
    bridge.current.setup()
    model = model_for(variant).cuda()
    rows = fit_rows()
    probe_loader = loader(ProbeImages(subset(rows, 128)))
    scale = initialize_scale(model, probe_loader)
    preflight = bridge.load_json(STATE / 'preflight.json')
    require(scale == preflight['scales'][variant], 'Initial fit-only scale differs')
    require(bridge.legacy.state_hash(model) == preflight['initial_hashes'][variant], 'V8 formal initialization differs')
    del probe_loader
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = optimizer_for(model)
    development, panel = bridge.panels()
    panel_ids = {row['image_id'] for row in panel}
    sampler = pool.StreamSampler(rows)
    training_loader = loader(pool.TrainingImages(rows, variant), sampler=sampler)
    training_loader.collate_fn = pool.collate
    dev_loader = loader(shared.LabeledEvaluation([(row, 'raw') for row in development]))
    daily_loader = loader(shared.LabeledEvaluation([(row, condition) for condition in shared.BOUNDARIES for row in panel]))
    test_loader = loader(bridge.full.FullTest(read_csv(bridge.current.STATE / 'test_manifest.csv')))
    calibration = calibration_batches(rows)[1] if variant == 'FRB68' else None
    template = read_csv(runtime.DATA / 'sample_submission.csv')
    incumbent = shared.numeric(read_csv(ROOT / 'research/next_round_v3_20261126/delivery/GJ/all_epochs/epoch034/test_predictions.csv'))
    start, step, offset = 0, 0, 0.0
    records = bridge.read_metrics(target / 'metrics.jsonl') if (target / 'metrics.jsonl').exists() else []
    if resume and (target / 'last.pt').exists():
        saved = torch.load(target / 'last.pt', map_location='cpu', weights_only=False)
        require(saved['configuration_sha256'] == config_hash, 'V8 recovery configuration differs')
        model.load_state_dict(saved['model'])
        ema.load_state_dict(saved['ema'])
        optimizer.load_state_dict(saved['optimizer'])
        training_loader.generator.set_state(saved['loader_rng'])
        bridge.legacy.restore_rng(saved['rng'])
        start, step, offset = saved['epoch'], saved['global_step'], saved['wall_seconds']
        if len(records) == start - 1:
            bridge.append_json(target / 'metrics.jsonl', saved['record'])
            records.append(saved['record'])
        require(len(records) == start and step == start * 175, 'V8 recovery step differs')
        del saved
    else:
        require(not records, 'V8 metrics without recoverable state')
        save_json(target / 'config.json', config)
        save_json(target / 'environment.json', {'python': __import__('sys').executable, 'torch': torch.__version__,
                  'GPU': torch.cuda.get_device_name(0), 'initial_weights_sha256': bridge.legacy.state_hash(model),
                  'initial_fit_scale': scale, 'configuration_sha256': config_hash})
    kinds = ('raw_originalBN', 'ema_originalBN', 'raw', 'ema') if variant == 'FRB68' else ('raw', 'ema')
    previous = {kind: shared.numeric(read_csv(target / f'test/{kind}/epoch{start:03d}.csv')) if start else None for kind in kinds}
    summaries = read_csv(target / 'test_epoch_distribution.csv') if (target / 'test_epoch_distribution.csv').exists() else []
    summaries = [row for row in summaries if int(row['epoch']) <= start]
    expected_orders = {int(row['epoch']): row['sample_order_sha256'] for row in read_csv(STATE / 'planned_sampling.csv')}
    started = time.monotonic()
    event('training_started', variant=variant, start_block=start, unique_fit=6800, formal_update_budget=7000)
    with runtime.run_lock(target):
        for block_index in range(start, 40):
            if remaining_seconds() < 180:
                status('budget_stopped_with_recovery', variant=variant, evaluation_block=block_index, global_step=step)
                return False
            block, block_started = block_index + 1, time.monotonic()
            sampler.epoch = block_index
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            total_loss, correct, count, max_gradient = 0.0, 0, 0, 0.0
            exposure = []
            for batch_index, batch in enumerate(training_loader):
                rate = rate_for(model, config, step)
                loss, gradient, logits = train_step(model, optimizer, batch, rate, step)
                step += 1
                update_ema(ema, model, step)
                total_loss += loss * len(batch['labels'])
                correct += int(((logits >= 0) == (batch['labels'] >= 0.5)).sum())
                count += len(batch['labels'])
                max_gradient = max(max_gradient, gradient)
                entries = pool.experiment.expose_rows(batch, block, batch_index + 1)
                for index, row in enumerate(entries):
                    row.update(data_epoch=batch['data_epoch'][index], data_epoch_batch=batch['data_epoch_batch'][index])
                exposure.extend(entries)
                if batch_index % 10 == 0:
                    status('training', variant=variant, evaluation_block=block, global_step=step,
                           batch=batch_index + 1, latest_loss=loss)
                if block == 1 and batch_index == 0:
                    save_json(target / 'first_batch_review.json', {'passed': True, 'loss': loss, 'gradient': gradient,
                              'class_counts': dict(Counter(batch['labels'].tolist())), 'JPEG_counts': dict(Counter(batch['condition']))})
                    event('first_batch_checked', variant=variant, loss=loss, gradient=gradient)
            require(count == 5600 and step == block * 175 and sampler.fingerprint() == expected_orders[block], 'V8 exposure/order changed')
            table(target / f'exposure/epoch{block:03d}.csv', exposure)
            record = {'variant': variant, 'epoch': block, 'evaluation_unit': '175_update_block', 'global_step': step,
                      'at': bridge.timestamp(), 'train_images': count, 'data_passes_by_exposure': step * 32 / 6800,
                      'train_bce': total_loss / count, 'train_accuracy': correct / count, 'learning_rate': rate,
                      'gradient_norm_max': max_gradient, 'EMA_active': block > 5,
                      'sample_order_sha256': sampler.fingerprint(), 'weights': {}}
            evaluation_states, references = {}, {}
            for kind in kinds:
                source_model = ema if kind.startswith('ema') else model
                evaluated = reestimate_bn(source_model, calibration) if variant == 'FRB68' and kind in ('raw', 'ema') else source_model
                metrics, tests, saved_state = evaluate_state(variant, kind, evaluated, block, config, config_hash,
                                                           dev_loader, daily_loader, test_loader, development, panel_ids, template)
                record['weights'][kind] = metrics
                evaluation_states[kind] = saved_state
                protocol = 'originalBN' if kind.endswith('originalBN') else 'primary'
                if kind.startswith('raw'):
                    references[protocol] = tests
                summary = shared.test_summary(variant, kind, block, tests, previous[kind], references[protocol], incumbent)
                summary.update(evaluation_unit='175_update_block', global_step=step, dev_accuracy=metrics['dev']['accuracy'],
                               dev_bce=metrics['dev']['bce'], dev_auc=metrics['dev']['auc'], boundary_bce=metrics['boundary_bce'],
                               train_accuracy=record['train_accuracy'], train_bce=record['train_bce'])
                summaries.append(summary)
                previous[kind] = tests
                if evaluated is not source_model:
                    del evaluated
                    torch.cuda.empty_cache()
            record.update(epoch_seconds=time.monotonic() - block_started, wall_seconds=offset + time.monotonic() - started,
                          peak_gpu_GiB=torch.cuda.max_memory_allocated() / 1024 ** 3)
            full_state = {'model': bridge.state_cpu(model), 'ema': bridge.state_cpu(ema), 'optimizer': optimizer.state_dict(),
                          'evaluation_states': evaluation_states, 'rng': bridge.legacy.rng_state(),
                          'loader_rng': training_loader.generator.get_state(), 'epoch': block, 'global_step': step,
                          'configuration_sha256': config_hash, 'wall_seconds': record['wall_seconds'], 'record': record}
            shared.checkpoint(target / 'last.pt', full_state)
            bridge.append_json(target / 'metrics.jsonl', record)
            records.append(record)
            table(target / 'test_epoch_distribution.csv', summaries)
            shared.metrics_table(target, records)
            status('block_complete', variant=variant, evaluation_block=block, global_step=step,
                   raw_dev=record['weights']['raw']['dev'], EMA_dev=record['weights']['ema']['dev'],
                   raw_predicted_AI=sum(row['prediction'] for row in previous['raw']),
                   EMA_predicted_AI=sum(row['prediction'] for row in previous['ema']))
            if block == 1:
                save_json(target / 'first_epoch_review.json', {'passed': True, 'updates': step, 'dev_rows': 1200, 'test_rows': 1000,
                          'BN_protocols_separated': variant == 'FRB68'})
            event('block_complete', variant=variant, block=block, global_step=step,
                  raw_dev_accuracy=record['weights']['raw']['dev']['accuracy'], EMA_dev_accuracy=record['weights']['ema']['dev']['accuracy'],
                  raw_AI=sum(row['prediction'] for row in previous['raw']), EMA_AI=sum(row['prediction'] for row in previous['ema']))
            del full_state, evaluation_states
    save_json(target / 'result.json', {'completed': True, 'evaluation_blocks': 40, 'global_step': step,
              'unique_training_pool': 6800, 'competition_accuracy': None})
    del model, ema, optimizer, training_loader, dev_loader, daily_loader, test_loader, calibration
    gc.collect()
    torch.cuda.empty_cache()
    return True


def monitor(stop):
    while not stop.wait(1200):
        snapshot = bridge.load_json(STATE / 'status.json') if (STATE / 'status.json').exists() else {}
        try:
            import subprocess
            gpu = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits'],
                                 capture_output=True, text=True, timeout=10, creationflags=subprocess.CREATE_NO_WINDOW)
            snapshot['GPU'] = gpu.stdout.strip()
        except Exception as error:
            snapshot['GPU_probe_error'] = repr(error)
        snapshot.update(at=bridge.timestamp(), monitor_every_seconds=1200)
        save_json(STATE / 'monitor_latest.json', snapshot)
        bridge.append_json(STATE / 'monitor_20min.jsonl', snapshot)
        event('monitor_20min', snapshot=snapshot)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('prepare', 'queue', 'finalize', 'report'))
    parser.add_argument('--variants', nargs='+', choices=VARIANTS, default=['FRB68', 'FN68', 'AN68'])
    parser.add_argument('--resume', action='store_true')
    arguments = parser.parse_args()
    STATE.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    thread = threading.Thread(target=monitor, args=(stop,), daemon=True)
    thread.start()
    try:
        if arguments.command == 'prepare':
            prepare()
        elif arguments.command == 'queue':
            with runtime.run_lock(STATE / 'queue'):
                require((STATE / 'preflight.json').exists(), 'V8 preflight is missing')
                for variant in arguments.variants:
                    if not train(variant, arguments.resume):
                        return
                    from mechanism_v8_post import finalize
                    finalize(variant)
                status('requested_batch_completed', completed_variants=arguments.variants)
        else:
            from mechanism_v8_post import finalize, report
            if arguments.command == 'finalize':
                for variant in arguments.variants:
                    finalize(variant)
            report()
    except BaseException as error:
        failure = {'at': bridge.timestamp(), 'command': arguments.command, 'error': repr(error), 'traceback': traceback.format_exc()}
        bridge.append_json(STATE / 'failures.jsonl', failure)
        save_json(STATE / 'failure_latest.json', failure)
        status('failed', error=repr(error))
        raise
    finally:
        stop.set()
        thread.join(timeout=2)


if __name__ == '__main__':
    main()

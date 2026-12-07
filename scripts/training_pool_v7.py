import argparse
from collections import Counter
import copy
import gc
import hashlib
import json
from pathlib import Path
import threading
import time
import traceback

import numpy as np
import torch

import exploration_v6 as experiment
from exploration_v6_models import Context


ROOT = experiment.ROOT
STATE = ROOT / 'research/training_pool_v7_20261128'
MANIFEST = ROOT / 'splits/ai_detection_pool6800_20261128/manifest.csv'
OLD_MANIFEST = ROOT / 'splits/ai_detection_20261125/manifest.csv'
VARIANTS = ('B0', 'M1', 'F1', 'R0', 'R1', 'M2', 'M2D', 'R2')
RUNS = {variant: ROOT / f'runs/P68_{variant}_s17' for variant in VARIANTS}
runtime = experiment.runtime
shared = experiment.shared
bridge = experiment.bridge
require = experiment.require
read_csv = experiment.read_csv
table = experiment.table
save_json = experiment.save_json
BASE_PREDICT = runtime.predict


class Baseline(shared.PhaseNPR, Context):
    def __init__(self):
        super().__init__()
        self.set_context_defaults('B0')


def model_for(variant):
    return Baseline() if variant == 'B0' else experiment.model_for(variant)


class StreamSampler:
    def __init__(self, rows):
        self.rows = rows
        self.indices = [np.array([index for index, row in enumerate(rows) if int(row['label']) == label]) for label in (0, 1)]
        require([len(indices) for indices in self.indices] == [3400, 3400], 'Expected 6800 balanced training images')
        self.epoch = 0
        self.cycles = {}

    def cycle(self, index):
        if index not in self.cycles:
            random = experiment.runtime.sample_rng(17, index, 0, 101)
            self.cycles[index] = [random.permutation(indices) for indices in self.indices]
        return self.cycles[index]

    def __len__(self):
        return 175

    def __iter__(self):
        for offset in range(175):
            global_step = self.epoch * 175 + offset
            data_epoch, position = divmod(global_step, 213)
            orders = self.cycle(data_epoch)
            for_label = []
            conditions = []
            for label in (0, 1):
                selected = orders[label][position * 16:position * 16 + 16].tolist()
                if len(selected) < 16:
                    selected += orders[label][:16 - len(selected)].tolist()
                require(len(set(selected)) == 16, 'Duplicate ID within balanced batch')
                for_label.extend(selected)
                permutation = runtime.sample_rng(17, data_epoch, position, 9200 + label).permutation(16)
                conditions.extend(bridge.history.QUOTA[int(index)] for index in permutation)
            yield [(int(index), data_epoch, position, condition, 512, 0) for index, condition in zip(for_label, conditions)]

    def fingerprint(self):
        values = np.array([key[0] for batch in self for key in batch], dtype=np.int64)
        return hashlib.sha256(values.tobytes()).hexdigest()


class TrainingImages(experiment.TrainingImages):
    def __getitem__(self, key):
        result = super().__getitem__(key)
        result['data_epoch'] = key[1] + 1
        result['data_epoch_batch'] = key[2] + 1
        return result


def collate(items):
    result = experiment.collate(items)
    result['data_epoch'] = [item['data_epoch'] for item in items]
    result['data_epoch_batch'] = [item['data_epoch_batch'] for item in items]
    return result


def predict(model, batches, forward_batch=8, capture=False):
    rows = BASE_PREDICT(model, batches, min(forward_batch, 8), capture)
    for row in rows:
        row['model_input_views'] = 2 if model.variant.startswith('R') else 1
    torch.cuda.empty_cache()
    return rows


def sources():
    files = [Path(__file__), ROOT / 'scripts/training_pool_v7_report.py', ROOT / 'scripts/exploration_v6.py',
             ROOT / 'scripts/exploration_v6_models.py', ROOT / 'scripts/methods_v5.py',
             ROOT / 'scripts/optimization_v4.py', ROOT / 'scripts/next_round_v3.py',
             ROOT / 'scripts/processing_bridge_v2.py', ROOT / 'scripts/history_control_v1.py',
             ROOT / 'scripts/updated_competition.py', MANIFEST, STATE / '数据利用修订方案.md']
    files += sorted((ROOT / 'src').rglob('*.py'))
    return {str(path.relative_to(ROOT)): runtime.file_sha256(path) for path in files}


def configuration(variant):
    contract = bridge.load_json(STATE / 'contract.json')
    require(contract['source_hashes'] == sources(), 'Pool protocol sources changed')
    parent = bridge.load_json(shared.INCUMBENT / 'config.json')
    result = {**parent, 'run_id': RUNS[variant].name, 'variant': variant,
              'model': 'ferretnet_s_median3_GN8' if variant == 'F1' else 'npr_GN32',
              'manifest': str(MANIFEST.relative_to(ROOT)), 'training_originals': 6800, 'development_originals': 1200,
              'source_and_dataset_hashes': contract['source_hashes'], 'initialization': 'random_seed17_no_checkpoint',
              'execution_stop_updates': 7000, 'evaluation_blocks': 40, 'updates_per_block': 175,
              'legacy_epoch_field_means': 'update_block_not_full_data_epoch', 'updates_per_data_epoch': 213,
              'padded_exposures_per_data_epoch': 6816, 'unique_originals_per_data_epoch': 6800,
              'EMA': {'start_step': 875, 'beta': shared.BETA, 'half_life_updates': 175},
              'monitor_every_seconds': 1200, 'monitor_every_epochs': None, 'pretrained': False,
              'microbatch': 32 if variant == 'F1' else 8, 'inference_forward_batch': 8,
              'model_input_views': 2 if variant.startswith('R') else 1,
              'paired_quality': 85 if variant.startswith('R') else None,
              'selection_rule': 'raw_EMA_nativeBCE_preliminary;curve_and_processing_review_before_feedback',
              'method_definition': str((STATE / '数据利用修订方案.md').relative_to(ROOT))}
    if variant == 'F1':
        result.update(optimizer='Adam', learning_rate=2e-4, weight_decay=5e-4, Adam_betas=[0.937, 0.999],
                      schedule='fixed_author_LR', warmup_epochs=0, clip_gradient=None)
    return result


runtime.STATE = STATE
runtime.RUNS = RUNS
runtime.VARIANTS = VARIANTS
runtime.MethodDetector = model_for
runtime.normalized = experiment.normalized
runtime.predict = predict
runtime.configuration = configuration
bridge.current.MANIFEST = MANIFEST


def prepare():
    require(not any((target / 'config.json').exists() for target in RUNS.values()), 'Pool trajectory already exists')
    original = read_csv(OLD_MANIFEST)
    modified = [{**row, 'original_split': row['split'], 'split': 'dev' if row['split'] == 'dev' else 'train'} for row in original]
    if MANIFEST.exists():
        require(read_csv(MANIFEST) == modified, 'Existing 6800 manifest changed')
    else:
        table(MANIFEST, modified)
    fit = bridge.current.read_split(MANIFEST, 'train')
    dev, panel = bridge.panels()
    tests = read_csv(bridge.current.STATE / 'test_manifest.csv')
    require([len(fit), len(dev), len(tests)] == [6800, 1200, 1000], 'Role counts differ')
    require([row['image_id'] for row in dev] == [row['image_id'] for row in original if row['split'] == 'dev'], 'Development IDs changed')
    require(not ({row['image_id'] for row in fit} & {row['image_id'] for row in dev + tests}), 'ID leakage')
    groups = {}
    for row in modified:
        require(groups.setdefault(row['group_id'], row['split']) == row['split'], 'Group leakage')
    sampler = StreamSampler(fit)
    coverage = Counter()
    added = {row['image_id'] for row in fit if row['original_split'] == 'audit'}
    expected_orders = []
    first_cycle = []
    for block in range(40):
        sampler.epoch = block
        expected_orders.append({'epoch': block + 1, 'sample_order_sha256': sampler.fingerprint()})
        for keys in sampler:
            for label in (0, 1):
                counts = Counter(bridge.effective_condition('J0', key[3]) for key in keys if int(fit[key[0]]['label']) == label)
                require(counts == {'raw': 6, 'JPEG95': 2, 'JPEG75': 8}, 'Per-class JPEG quota differs')
            for key in keys:
                coverage[fit[key[0]]['image_id']] += 1
                if key[1] == 0:
                    first_cycle.append(fit[key[0]]['image_id'])
    require(len(set(first_cycle)) == 6800 and len(first_cycle) == 6816, 'Full-cycle coverage differs')
    require(len(coverage) == 6800 and added.issubset(coverage), 'Some training images never sampled')
    require(sum(coverage.values()) == 224000, 'Matched update exposure differs')
    table(STATE / 'planned_sampling.csv', expected_orders)
    table(STATE / 'planned_image_exposure.csv', [{'image_id': row['image_id'], 'label': int(row['label']),
          'original_split': row['original_split'], 'planned_exposures': coverage[row['image_id']]} for row in fit])
    bridge.current.setup()
    parent = shared.PhaseNPR().state_dict()
    bridge.current.setup()
    model = model_for('B0').cuda()
    require(all(torch.equal(model.state_dict()[name].cpu(), value) for name, value in parent.items()), 'Matched initial weights differ')
    initial = bridge.legacy.state_hash(model)
    sampler.epoch = 0
    keys = next(iter(sampler))
    dataset = TrainingImages(fit, 'B0')
    batch = collate([dataset[key] for key in keys])
    optimizer = experiment.optimizer_for(model)
    first = experiment.train_step(model, optimizer, batch, 1e-5, 0)
    saved = {'model': bridge.state_cpu(model), 'optimizer': copy.deepcopy(optimizer.state_dict()), 'rng': bridge.legacy.rng_state()}
    shared.checkpoint(STATE / 'preflight/recovery.pt', saved)
    second = experiment.train_step(model, optimizer, batch, 1e-5, 1)
    expected = bridge.legacy.state_hash(model)
    model.load_state_dict(saved['model'])
    optimizer.load_state_dict(saved['optimizer'])
    bridge.legacy.restore_rng(saved['rng'])
    replay = experiment.train_step(model, optimizer, batch, 1e-5, 1)
    require(bridge.legacy.state_hash(model) == expected and second[:2] == replay[:2] and torch.equal(second[2], replay[2]), 'Exact update recovery differs')
    snapshot = torch.load(shared.RUNS['E0'] / 'checkpoints/raw/epoch034.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(snapshot['model'])
    loader = shared.loader(experiment.EvaluationImages([(row, 'raw') for row in dev[:8]]), batch_size=8)
    observed = predict(model, loader, 4)
    reference = {row['image_id']: row for row in shared.numeric(read_csv(shared.RUNS['E0'] / 'dev/raw/epoch034.csv'))}
    maximum_error = max(abs(row['logit'] - reference[row['image_id']]['logit']) for row in observed)
    require(maximum_error <= 1e-4, 'Changed inference batch does not replay frozen reference')
    prior_path = STATE / 'preflight_attempt_initial/preflight.json'
    prior_updates = bridge.load_json(prior_path)['preflight_updates'] if prior_path.exists() else 0
    contract = {'version': 'training_pool_v7_v1', 'authorized': True,
                'authorization': 'User: 先做6800张训练／1200张开发的匹配基线，再推进新结构（推荐）',
                'at': bridge.timestamp(), 'first': 'B0', 'later_core': ['M1', 'F1', 'R0', 'R1'],
                'seed': 17, 'optimizer_updates': 7000, 'original_exposures': 224000,
                'evaluation_blocks': 40, 'steps_per_block': 175, 'unique_fit': 6800, 'dev': 1200,
                'data_cycle_steps': 213, 'data_cycle_exposures': 6816, 'data_cycle_padding': 16,
                'old_manifest_sha256': runtime.file_sha256(OLD_MANIFEST),
                'manifest_sha256': runtime.file_sha256(MANIFEST), 'source_hashes': sources(),
                'preflight_updates': 3 + prior_updates, 'preflight_updates_this_attempt': 3,
                'no_test_training': True, 'automatic_upload': False, 'threshold': 0.5}
    save_json(STATE / 'contract.json', contract)
    save_json(STATE / 'preflight.json', {'passed': True, 'initial_hashes': {'B0': initial},
              'same_NPR_initialization': True, 'full_cycle_unique_images': 6800, 'newly_used_images': len(added),
              'all7000_steps_JPEG_quotas_verified': True, 'resume_exact': True,
              'frozen_FP32_reference_max_error': maximum_error, 'preflight_updates': 3,
              'preflight_updates_including_prior': 3 + prior_updates,
              'first_loss': first[0], 'no_parallel_loader_checks_during_formal_training': True})
    del model, optimizer, saved, snapshot, batch, loader
    gc.collect()
    torch.cuda.empty_cache()
    runtime.event('pool_preflight_passed', unique_fit=6800, added_images=1200, updates=7000)


def train(variant, resume=False):
    target = RUNS[variant]
    if (target / 'result.json').exists():
        return
    config = configuration(variant)
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    require(resume or not (target / 'config.json').exists(), 'Existing pool run requires --resume')
    target.mkdir(parents=True, exist_ok=True)
    bridge.current.setup()
    model = model_for(variant).cuda()
    if variant == 'B0':
        require(bridge.legacy.state_hash(model) == bridge.load_json(STATE / 'preflight.json')['initial_hashes']['B0'], 'Initialization changed')
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = experiment.optimizer_for(model)
    fit = bridge.current.read_split(MANIFEST, 'train')
    development, panel = bridge.panels()
    panel_ids = {row['image_id'] for row in panel}
    sampler = StreamSampler(fit)
    training_loader = shared.loader(TrainingImages(fit, variant), sampler=sampler)
    training_loader.collate_fn = collate
    dev_loader = shared.loader(experiment.EvaluationImages([(row, 'raw') for row in development]))
    daily_loader = shared.loader(experiment.EvaluationImages([(row, condition) for condition in shared.BOUNDARIES for row in panel]))
    test_loader = shared.loader(experiment.TestImages(read_csv(bridge.current.STATE / 'test_manifest.csv')))
    template = read_csv(experiment.runtime.DATA / 'sample_submission.csv')
    incumbent = shared.numeric(read_csv(ROOT / 'research/next_round_v3_20261126/delivery/GJ/all_epochs/epoch034/test_predictions.csv'))
    start, step, offset = 0, 0, 0.0
    records = bridge.read_metrics(target / 'metrics.jsonl') if (target / 'metrics.jsonl').exists() else []
    if resume and (target / 'last.pt').exists():
        saved = torch.load(target / 'last.pt', map_location='cpu', weights_only=False)
        require(saved['configuration_sha256'] == config_hash, 'Pool recovery configuration mismatch')
        model.load_state_dict(saved['model'])
        ema.load_state_dict(saved['ema'])
        optimizer.load_state_dict(saved['optimizer'])
        training_loader.generator.set_state(saved['loader_rng'])
        bridge.legacy.restore_rng(saved['rng'])
        start, step, offset = saved['epoch'], saved['global_step'], saved['wall_seconds']
        if len(records) == start - 1:
            bridge.append_json(target / 'metrics.jsonl', saved['record'])
            records.append(saved['record'])
        require(len(records) == start and step == start * 175, 'Pool recovery step mismatch')
        del saved
    else:
        require(not records, 'Pool metrics without recoverable state')
        save_json(target / 'config.json', config)
        save_json(target / 'environment.json', {'python': __import__('sys').executable, 'torch': torch.__version__,
                  'GPU': torch.cuda.get_device_name(0), 'initial_weights_sha256': bridge.legacy.state_hash(model),
                  'pretrained': False, 'configuration_sha256': config_hash})
    previous = {kind: shared.numeric(read_csv(target / f'test/{kind}/epoch{start:03d}.csv')) if start else None for kind in ('raw', 'ema')}
    summaries = read_csv(target / 'test_epoch_distribution.csv') if (target / 'test_epoch_distribution.csv').exists() else []
    summaries = [row for row in summaries if int(row['epoch']) <= start]
    expected_orders = {int(row['epoch']): row['sample_order_sha256'] for row in read_csv(STATE / 'planned_sampling.csv')}
    started = time.monotonic()
    runtime.event('training_started', variant=variant, start_block=start, unique_fit=6800, formal_update_budget=7000)
    with runtime.run_lock(target):
        for block_index in range(start, 40):
            block, block_started = block_index + 1, time.monotonic()
            sampler.epoch = block_index
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            total_loss, correct, count, max_gradient = 0.0, 0, 0, 0.0
            exposure = []
            for batch_index, batch in enumerate(training_loader):
                rate = experiment.rate_for(config, step)
                loss, gradient, logits = experiment.train_step(model, optimizer, batch, rate, step)
                step += 1
                shared.update_ema(ema, model, step)
                total_loss += loss * len(batch['labels'])
                correct += int(((logits >= 0) == (batch['labels'] >= 0.5)).sum())
                count += len(batch['labels'])
                max_gradient = max(max_gradient, gradient)
                rows = experiment.expose_rows(batch, block, batch_index + 1)
                for index, row in enumerate(rows):
                    row.update(data_epoch=batch['data_epoch'][index], data_epoch_batch=batch['data_epoch_batch'][index])
                exposure.extend(rows)
                if batch_index % 10 == 0:
                    runtime.status('training', variant=variant, evaluation_block=block, global_step=step,
                                   data_epoch=batch['data_epoch'][0], batch=batch_index + 1, latest_loss=loss)
                if block == 1 and batch_index == 0:
                    save_json(target / 'first_batch_review.json', {'passed': True, 'loss': loss, 'gradient': gradient,
                              'class_counts': dict(Counter(batch['labels'].tolist())), 'JPEG_counts': dict(Counter(batch['condition']))})
                    runtime.event('first_batch_checked', variant=variant, loss=loss, gradient=gradient)
            require(count == 5600 and step == block * 175, 'Matched block exposure mismatch')
            require(sampler.fingerprint() == expected_orders[block], 'Frozen stream order changed')
            table(target / f'exposure/epoch{block:03d}.csv', exposure)
            record = {'variant': variant, 'epoch': block, 'evaluation_unit': '175_update_block', 'global_step': step,
                      'at': bridge.timestamp(), 'train_images': count, 'unique_images_in_block': len({row['image_id'] for row in exposure}),
                      'actual_data_epoch_last': exposure[-1]['data_epoch'], 'data_passes_by_exposure': step * 32 / 6800,
                      'train_bce': total_loss / count, 'train_accuracy': correct / count, 'learning_rate': rate,
                      'gradient_norm_max': max_gradient, 'EMA_active': block > 5,
                      'sample_order_sha256': sampler.fingerprint(), 'training_seconds': time.monotonic() - block_started, 'weights': {}}
            raw_test = None
            for kind, evaluated in (('raw', model), ('ema', ema)):
                payload = {'model': bridge.state_cpu(evaluated), 'kind': kind, 'epoch': block, 'global_step': step,
                           'evaluation_unit': '175_update_block', 'config': config, 'configuration_sha256': config_hash,
                           'EMA_active': kind == 'ema' and block > 5}
                require(all(bool(torch.isfinite(value).all()) for value in payload['model'].values()), 'Nonfinite model state')
                source = target / f'checkpoints/{kind}/epoch{block:03d}.pt'
                shared.checkpoint(source, payload)
                checkpoint_hash, model_hash = runtime.file_sha256(source), bridge.digest(payload['model'])
                runtime.status('development_evaluation', variant=variant, evaluation_block=block, global_step=step, kind=kind)
                if kind == 'ema' and block <= 5:
                    native = shared.numeric(read_csv(target / f'dev/raw/epoch{block:03d}.csv'))
                    diagnostics = shared.numeric(read_csv(target / f'diagnostics/raw/epoch{block:03d}.csv'))
                    tests = raw_test
                else:
                    native = predict(evaluated, dev_loader)
                    processed = predict(evaluated, daily_loader) if block in runtime.PANEL_EPOCHS else []
                    diagnostics = [row for row in native if row['image_id'] in panel_ids] + processed
                    runtime.status('test_inference', variant=variant, evaluation_block=block, global_step=step, kind=kind)
                    tests = predict(evaluated, test_loader)
                require([row['image_id'] for row in native] == [row['image_id'] for row in development], 'Development order changed')
                shared.check_test(tests, template)
                for name, values in (('dev', native), ('diagnostics', diagnostics), ('test', tests)):
                    table(target / f'{name}/{kind}/epoch{block:03d}.csv', values)
                if kind == 'raw':
                    raw_test = tests
                conditions = {condition: shared.independent_metrics([row for row in diagnostics if row['condition'] == condition]) for condition in dict.fromkeys(row['condition'] for row in diagnostics)}
                metrics = shared.independent_metrics(native)
                boundary = float(np.mean([conditions[condition]['bce'] for condition in shared.BOUNDARIES])) if block in runtime.PANEL_EPOCHS else None
                record['weights'][kind] = {'dev': metrics, 'conditions': conditions, 'boundary_bce': boundary,
                                           'model_state_sha256': model_hash, 'checkpoint_sha256': checkpoint_hash}
                summary = shared.test_summary(variant, kind, block, tests, previous[kind], raw_test, incumbent)
                summary.update(evaluation_unit='175_update_block', global_step=step,
                               dev_accuracy=metrics['accuracy'], dev_bce=metrics['bce'], dev_auc=metrics['auc'],
                               boundary_bce=boundary, train_accuracy=record['train_accuracy'], train_bce=record['train_bce'])
                summaries.append(summary)
                previous[kind] = tests
                save_json(target / f'verification/{kind}/epoch{block:03d}.json', {'passed': True, 'variant': variant,
                          'kind': kind, 'epoch': block, 'checkpoint_sha256': checkpoint_hash, 'model_state_sha256': model_hash,
                          'configuration_sha256': config_hash, 'test_predictions_sha256': runtime.file_sha256(target / f'test/{kind}/epoch{block:03d}.csv'),
                          'test_labels_available': False, 'threshold': 0.5})
            record.update(epoch_seconds=time.monotonic() - block_started, wall_seconds=offset + time.monotonic() - started,
                          peak_gpu_GiB=torch.cuda.max_memory_allocated() / 1024 ** 3)
            full_state = {'model': bridge.state_cpu(model), 'ema': bridge.state_cpu(ema), 'optimizer': optimizer.state_dict(),
                          'rng': bridge.legacy.rng_state(), 'loader_rng': training_loader.generator.get_state(), 'epoch': block,
                          'global_step': step, 'configuration_sha256': config_hash, 'wall_seconds': record['wall_seconds'], 'record': record}
            shared.checkpoint(target / 'last.pt', full_state)
            bridge.append_json(target / 'metrics.jsonl', record)
            records.append(record)
            table(target / 'test_epoch_distribution.csv', summaries)
            shared.metrics_table(target, records)
            save_json(target / 'status.json', {'phase': 'block_complete', 'evaluation_block': block, 'global_step': step})
            runtime.status('block_complete', variant=variant, evaluation_block=block, global_step=step,
                           raw_dev=record['weights']['raw']['dev'], EMA_dev=record['weights']['ema']['dev'],
                           raw_predicted_AI=summaries[-2]['predicted_AI'], EMA_predicted_AI=summaries[-1]['predicted_AI'])
            if block == 1:
                save_json(target / 'first_epoch_review.json', {'passed': True, 'evaluation_unit': '175_update_block',
                          'original_exposures': count, 'updates': step, 'dev_rows': 1200, 'test_rows': 1000})
            runtime.event('block_complete', variant=variant, block=block, global_step=step,
                          raw_dev_accuracy=record['weights']['raw']['dev']['accuracy'],
                          EMA_dev_accuracy=record['weights']['ema']['dev']['accuracy'],
                          raw_AI=summaries[-2]['predicted_AI'], EMA_AI=summaries[-1]['predicted_AI'])
    save_json(target / 'result.json', {'completed': True, 'evaluation_blocks': 40, 'global_step': step,
              'unique_training_pool': 6800, 'data_passes_by_exposure': step * 32 / 6800, 'competition_accuracy': None})
    del model, ema, optimizer, training_loader, dev_loader, daily_loader, test_loader
    gc.collect()
    torch.cuda.empty_cache()


def finalize(variant):
    runtime.finalize(variant)
    path = STATE / f'delivery/{variant}/verification.json'
    receipt = bridge.load_json(path)
    for candidate in receipt['candidates']:
        current = ROOT / candidate['submission']
        destination = current.with_name(current.name.replace('submission_MV5_', 'submission_P68_').replace('_epoch', '_block'))
        if current != destination and current.exists():
            current.replace(destination)
        candidate.update(submission=str(destination.relative_to(ROOT)), evaluation_unit='175_update_block',
                         global_step=candidate['epoch'] * 175)
        save_json(destination.parent / 'verification.json', candidate)
    save_json(path, receipt)
    import methods_v5_verify_saved as verification_module
    verification_module.runtime = runtime
    verification_module.verify(variant)
    from training_pool_v7_report import report
    report()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('prepare', 'queue', 'finalize', 'report'))
    parser.add_argument('--variants', nargs='+', choices=VARIANTS, default=['B0'])
    parser.add_argument('--resume', action='store_true')
    arguments = parser.parse_args()
    STATE.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    thread = threading.Thread(target=runtime.monitor, args=(stop,), daemon=True)
    thread.start()
    try:
        if arguments.command == 'prepare':
            prepare()
        elif arguments.command == 'queue':
            with runtime.run_lock(STATE / 'queue'):
                if not (STATE / 'preflight.json').exists():
                    prepare()
                for variant in arguments.variants:
                    experiment.ACTIVE_VARIANT = variant
                    train(variant, arguments.resume)
                    finalize(variant)
                runtime.status('requested_batch_completed', completed_variants=arguments.variants)
        elif arguments.command == 'finalize':
            for variant in arguments.variants:
                experiment.ACTIVE_VARIANT = variant
                finalize(variant)
        else:
            from training_pool_v7_report import report
            report()
    except BaseException as error:
        failure = {'at': bridge.timestamp(), 'error': repr(error), 'traceback': traceback.format_exc(), 'command': arguments.command}
        bridge.append_json(STATE / 'failures.jsonl', failure)
        save_json(STATE / 'failure_latest.json', failure)
        runtime.status('failed', error=repr(error))
        raise
    finally:
        stop.set()
        thread.join(timeout=2)


if __name__ == '__main__':
    main()

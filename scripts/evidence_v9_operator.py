import argparse
from collections import Counter
import copy
import gc
import hashlib
import json
from pathlib import Path
import time
import traceback

import torch

import evidence_v9_common as common
from evidence_v9_models import local_reference_detector
import mechanism_v8 as base


ROOT, STATE = common.ROOT, common.STATE
VARIANT = 'LMR68'
RUN = ROOT / 'runs/R9_LMR68_s17'
OPERATOR = STATE / 'operator'
shared, bridge, runtime = base.shared, base.bridge, base.runtime
base.RUNS[VARIANT] = RUN
base.status = common.status


def contract():
    old = common.load(ROOT / 'research/mechanism_v8_20261129/contract.json')['source_hashes']
    for name, expected in old.items():
        common.require(common.digest(ROOT / name) == expected, 'Frozen parent source changed: ' + name)
    files = [Path(__file__), ROOT / 'scripts/evidence_v9_models.py', ROOT / 'scripts/evidence_v9_common.py', common.PLAN]
    return {'variant': VARIANT, 'parent': 'V8_FRB68_s17', 'seed': 17,
            'change': 'masked_center_reference_zero_to_eight_neighbor_mean',
            'border': 'same_constant_zero_as_parent', 'training_pool': 6800, 'updates': 7000,
            'batch': 32, 'BN_primary_protocol': 'same_fit512_reestimated', 'threshold': 0.5,
            'sources': {**old, **common.source_hashes(files)}, 'test_training': False, 'external_pretrained': False}


def configure():
    value = contract()
    common.freeze(OPERATOR / 'contract.json', value)
    parent = common.load(ROOT / 'runs/V8_FRB68_s17/config.json')
    return {**parent, 'run_id': RUN.name, 'variant': VARIANT,
            'model': 'Ferret_S_local_mean_center_reference', 'method_definition': str(common.PLAN.relative_to(ROOT)),
            'source_and_dataset_hashes': value['sources'], 'initialization': 'random_seed17_no_checkpoint',
            'diagnostic_originalBN_blocks': [10, 20, 34, 40]}


def preflight():
    common.audit_roles()
    config = configure()
    bridge.current.setup()
    model = local_reference_detector().cuda()
    initial = bridge.legacy.state_hash(model)
    expected = common.load(ROOT / 'research/mechanism_v8_20261129/preflight.json')['initial_hashes']['FRB68']
    common.require(initial == expected, 'Public initialization differs from FRB68')
    rows = base.fit_rows()
    sampler = base.pool.StreamSampler(rows)
    dataset = base.pool.TrainingImages(rows, VARIANT)
    batches = base.loader(dataset, sampler=sampler)
    batches.collate_fn = base.pool.collate
    iterator = iter(batches)
    first, second = next(iterator), next(iterator)
    optimizer = base.optimizer_for(model)
    first_result = base.train_step(model, optimizer, first, 2e-4, 0)
    saved = {'model': bridge.state_cpu(model), 'optimizer': copy.deepcopy(optimizer.state_dict()),
             'rng': bridge.legacy.rng_state()}
    shared.checkpoint(OPERATOR / 'preflight_recovery.pt', saved)
    second_result = base.train_step(model, optimizer, second, 2e-4, 1)
    after = bridge.legacy.state_hash(model)
    restored = torch.load(OPERATOR / 'preflight_recovery.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(restored['model'])
    optimizer.load_state_dict(restored['optimizer'])
    bridge.legacy.restore_rng(restored['rng'])
    replay = base.train_step(model, optimizer, second, 2e-4, 1)
    common.require(after == bridge.legacy.state_hash(model) and torch.equal(second_result[2], replay[2]), 'Exact disk recovery failed')
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    common.require(all(first.data_ptr() != second.data_ptr() for first, second in zip(model.parameters(), ema.parameters())), 'EMA aliases training model')
    calibration_ids, calibration = base.calibration_batches(rows)
    before = bridge.legacy.state_hash(model)
    calibrated = base.reestimate_bn(model, calibration)
    common.require(bridge.legacy.state_hash(model) == before, 'BN calibration changed training state')
    source_state, result_state = model.state_dict(), calibrated.state_dict()
    bn_keys = {name + '.' + suffix for name, module in model.named_modules() if isinstance(module, torch.nn.BatchNorm2d)
               for suffix in ('running_mean', 'running_var', 'num_batches_tracked')}
    common.require(all(torch.equal(value, result_state[name]) for name, value in source_state.items() if name not in bn_keys), 'BN calibration changed parameters')
    tensor = torch.rand(2, 3, 16, 16, device='cuda')
    with torch.no_grad():
        original = tensor - model.lpd(tensor)
        changed = 0.9 * tensor + 0.07
        transformed = changed - model.lpd(changed)
    maximum = float((transformed[:, :, 1:-1, 1:-1] - 0.9 * original[:, :, 1:-1, 1:-1]).abs().max())
    common.require(maximum < 1e-5, 'Local reference affine property failed')
    common.table(OPERATOR / 'BN_calibration_IDs.csv', calibration_ids)
    common.save(OPERATOR / 'preflight.json', {'passed': True, 'initial_state_sha256': initial,
                'public_initialization_matches_parent': True, 'exact_disk_recovery': True,
                'BN_clone_only_buffers_change': True, 'BN_images': 512, 'EMA_storage_separate': True,
                'internal_affine_max_error': maximum, 'discarded_updates': 3,
                'first_loss': first_result[0], 'configuration': config})
    common.event('operator_preflight_passed', variant=VARIANT, discarded_updates=3)
    del model, ema, calibrated, optimizer, batches, iterator, first, second, saved, restored
    gc.collect()
    torch.cuda.empty_cache()


def train(resume=False):
    if (RUN / 'result.json').exists():
        return
    config = configure()
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    common.require(common.load(OPERATOR / 'preflight.json')['passed'], 'Operator preflight missing')
    common.require(resume or not (RUN / 'config.json').exists(), 'Existing operator needs --resume')
    bridge.current.setup()
    model = local_reference_detector().cuda()
    common.require(bridge.legacy.state_hash(model) == common.load(OPERATOR / 'preflight.json')['initial_state_sha256'], 'Formal initialization differs')
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = base.optimizer_for(model)
    rows = base.fit_rows()
    sampler = base.pool.StreamSampler(rows)
    training = base.loader(base.pool.TrainingImages(rows, VARIANT), sampler=sampler)
    training.collate_fn = base.pool.collate
    development, panel = bridge.panels()
    panel_ids = {row['image_id'] for row in panel}
    dev_loader = base.loader(shared.LabeledEvaluation([(row, 'raw') for row in development]))
    daily = base.loader(shared.LabeledEvaluation([(row, condition) for condition in shared.BOUNDARIES for row in panel]))
    test_loader = base.loader(bridge.full.FullTest(common.read_rows(bridge.current.STATE / 'test_manifest.csv')))
    calibration = base.calibration_batches(rows)[1]
    template = common.read_rows(runtime.DATA / 'sample_submission.csv')
    expected_orders = {int(row['epoch']): row['sample_order_sha256'] for row in common.read_rows(ROOT / 'research/mechanism_v8_20261129/planned_sampling.csv')}
    records = bridge.read_metrics(RUN / 'metrics.jsonl') if (RUN / 'metrics.jsonl').exists() else []
    start, step, offset = 0, 0, 0.0
    if resume and (RUN / 'last.pt').exists():
        saved = torch.load(RUN / 'last.pt', map_location='cpu', weights_only=False)
        common.require(saved['configuration_sha256'] == config_hash, 'Recovery configuration changed')
        model.load_state_dict(saved['model'])
        ema.load_state_dict(saved['ema'])
        optimizer.load_state_dict(saved['optimizer'])
        training.generator.set_state(saved['loader_rng'])
        bridge.legacy.restore_rng(saved['rng'])
        start, step, offset = saved['epoch'], saved['global_step'], saved['wall_seconds']
        if len(records) == start - 1:
            common.append(RUN / 'metrics.jsonl', saved['record'])
            records.append(saved['record'])
        common.require(len(records) == start and step == start * 175, 'Recovery counters differ')
        del saved
    else:
        common.require(not records, 'Metrics without recovery point')
        common.save(RUN / 'config.json', config)
        common.save(RUN / 'environment.json', {'python': __import__('sys').executable, 'torch': torch.__version__,
                    'GPU': torch.cuda.get_device_name(0), 'initial_weights_sha256': bridge.legacy.state_hash(model)})
    previous = {kind: shared.numeric(common.read_rows(RUN / f'test/{kind}/epoch{start:03d}.csv')) if start else None for kind in ('raw', 'ema')}
    summaries = [row for row in common.read_rows(RUN / 'test_epoch_distribution.csv') if int(row['epoch']) <= start] if (RUN / 'test_epoch_distribution.csv').exists() else []
    incumbent = shared.numeric(common.read_rows(ROOT / 'research/competition_feedback_20261129/B0_40_FR18_equal_probability/test_predictions.csv'))
    started = time.monotonic()
    common.event('operator_training_started', variant=VARIANT, start_block=start, updates=7000)
    with runtime.run_lock(RUN):
        for block_index in range(start, 40):
            block, block_started = block_index + 1, time.monotonic()
            sampler.epoch = block_index
            torch.cuda.empty_cache()
            total_loss, correct, count, maximum_gradient = 0.0, 0, 0, 0.0
            exposure = []
            for batch_index, batch in enumerate(training):
                loss, gradient, logits = base.train_step(model, optimizer, batch, 2e-4, step)
                step += 1
                base.update_ema(ema, model, step)
                total_loss += loss * len(batch['labels'])
                correct += int(((logits >= 0) == (batch['labels'] >= 0.5)).sum())
                count += len(batch['labels'])
                maximum_gradient = max(maximum_gradient, gradient)
                entries = base.pool.experiment.expose_rows(batch, block, batch_index + 1)
                for index, row in enumerate(entries):
                    row.update(data_epoch=batch['data_epoch'][index], data_epoch_batch=batch['data_epoch_batch'][index])
                exposure.extend(entries)
                if batch_index % 10 == 0:
                    common.status('operator_training', variant=VARIANT, evaluation_block=block, global_step=step, batch=batch_index + 1, latest_loss=loss)
                if block == 1 and batch_index == 0:
                    common.save(RUN / 'first_batch_review.json', {'passed': True, 'loss': loss, 'gradient': gradient,
                                'class_counts': dict(Counter(batch['labels'].tolist())), 'JPEG_counts': dict(Counter(batch['condition']))})
                    common.event('first_batch_checked', variant=VARIANT, loss=loss, gradient=gradient)
            common.require(count == 5600 and step == block * 175 and sampler.fingerprint() == expected_orders[block], 'Training exposure/order differs from parent')
            common.table(RUN / f'exposure/epoch{block:03d}.csv', exposure)
            record = {'variant': VARIANT, 'epoch': block, 'global_step': step, 'evaluation_unit': '175_update_block',
                      'training_pool': 6800, 'train_original_exposures_block': count, 'data_passes_by_exposure': step * 32 / 6800,
                      'at': common.timestamp(), 'train_bce': total_loss / count, 'train_accuracy': correct / count,
                      'learning_rate': 2e-4, 'gradient_norm_max': maximum_gradient, 'EMA_active': block > 5,
                      'sample_order_sha256': sampler.fingerprint(), 'weights': {}}
            evaluation_states, raw_reference = {}, None
            for kind, original in (('raw', model), ('ema', ema)):
                evaluated = base.reestimate_bn(original, calibration)
                metrics, tests, saved_state = base.evaluate_state(VARIANT, kind, evaluated, block, config, config_hash,
                                                                 dev_loader, daily, test_loader, development, panel_ids, template)
                record['weights'][kind] = metrics
                evaluation_states[kind] = saved_state
                if kind == 'raw':
                    raw_reference = tests
                summary = shared.test_summary(VARIANT, kind, block, tests, previous[kind], raw_reference, incumbent)
                summary.update(global_step=step, dev_accuracy=metrics['dev']['accuracy'], dev_bce=metrics['dev']['bce'],
                               boundary_bce=metrics['boundary_bce'], train_bce=record['train_bce'], train_accuracy=record['train_accuracy'])
                summaries.append(summary)
                previous[kind] = tests
                del evaluated
                torch.cuda.empty_cache()
                shared.checkpoint(RUN / f'checkpoints/{kind}_originalBN/epoch{block:03d}.pt',
                                  {'model': bridge.state_cpu(original), 'kind': kind + '_originalBN', 'epoch': block, 'global_step': step, 'config': config})
                if block in (10, 20, 34, 40):
                    original_metrics, _, _ = base.evaluate_state(VARIANT, kind + '_originalBN', original, block, config, config_hash,
                                                                dev_loader, daily, test_loader, development, panel_ids, template)
                    record['weights'][kind + '_originalBN'] = original_metrics
            record.update(epoch_seconds=time.monotonic() - block_started, wall_seconds=offset + time.monotonic() - started)
            saved = {'model': bridge.state_cpu(model), 'ema': bridge.state_cpu(ema), 'optimizer': optimizer.state_dict(),
                     'evaluation_states': evaluation_states, 'rng': bridge.legacy.rng_state(), 'loader_rng': training.generator.get_state(),
                     'epoch': block, 'global_step': step, 'configuration_sha256': config_hash,
                     'wall_seconds': record['wall_seconds'], 'record': record}
            shared.checkpoint(RUN / 'last.pt', saved)
            common.append(RUN / 'metrics.jsonl', record)
            records.append(record)
            common.table(RUN / 'test_epoch_distribution.csv', summaries)
            shared.metrics_table(RUN, records)
            common.status('operator_block_complete', variant=VARIANT, evaluation_block=block, global_step=step,
                          raw_dev=record['weights']['raw']['dev'], EMA_dev=record['weights']['ema']['dev'],
                          raw_AI=sum(row['prediction'] for row in previous['raw']), EMA_AI=sum(row['prediction'] for row in previous['ema']))
            common.event('operator_block_complete', variant=VARIANT, block=block, step=step,
                         raw_dev_accuracy=record['weights']['raw']['dev']['accuracy'], EMA_dev_accuracy=record['weights']['ema']['dev']['accuracy'],
                         raw_AI=sum(row['prediction'] for row in previous['raw']), EMA_AI=sum(row['prediction'] for row in previous['ema']))
            if block == 1:
                common.save(RUN / 'first_epoch_review.json', {'passed': True, 'updates': 175, 'dev_rows': 1200, 'test_rows': 1000})
            del saved, evaluation_states
    common.save(RUN / 'result.json', {'completed': True, 'updates': step, 'evaluation_blocks': 40,
                'training_pool': 6800, 'new_full_detector_trainings': 1, 'competition_accuracy': None})
    del model, ema, optimizer, training, dev_loader, daily, test_loader, calibration
    gc.collect()
    torch.cuda.empty_cache()
    common.event('operator_training_completed', variant=VARIANT, updates=step)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('preflight', 'train'))
    parser.add_argument('--resume', action='store_true')
    arguments = parser.parse_args()
    stop, monitor = common.start_monitor()
    try:
        if arguments.command == 'preflight':
            preflight()
        else:
            train(arguments.resume)
    except BaseException as error:
        failure = {'at': common.timestamp(), 'error': repr(error), 'traceback': traceback.format_exc()}
        common.append(STATE / 'failures.jsonl', failure)
        common.save(STATE / 'failure_latest.json', failure)
        common.status('failed', variant=VARIANT, error=repr(error))
        raise
    finally:
        stop.set()
        monitor.join(timeout=2)


if __name__ == '__main__':
    main()

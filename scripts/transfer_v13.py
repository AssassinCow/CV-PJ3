import argparse
from collections import Counter
import copy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
import traceback

os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import torch
from torch.nn import functional

import transfer_v13_common as common
from transfer_v13_models import model_for


ROOT, STATE = common.ROOT, common.STATE
parent, shared, bridge = common.parent, common.shared, common.bridge


def sources():
    prior = common.load(common.prior.STATE / 'contract.json')['source_hashes']
    for name, expected in prior.items():
        common.require(common.digest(ROOT / name) == expected, 'Frozen dependency changed: ' + name)
    files = [ROOT / 'scripts' / name for name in ('transfer_v13.py', 'transfer_v13_models.py', 'transfer_v13_common.py',
             'transfer_v13_preflight.py', 'exploration_v11_models.py')]
    files += [common.PLAN, STATE / 'historical_weights.json', ROOT / 'runs/P68_B0_s17/last.pt']
    files += sorted((STATE / 'roles').glob('*.csv'))
    return {**prior, **common.source_hashes(files)}


def configuration(variant):
    contract = common.load(STATE / 'contract.json')
    common.require(contract['source_hashes'] == sources(), 'V13 training mathematics or data changed')
    fit = common.training(variant)
    start, end = (40, 50) if variant in ('L0', 'L1') else (0, 40)
    return {**common.load(parent.RUNS['B0'] / 'config.json'), 'run_id': common.RUNS[variant].name, 'variant': variant,
            'model': 'NPR_GN32_high_resolution_query' if variant == 'A1' else 'NPR_GN32_' + variant,
            'training_originals': len(fit), 'development_originals': 1200, 'target_unseen_originals': 627 if variant == 'D1' else 0,
            'initialization': 'exact_B0_step7000_full_recovery' if start else 'random_seed17_no_checkpoint',
            'start_block': start, 'end_block': end, 'formal_updates': (end - start) * 175,
            'execution_stop_updates': end * 175, 'formal_exposures': (end - start) * 5600,
            'method_definition': str(common.PLAN.relative_to(ROOT)), 'source_and_dataset_hashes': contract['source_hashes'],
            'threshold': .5, 'model_input_views': 1, 'processing_evaluation_blocks': list(common.PANEL_BLOCKS),
            'processing_conditions': list(common.CONDITIONS), 'microbatch': 8, 'pretrained': False,
            'checkpoint_retention': 'every_block_raw_EMA_plus_complete_last', 'monitor_every_seconds': 1200,
            'new_resampling': 'Pillow_Bicubic_before_JPEG_and_flip' if variant in ('R1', 'R2', 'D1', 'J1') else None,
            'test_statistics_used_for_training_or_checkpoint_selection': False,
            'combination_decision_sha256': common.digest(STATE / 'combination_decision.json') if variant == 'J1' else None}


def rate_for(config, step):
    if config['variant'] == 'L1':
        start_rate = parent.experiment.rate_for({**config, 'variant': 'B0'}, 7000)
        position = (step - 7000) / 1749
        common.require(0 <= position <= 1, 'L1 update outside registered tail')
        return 1e-6 + .5 * (start_rate - 1e-6) * (1 + math.cos(math.pi * position))
    return parent.experiment.rate_for({**config, 'variant': 'B0'}, step)


def train_step(model, optimizer, batch, rate, step, variant, weights, microbatch=8, amp=True):
    model.train()
    for group in optimizer.param_groups:
        group['lr'] = rate
    optimizer.zero_grad(set_to_none=True)
    count = len(batch['labels'])
    logits_out, losses_out = torch.empty(count), torch.empty(count)
    total, buckets = 0., {}
    for index, image in enumerate(batch['images']):
        buckets.setdefault(tuple(image.shape), []).append(index)
    alpha = min(max((step - 875) / 875, 0), 1) if variant in ('W1', 'J1') else 0.
    for indices in buckets.values():
        for offset in range(0, len(indices), microbatch):
            chosen = indices[offset:offset + microbatch]
            images = torch.stack([batch['images'][index] for index in chosen]).cuda(non_blocking=True)
            labels = batch['labels'][chosen].cuda(non_blocking=True)
            multiplier = labels.new_tensor([(1 - alpha) + alpha * weights[batch['image_ids'][index]] for index in chosen])
            model.context([batch['image_ids'][index] for index in chosen], step)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                logits = common.forward(model, images)
                losses = functional.binary_cross_entropy_with_logits(logits.float(), labels, reduction='none')
                loss = (losses * multiplier).sum() / count
            common.require(bool(torch.isfinite(loss)), 'Nonfinite V13 objective')
            loss.backward()
            total += float(loss.detach())
            logits_out[chosen] = logits.detach().float().cpu()
            losses_out[chosen] = losses.detach().float().cpu()
    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
    branch = model.supplement[0] if hasattr(model, 'supplement') else model.evidence.classifier if hasattr(model, 'evidence') else None
    branch_gradient = float(branch.weight.grad.abs().sum()) if branch is not None and branch.weight.grad is not None else None
    optimizer.step()
    return {'objective': total, 'gradient': float(gradient), 'logits': logits_out, 'individual_BCE': losses_out,
            'branch_gradient': branch_gradient, 'alpha': alpha}


def group_metrics(predictions, mapping):
    output = []
    for label in (0, 1):
        groups = sorted({common.historical_group(row) for row in mapping.values() if int(row['label']) == label})
        for group in groups:
            selected = [row for row in predictions if row['label'] == label and common.historical_group(mapping[row['image_id']]) == group]
            if selected:
                output.append({'label': label, 'historical_group': group, **common.metrics(selected)})
    return output


def train(variant, resume=False):
    folder = common.RUNS[variant]
    if (folder / 'result.json').exists():
        return
    config = configuration(variant)
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    common.require(resume or not (folder / 'config.json').exists(), 'Existing run requires explicit resume')
    bridge.current.setup()
    model = model_for(variant).cuda()
    initial_hash = bridge.legacy.state_hash(model)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    fit = common.training(variant)
    sampler = common.Sampler(fit, variant)
    train_loader = shared.loader(common.TrainingImages(fit, variant), sampler=sampler)
    train_loader.collate_fn = common.collate
    role = common.roles()
    development = role['dev1200']
    mapping = {row['image_id']: row for row in development}
    dev_loader = shared.loader(common.EvaluationImages(development), batch_size=8)
    test_loader = shared.loader(parent.experiment.TestImages(common.read_rows(bridge.current.STATE / 'test_manifest.csv')), batch_size=8)
    template = common.read_rows(parent.experiment.runtime.DATA / 'sample_submission.csv')
    panel = role['target_panel256'] if variant == 'D1' else role['panel256']
    panels = {condition: shared.loader(common.EvaluationImages(panel, condition), batch_size=8) for condition in common.CONDITIONS[1:]}
    target_loader = shared.loader(common.EvaluationImages(role['target627']), batch_size=8) if variant == 'D1' else None
    weights = common.load(STATE / 'historical_weights.json')['weights']
    history = bridge.read_metrics(folder / 'metrics.jsonl') if (folder / 'metrics.jsonl').exists() else []
    summaries = common.read_rows(folder / 'test_epoch_distribution.csv') if (folder / 'test_epoch_distribution.csv').exists() else []
    start, step, elapsed = config['start_block'], config['start_block'] * 175, 0.
    saved = None
    if resume and (folder / 'last.pt').exists():
        saved = torch.load(folder / 'last.pt', map_location='cpu', weights_only=False)
        common.require(saved['configuration_sha256'] == config_hash, 'Resume configuration changed')
        start, step, elapsed = saved['block'], saved['global_step'], saved['wall_seconds']
        if len(history) == start - config['start_block'] - 1:
            common.append(folder / 'metrics.jsonl', saved['record'])
            history.append(saved['record'])
        common.require(len(history) == start - config['start_block'], 'Resume history counters inconsistent')
        summaries = [row for row in summaries if int(row['block']) <= start]
    elif config['start_block']:
        saved = torch.load(parent.RUNS['B0'] / 'last.pt', map_location='cpu', weights_only=False)
        common.require(saved['global_step'] == 7000 and saved['epoch'] == 40, 'B0 continuation origin changed')
    else:
        expected = common.load(STATE / 'preflight/verification.json')['initial_hashes'][variant]
        common.require(initial_hash == expected, 'Random initialization differs from preflight')
    if saved is not None:
        model.load_state_dict(saved['model'], strict=True)
        ema.load_state_dict(saved['ema'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        train_loader.generator.set_state(saved['loader_rng'])
        bridge.legacy.restore_rng(saved['rng'])
        del saved
    if not (folder / 'config.json').exists():
        common.save(folder / 'config.json', config)
        common.save(folder / 'environment.json', {'python': sys.executable, 'torch': torch.__version__, 'GPU': torch.cuda.get_device_name(0),
                    'initial_weights_sha256': initial_hash, 'configuration_sha256': config_hash,
                    'origin_checkpoint_sha256': common.digest(parent.RUNS['B0'] / 'last.pt') if config['start_block'] else None})
    common.require(step == start * 175, 'Update counter inconsistent')
    previous = {}
    for kind in ('raw', 'ema'):
        previous_path = folder / f'test/{kind}/epoch{start:03d}.csv'
        if start == 40 and config['start_block'] == 40 and not previous_path.exists():
            previous_path = parent.RUNS['B0'] / f'test/{kind}/epoch040.csv'
        previous[kind] = common.numeric(common.read_rows(previous_path)) if start else None
    started = time.monotonic()
    common.event('training_started', variant=variant, start_block=start, end_block=config['end_block'], fit=len(fit), formal_updates=config['formal_updates'])
    with parent.runtime.run_lock(folder):
        for block_index in range(start, config['end_block']):
            block = block_index + 1
            block_started = time.monotonic()
            sampler.epoch = block_index
            total, raw_total, correct, seen, maximum = 0., 0., 0, 0, 0.
            exposure = []
            for batch_index, batch in enumerate(train_loader):
                rate = rate_for(config, step)
                result = train_step(model, optimizer, batch, rate, step, variant, weights)
                step += 1
                shared.update_ema(ema, model, step)
                total += result['objective'] * len(batch['labels'])
                raw_total += float(result['individual_BCE'].sum())
                correct += int(((result['logits'] >= 0) == (batch['labels'] >= .5)).sum())
                seen += len(batch['labels'])
                maximum = max(maximum, result['gradient'])
                common.require(Counter(batch['labels'].tolist()) == {0.: 16, 1.: 16}, 'Balanced batch changed')
                for index, identity in enumerate(batch['image_ids']):
                    exposure.append({'image_id': identity, 'label': int(batch['labels'][index]), 'global_step': step,
                                     **{name: batch[name][index] for name in ('condition', 'original', 'scale', 'flipped', 'resize_count', 'jpeg_count', 'data_cycle', 'data_position', 'historical_group')},
                                     'BCE': float(result['individual_BCE'][index]), 'loss_multiplier': (1-result['alpha'])+result['alpha']*weights[identity]})
                if batch_index % 10 == 0:
                    common.status('training', variant=variant, block=block, global_step=step, batch=batch_index + 1,
                                  latest_loss=result['objective'], branch_gradient=result['branch_gradient'])
                if block == config['start_block'] + 1 and batch_index == 0:
                    common.save(folder / 'first_batch_review.json', {'passed': True, 'loss': result['objective'], 'gradient': result['gradient'],
                                'branch_gradient': result['branch_gradient'], 'classes': dict(Counter(batch['labels'].tolist())),
                                'sizes': dict(Counter(batch['scale'])), 'continuation_optimizer_preserved': bool(config['start_block'])})
                    common.event('first_batch_checked', variant=variant, loss=result['objective'], gradient=result['gradient'])
            common.require(seen == 5600 and step == block * 175, 'Block exposure count mismatch')
            common.table(folder / f'exposure/epoch{block:03d}.csv', exposure)
            record = {'variant': variant, 'block': block, 'epoch': block, 'global_step': step, 'at': common.timestamp(), 'train_exposures': seen,
                      'train_bce': raw_total / seen, 'train_objective': total / seen, 'train_accuracy': correct / seen,
                      'learning_rate': rate, 'gradient_norm_max': maximum, 'training_seconds': time.monotonic()-block_started,
                      'sample_slot_sha256': sampler.fingerprint(), 'weights': {}}
            raw_cache = None
            for kind, evaluated in (('raw', model), ('ema', ema)):
                checkpoint = folder / f'checkpoints/{kind}/epoch{block:03d}.pt'
                payload = {'model': bridge.state_cpu(evaluated), 'kind': kind, 'block': block, 'epoch': block, 'global_step': step,
                           'configuration_sha256': config_hash, 'config': config, 'EMA_active': kind == 'ema' and block > 5}
                common.require(all(torch.isfinite(value).all() for value in payload['model'].values()), 'Nonfinite state')
                shared.checkpoint(checkpoint, payload)
                common.status('evaluation', variant=variant, block=block, global_step=step, kind=kind)
                if kind == 'ema' and block <= 5:
                    native, tests, processed, target = raw_cache
                else:
                    native = common.predict(evaluated, dev_loader)
                    tests = common.predict(evaluated, test_loader)
                    processed = sum([common.predict(evaluated, batches) for batches in panels.values()], []) if block in common.PANEL_BLOCKS else []
                    target = common.predict(evaluated, target_loader) if target_loader is not None and block in (1, 5, 10, 15, 20, 25, 30, 35, 40) else []
                if kind == 'raw':
                    raw_cache = native, tests, processed, target
                common.require([row['image_id'] for row in native] == [row['image_id'] for row in development], 'Development ID order changed')
                shared.check_test(tests, template)
                hashes = {'checkpoint_sha256': common.digest(checkpoint)}
                for role_name, values in (('dev', native), ('test', tests), ('processing', processed), ('target', target)):
                    if values:
                        path = folder / f'{role_name}/{kind}/epoch{block:03d}.csv'
                        common.table(path, values)
                        hashes[role_name + '_predictions_sha256'] = common.digest(path)
                groups = group_metrics(native, mapping)
                common.table(folder / f'groups/{kind}/epoch{block:03d}.csv', groups)
                scores = {'dev': common.metrics(native), 'target': common.metrics(target) if target else None,
                          'processing': {condition: common.metrics([row for row in processed if row['condition'] == condition]) for condition in common.CONDITIONS[1:]} if processed else {},
                          'historical_macro_recall': sum(row['accuracy'] for row in groups if row['historical_group'] != 'unmatched') / sum(row['historical_group'] != 'unmatched' for row in groups),
                          'checkpoint_sha256': hashes['checkpoint_sha256']}
                record['weights'][kind] = scores
                summary = common.distribution(variant, kind, block, tests, previous[kind])
                summary.update(dev_accuracy=scores['dev']['accuracy'], dev_bce=scores['dev']['bce'], dev_auc=scores['dev']['auc'],
                               train_bce=record['train_bce'], train_objective=record['train_objective'], train_accuracy=record['train_accuracy'])
                summaries.append(summary)
                previous[kind] = tests
                common.save(folder / f'verification/{kind}/epoch{block:03d}.json', {'passed': True, **hashes, 'threshold': .5, 'test_labels_used': False})
            record.update(block_seconds=time.monotonic()-block_started, wall_seconds=elapsed+time.monotonic()-started)
            recovery = {'model': bridge.state_cpu(model), 'ema': bridge.state_cpu(ema), 'optimizer': optimizer.state_dict(),
                        'rng': bridge.legacy.rng_state(), 'loader_rng': train_loader.generator.get_state(), 'block': block,
                        'global_step': step, 'configuration_sha256': config_hash, 'wall_seconds': record['wall_seconds'], 'record': record}
            shared.checkpoint(folder / 'last.pt', recovery)
            common.append(folder / 'metrics.jsonl', record)
            history.append(record)
            common.table(folder / 'test_epoch_distribution.csv', summaries)
            common.table(folder / 'metrics.csv', [{'block': row['block'], 'kind': kind, 'global_step': row['global_step'],
                         'train_bce': row['train_bce'], 'train_objective': row['train_objective'], 'train_accuracy': row['train_accuracy'],
                         'learning_rate': row['learning_rate'], **row['weights'][kind]['dev']} for row in history for kind in ('raw', 'ema')])
            common.status('block_complete', variant=variant, block=block, global_step=step, raw_dev=record['weights']['raw']['dev'],
                          EMA_dev=record['weights']['ema']['dev'], raw_AI=int(summaries[-2]['predicted_AI']), EMA_AI=int(summaries[-1]['predicted_AI']))
            common.event('block_complete', variant=variant, block=block, step=step, raw_dev_accuracy=record['weights']['raw']['dev']['accuracy'],
                         EMA_dev_accuracy=record['weights']['ema']['dev']['accuracy'], raw_AI=int(summaries[-2]['predicted_AI']), EMA_AI=int(summaries[-1]['predicted_AI']))
            if block == config['start_block']+1:
                common.save(folder / 'first_evaluation_review.json', {'passed': True, 'dev_images': len(native), 'test_images': len(tests),
                            'processing_rows': len(processed), 'target_images': len(target), 'global_step': step})
            del recovery, payload
    counts = Counter()
    for path in sorted((folder / 'exposure').glob('epoch*.csv')):
        counts.update(row['image_id'] for row in common.read_rows(path))
    common.require(len(counts) == len(fit) and sum(counts.values()) == config['formal_exposures'], 'Final actual exposure differs')
    common.table(folder / 'actual_coverage.csv', [{'image_id': row['image_id'], 'exposures': counts[row['image_id']]} for row in fit])
    common.save(folder / 'result.json', {'completed': True, 'formal_updates': config['formal_updates'], 'global_step': step,
                'training_images': len(fit), 'original_exposures': sum(counts.values()), 'minimum_exposures': min(counts.values()),
                'maximum_exposures': max(counts.values()), 'elapsed_seconds': history[-1]['wall_seconds'], 'competition_accuracy': None})
    del model, ema, optimizer, train_loader, dev_loader, test_loader, panels, target_loader
    gc.collect()
    torch.cuda.empty_cache()
    common.event('training_completed', variant=variant, updates=config['formal_updates'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('prepare', 'train', 'queue', 'review', 'audit'))
    parser.add_argument('--variant', choices=common.VARIANTS + ('J1',))
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    stop = threading.Event()
    monitor = threading.Thread(target=common.monitor, args=(stop,), daemon=True)
    monitor.start()
    try:
        if args.command == 'prepare':
            from transfer_v13_preflight import prepare
            prepare()
        elif args.command == 'train':
            common.require(args.variant, 'Missing variant')
            train(args.variant, args.resume)
        elif args.command == 'queue':
            from transfer_v13_review import initial_audit, variant_review, finish
            initial_audit()
            for variant in common.VARIANTS:
                train(variant, args.resume)
                variant_review(variant)
            finish()
        elif args.command == 'review':
            from transfer_v13_review import variant_review
            variant_review(args.variant)
        else:
            from transfer_v13_review import initial_audit
            initial_audit()
    except BaseException as error:
        failure = {'at': common.timestamp(), 'command': args.command, 'error': repr(error), 'traceback': traceback.format_exc()}
        common.append(STATE / 'failures.jsonl', failure)
        common.save(STATE / 'failure_latest.json', failure)
        common.status('failed', error=repr(error))
        raise
    finally:
        stop.set()
        monitor.join(timeout=2)


if __name__ == '__main__':
    main()

import argparse
from collections import Counter
import copy
import gc
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
import torch
from torch.nn import functional

import exploration_v10 as engine
import exploration_v11_common as common
import exploration_v11_diagnosis as diagnosis
from exploration_v11_models import model_for
from exploration_v6_models import normalized


ROOT, STATE = common.ROOT, common.STATE
parent, shared, bridge = engine.parent, engine.shared, engine.bridge


def group_data():
    folder = ROOT / 'research/exploration_v10_20261129/groups'
    receipt = common.load(folder / 'verification.json')
    common.require(common.digest(folder / 'assignments.csv') == receipt['assignments_sha256'], 'Existing diagnostic groups changed')
    rows = common.read_rows(folder / 'assignments.csv')
    values = np.load(folder / 'normalization_and_centroids.npz')
    return {row['image_id']: row for row in rows}, values['counts'].astype(np.int64)


def sources():
    prior = common.load(parent.STATE / 'contract.json')['source_hashes']
    for name, expected in prior.items():
        common.require(common.digest(ROOT / name) == expected, 'Frozen B0 source changed: ' + name)
    selected = [ROOT / f'scripts/{name}' for name in ('exploration_v11.py', 'exploration_v11_common.py',
                'exploration_v11_models.py', 'exploration_v11_diagnosis.py', 'exploration_v11_review.py',
                'exploration_v10.py', 'exploration_v10_review.py', 'exploration_v10_common.py')]
    selected.extend([common.PLAN, STATE / 'diagnosis/partition.json',
                     ROOT / 'research/exploration_v10_20261129/groups/assignments.csv'])
    return {**prior, **common.source_hashes(selected)}


def configuration(variant):
    contract = common.load(STATE / 'contract.json')
    common.require(contract['source_hashes'] == sources(), 'Frozen V11 training source changed')
    return {**common.load(parent.RUNS['B0'] / 'config.json'), 'run_id': common.RUNS[variant].name,
            'variant': variant, 'model': 'NPR_GN32_evidence_' + variant, 'microbatch': 8,
            'source_and_dataset_hashes': contract['source_hashes'], 'model_input_views': 1,
            'selection_rule': 'native_BCE_raw_EMA_plus_fixed35_raw', 'formal_updates': 7000,
            'method_definition': str(common.PLAN.relative_to(ROOT)),
            'processing_evaluation_epochs': list(common.PANEL_BLOCKS), 'pretrained': False,
            'threshold': .5, 'initialization': 'random_seed17_no_checkpoint'}


def forward(model, images):
    return model(normalized(images)).flatten()


engine.common, engine.STATE = common, STATE
engine.model_for, engine.forward = model_for, forward
engine.group_data, engine.configuration, engine.sources = group_data, configuration, sources


def accumulation(variant, batch):
    bridge.current.setup()
    model = model_for(variant).cuda().train()
    with torch.no_grad():
        model.evidence.classifier.weight.fill_(.01)
    images = batch['images'][[0, 16]].cuda()
    labels = batch['labels'][[0, 16]].cuda()
    reference = None
    with bridge.inference_settings():
        for microbatch in (2, 1):
            model.zero_grad(set_to_none=True)
            for start in range(0, 2, microbatch):
                logits = forward(model, images[start:start + microbatch])
                loss = functional.binary_cross_entropy_with_logits(logits, labels[start:start + microbatch], reduction='sum') / 2
                loss.backward()
            observed = torch.cat([value.grad.flatten().cpu() for value in model.parameters() if value.grad is not None])
            if reference is None:
                reference = observed
            else:
                maximum = float((reference - observed).abs().max())
                relative = float((reference - observed).norm() / reference.norm().clamp_min(1e-12))
                common.require(maximum < 1e-4 and relative < 2e-4, 'V11 per-original accumulated gradient differs')
    del model, images, labels, reference, observed
    gc.collect()
    torch.cuda.empty_cache()
    return {'variant': variant, 'maximum_gradient_error': maximum, 'relative_L2_error': relative, 'optimizer_updates': 0}


def preflight():
    common.begin_budget()
    diagnosis.prepare()
    bridge.current.setup()
    baseline = parent.Baseline().cuda().eval()
    initial_state = bridge.state_cpu(baseline)
    expected = common.load(parent.RUNS['B0'] / 'environment.json')['initial_weights_sha256']
    common.require(bridge.legacy.state_hash(baseline) == expected, 'Original random initialization differs')
    mapping, counts = group_data()
    training, development = common.roles()
    sampler = parent.StreamSampler(training)
    batches = shared.loader(parent.TrainingImages(training, 'P0'), sampler=sampler)
    batches.collate_fn = parent.collate
    iterator = iter(batches)
    first, second = next(iterator), next(iterator)
    common.require(Counter(first['labels'].tolist()) == {0.: 16, 1.: 16}, 'Class exposure differs')
    common.require(Counter(first['condition']) == {'raw': 12, 'JPEG95': 4, 'JPEG75': 16}, 'JPEG exposure differs')
    checks = []
    for variant in common.VARIANTS:
        bridge.current.setup()
        model = model_for(variant).cuda()
        actual = model.state_dict()
        common.require(all(torch.equal(actual[name].cpu(), value) for name, value in initial_state.items()), 'Shared random initialization differs')
        initial_hash = bridge.legacy.state_hash(model)
        with bridge.inference_settings(), torch.inference_mode():
            images = first['images'][:2].cuda()
            model.eval()
            expected_logits = baseline(normalized(images)).flatten()
            observed = forward(model, images)
            difference = float((expected_logits - observed).abs().max())
            common.require(difference <= 1e-6 and torch.equal(observed, forward(model, images)), 'Initial identity or fixed inference differs')
            tokens = torch.randn(2, 256, 128, device='cuda')
            order = torch.arange(255, -1, -1, device='cuda')
            pooled = model.evidence.aggregate(tokens)
            permuted = model.evidence.aggregate(tokens[:, order])
            permutation_error = float((pooled - permuted).abs().max())
            common.require(permutation_error < 1e-5, 'Set aggregation permutation property failed')
            if variant in ('P1', 'P3'):
                model.evidence.aggregate(tokens, capture=True)
                attention = model.evidence.last_attention
                common.require(torch.allclose(attention.sum(-1), torch.ones_like(attention.sum(-1))), 'Query weights do not sum to one')
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        probabilities = np.full((2, 4), .25)
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        first_result = engine.train_step(model, optimizer, first, 3e-4, 0, probabilities, counts, mapping)
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        recovery = {'model': bridge.state_cpu(model), 'ema': bridge.state_cpu(ema),
                    'optimizer': copy.deepcopy(optimizer.state_dict()), 'rng': bridge.legacy.rng_state()}
        path = STATE / f'preflight/{variant}_recovery.pt'
        shared.checkpoint(path, recovery)
        second_result = engine.train_step(model, optimizer, second, 3e-4, 1, probabilities, counts, mapping)
        shared.update_ema(ema, model, 876)
        after, ema_after = bridge.legacy.state_hash(model), bridge.legacy.state_hash(ema)
        gradient = float(model.evidence.projection.weight.grad.abs().sum())
        common.require(gradient > 0 and np.isfinite(gradient), 'Evidence branch is not learning')
        saved = torch.load(path, map_location='cpu', weights_only=False)
        model.load_state_dict(saved['model'])
        ema.load_state_dict(saved['ema'])
        optimizer.load_state_dict(saved['optimizer'])
        bridge.legacy.restore_rng(saved['rng'])
        repeated = engine.train_step(model, optimizer, second, 3e-4, 1, probabilities, counts, mapping)
        shared.update_ema(ema, model, 876)
        common.require(after == bridge.legacy.state_hash(model) and ema_after == bridge.legacy.state_hash(ema)
                       and torch.equal(second_result['logits'], repeated['logits']), 'Exact model/optimizer/EMA recovery failed')
        common.require(all(first_value.data_ptr() != second_value.data_ptr() for first_value, second_value in zip(model.parameters(), ema.parameters())), 'EMA shares mutable storage')
        checks.append({'variant': variant, 'passed': True, 'initial_weights_sha256': initial_hash,
                       'shared_initialization_sha256': expected, 'initial_output_max_error': difference,
                       'token_permutation_max_error': permutation_error, 'projection_gradient': gradient,
                       'parameters': sum(value.numel() for value in model.parameters()),
                       'new_parameters': sum(value.numel() for value in model.evidence.parameters()),
                       'microbatch': 8, 'first_loss': first_result['objective'], 'exact_recovery': True,
                       'discarded_optimizer_updates': 3, 'three_update_seconds': time.monotonic() - started,
                       'peak_gpu_GiB': torch.cuda.max_memory_allocated() / 1024 ** 3})
        common.save(STATE / 'preflight/progress.json', {'checks': checks})
        common.event('preflight_variant_passed', variant=variant, **{'parameters': checks[-1]['parameters']})
        del model, ema, optimizer, recovery, saved, actual, images, tokens
        gc.collect()
        torch.cuda.empty_cache()
    references = [accumulation(variant, first) for variant in common.VARIANTS]
    common.save(STATE / 'preflight/verification.json', {'passed': True, 'checks': checks,
                'discarded_optimizer_updates': 12, 'accumulation': references, 'formal_random_reinitialization': True,
                'training_images': len(training), 'development_images': len(development),
                'diagnosis_precedes_training': common.load(STATE / 'diagnosis/verification.json')['passed']})
    contract = {'version': 'v11_execution_v1', 'seed': 17, 'core_variants': list(common.VARIANTS),
                'formal_updates_each': 7000, 'source_hashes': sources(), 'threshold': .5,
                'budget_hours': 9, 'monitor_seconds': 1200, 'automatic_upload': False,
                'P4': 'cancelled_to_prioritize_mandatory_ranking_calibration_diagnosis',
                'known_best_competition_accuracy': .784, 'strict_source_holdout_claimed': False}
    common.freeze(STATE / 'contract.json', contract)
    for name in contract['source_hashes']:
        destination = STATE / 'source' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copyfile(ROOT / name, destination)
    del baseline, initial_state, batches, iterator
    gc.collect()
    torch.cuda.empty_cache()
    common.event('preflight_completed', discarded_optimizer_updates=12, variants=list(common.VARIANTS))


def queue(resume):
    common.require(common.load(STATE / 'preflight/verification.json')['passed'], 'Preflight missing')
    from exploration_v11_review import variant_review, finish
    durations = []
    pending = []
    for index, variant in enumerate(common.VARIANTS):
        target = common.RUNS[variant]
        estimate = max(durations[-2:], default=5400)
        if not (target / 'result.json').exists() and common.remaining() < estimate + 2700:
            pending = list(common.VARIANTS[index:])
            common.event('queue_budget_stop_before_new_model', pending=pending, remaining_seconds=common.remaining())
            break
        engine.train(variant, resume)
        variant_review(variant)
        durations.append(common.load(target / 'result.json')['elapsed_seconds'])
    common.save(STATE / 'queue_decision.json', {'pending': pending, 'P4_started': False, 'reason': 'mandatory_diagnosis_has_priority',
                'strict_source_holdout_started': False, 'source_holdout_reason': 'No established source IDs or supported proxy domains; no generator-generalization claim'})
    finish(pending)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('prepare', 'queue', 'train', 'diagnose'))
    parser.add_argument('--variant', choices=common.VARIANTS)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    common.begin_budget()
    stop, worker = common.start_monitor()
    try:
        if args.command == 'prepare':
            preflight()
        elif args.command == 'diagnose':
            diagnosis.prepare()
        elif args.command == 'queue':
            queue(args.resume)
        else:
            common.require(args.variant, 'Missing variant')
            engine.train(args.variant, args.resume)
    except BaseException as error:
        failure = {'at': common.timestamp(), 'error': repr(error), 'traceback': traceback.format_exc()}
        common.append(STATE / 'failures.jsonl', failure)
        common.status('failed', error=repr(error))
        raise
    finally:
        stop.set()
        worker.join(timeout=2)


if __name__ == '__main__':
    main()

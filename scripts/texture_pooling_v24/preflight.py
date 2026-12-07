import copy
import gc
import time

import numpy as np
import torch

from complementary_residual_v23 import preflight as source
from texture_pooling_v24.adapt import namespace_for
from texture_pooling_v24 import common as shared
from texture_pooling_v24.data import Sampler, TrainingImages, collate, loader
from texture_pooling_v24.decisions import verdict
from texture_pooling_v24.models import forward, masks, model_for, texture_scores
from texture_pooling_v24.training import equal_tree, restore_loader, train_step


gate_checks = namespace_for(source, {'shared': shared, 'verdict': verdict})['gate_checks']
optimizer_for = source.optimizer_for
input_hash = source.input_hash
state = source.state


def run():
    destination = shared.STATE / 'checks/preflight.json'
    if destination.exists():
        shared.require(shared.load(destination)['passed'], 'Existing V24 preflight failed')
        return
    shared.status('preflight', detail='Dropout RNG, shared tensors, gradients and resume')
    members = shared.role('fit6800')
    dataset = TrainingImages(members, 'M', 17)
    batch = collate([dataset[key] for key in next(iter(Sampler(members, 'M', 17)))])
    reference = shared.read_rows(shared.ROOT / 'runs/V22_M_OLD_s17/exposure/block001.csv')[:32]
    shared.require(all(batch['image_ids'][index] == value['image_id']
                       and batch['pixel_sha256'][index] == value['pixel_sha256'] for index, value in enumerate(reference)),
                   'V24 first input batch differs from parent')
    images = torch.stack(batch['images'][:4]).cuda()
    records = []
    for seed in (17, 29):
        states = {}
        for kind in ('F_S', 'RP_RAND', 'RP_CONTRAST'):
            shared.setup(seed)
            model = model_for(kind).cuda()
            construction_rng = shared.snapshot_rng()
            parameters = shared.state_cpu(model)
            outputs = {}
            with torch.no_grad():
                for mode in ('eval', 'train'):
                    for precision in ('FP32', 'BF16'):
                        model.train(mode == 'train')
                        key = mode + '_' + precision
                        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=precision == 'BF16'):
                            outputs[key] = forward(model, images).float().cpu()
            states[kind] = {'parameters': parameters, 'construction_rng': construction_rng,
                            'after_forward_rng': shared.snapshot_rng(), 'outputs': outputs,
                            'after_forward_state': shared.state_cpu(model)}
            del model
        base = states['F_S']
        for kind in ('RP_RAND', 'RP_CONTRAST'):
            actual = states[kind]
            shared.require(equal_tree(base['construction_rng'], actual['construction_rng'])
                           and equal_tree(base['after_forward_rng'], actual['after_forward_rng']), 'V24 Dropout/global RNG differs')
            for key, value in base['parameters'].items():
                if key == 'logit.1.weight':
                    shared.require(torch.equal(value, actual['parameters'][key][:, :128])
                                   and bool((actual['parameters'][key][:, 128:] == 0).all()), 'V24 head initialization differs')
                else:
                    shared.require(torch.equal(value, actual['parameters'][key]), 'V24 common initialization differs')
            for key, logits in base['outputs'].items():
                torch.testing.assert_close(actual['outputs'][key], logits,
                    rtol=1e-2 if 'BF16' in key else 1e-4, atol=1e-2 if 'BF16' in key else 1e-5)
            shared.require(all(torch.equal(value, actual['after_forward_state'][key])
                               for key, value in base['after_forward_state'].items() if 'running_' in key or 'num_batches_tracked' in key),
                           'V24 BN buffers differ during initial forward')
            records.append({'seed': seed, 'model': kind, 'initial_CPU_CUDA_rng_exact': True,
                            'Dropout_rng_after_four_forwards_exact': True, 'BN_state_exact': True,
                            'logit_errors': {key: float((value - actual['outputs'][key]).abs().max()) for key, value in base['outputs'].items()}})
        del states
    with torch.inference_mode():
        constant = torch.ones(2, 3, 512, 512, device='cuda') * .3
        repeated = masks(constant)
        shared.require(bool(repeated['flat'].all()) and bool((texture_scores(constant) == 0).all()), 'Flat texture rule differs')
        first, second = masks(images), masks(images)
        shared.require(all(torch.equal(first[key], second[key]) for key in first), 'Texture masks not deterministic')
        toy = torch.zeros(1, 3, 512, 512, device='cuda')
        toy[:, :, :, ::2] = 1
        shared.require(bool((texture_scores(toy) > 0).all()), 'Texture score failed striped probe')
    gradients = []
    for kind in ('RP_RAND', 'RP_CONTRAST'):
        shared.setup(17)
        model = model_for(kind).cuda()
        optimizer = optimizer_for(model)
        shared.engineering(1, kind + ' initial difference-head gradient')
        result = train_step(model, optimizer, batch, 0)
        gradient = model.logit[1].weight.grad[:, 128:]
        shared.require(bool(torch.isfinite(gradient).all()) and bool((gradient != 0).any())
                       and bool((model.logit[1].weight[:, 128:] != 0).any()), 'Texture head cannot learn from zero')
        gradients.append({'model': kind, 'gradient_norm': result['gradient'], 'new_head_gradient_nonzero': True})
    saved = state(model, optimizer)
    shared.engineering(2, 'V24 full-state step replay')
    expected_logits = train_step(model, optimizer, batch, 1)['logits']
    expected = state(model, optimizer)
    model.load_state_dict(saved['model'])
    optimizer.load_state_dict(saved['optimizer'])
    shared.restore_rng(saved['rng'])
    actual_logits = train_step(model, optimizer, batch, 1)['logits']
    shared.require(equal_tree(expected, state(model, optimizer)) and torch.equal(expected_logits, actual_logits),
                   'V24 complete-state replay failed')
    benchmarks = []
    expected_pixels, expected_state = None, None
    for workers in (0, 2, 4):
        shared.setup(17)
        model = model_for('RP_CONTRAST').cuda()
        optimizer = optimizer_for(model)
        batches = loader(TrainingImages(members, 'M', 17), Sampler(members, 'M', 17), workers=workers)
        iterator = iter(batches)
        shared.engineering(8, f'V24 disposable worker benchmark {workers}')
        fingerprints, timings = [], []
        for step in range(8):
            started = time.perf_counter()
            current = next(iterator)
            wait = time.perf_counter() - started
            fingerprints.append(input_hash(current))
            update_started = time.perf_counter()
            result = train_step(model, optimizer, current, step, profile=step == 7)
            if step >= 3:
                timings.append({'wait': wait, 'seconds': time.perf_counter() - update_started + wait})
        final_state = shared.state_hash(model)
        if expected_pixels is None:
            expected_pixels, expected_state = fingerprints, final_state
        else:
            shared.require(expected_pixels == fingerprints and expected_state == final_state, 'Worker count changed V24 trajectory')
        median = float(np.median([value['seconds'] for value in timings]))
        benchmarks.append({'workers': workers, 'median_seconds': median, 'images_per_second': 32 / median,
                           'mean_wait_seconds': float(np.mean([value['wait'] for value in timings])),
                           'pixels_and_model_exact': True, 'H2D_ms': result['H2D_milliseconds'],
                           'forward_backward_ms': result['forward_backward_milliseconds']})
        del iterator, batches, model, optimizer
        gc.collect()
        torch.cuda.empty_cache()
    workers = min(benchmarks, key=lambda value: value['median_seconds'])['workers']
    saved = torch.load(shared.ROOT / 'runs/V22_M_OLD_s17/checkpoints/resume/block035.pt', map_location='cpu', weights_only=False)
    shared.setup(17)
    model = model_for().cuda()
    model.load_state_dict(saved['model'])
    optimizer = optimizer_for(model)
    optimizer.load_state_dict(saved['optimizer'])
    sampler = Sampler(members, 'M', 17)
    batches = loader(TrainingImages(members, 'M', 17), sampler, workers=workers)
    restore_loader(batches, sampler, saved, 35)
    shared.engineering(2, 'V24 archived F_S b35 loader resume replay')
    replay = []
    for offset, current in enumerate(batches):
        if offset >= 2:
            break
        from history_control_v22.training import batch_digest
        result = train_step(model, optimizer, current, 6125 + offset)
        expected = torch.load(shared.ROOT / f'runs/V22_M_OLD_s17/checks/replay_step{6126 + offset:05d}.pt',
                              map_location='cpu', weights_only=False)
        passed = (batch_digest(current) == expected['batch_digest'] and equal_tree(shared.state_cpu(model), expected['model'])
                  and equal_tree(optimizer.state_dict(), expected['optimizer']) and equal_tree(shared.snapshot_rng(), expected['rng'])
                  and torch.equal(result['logits'], expected['logits'])
                  and torch.equal(batches.generator.get_state(), expected['loader_rng']))
        shared.require(passed, 'V24 inherited training engine resume differs')
        replay.append({'step': 6126 + offset, 'passed': passed})
    receipt = {'passed': True, 'workers': workers, 'at': shared.timestamp(), 'initialization_checks': records,
               'gradient_checks': gradients, 'complete_state_replay': True, 'historical_loader_replay': replay,
               'performance': benchmarks, 'synthetic_gate_cases': gate_checks(),
               'engineering_updates': shared.budget()['engineering_updates'], 'EMA_created': False,
               'namespace_isolation': str(shared.STATE) != str(source.shared.STATE)}
    shared.freeze(destination, receipt)
    shared.event('preflight_passed', workers=workers, engineering_updates=receipt['engineering_updates'])
    del model, optimizer, batches
    gc.collect()
    torch.cuda.empty_cache()

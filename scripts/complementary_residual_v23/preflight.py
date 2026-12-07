import copy
import gc
import hashlib
import time

import numpy as np
import torch

from hypotheses_v16.runner import train_step as archived_step
from history_control_v22.training import equal_tree
from complementary_residual_v23 import common as shared
from complementary_residual_v23.data import Sampler, TrainingImages, collate, loader, prepare_roles
from complementary_residual_v23.decisions import verdict
from complementary_residual_v23.models import forward, model_for, npr_residual
from complementary_residual_v23.training import restore_loader, train_step


def optimizer_for(model):
    return torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4, betas=(.9, .999))


def input_hash(batch):
    value = hashlib.sha256('|'.join(batch['image_ids']).encode())
    for image in batch['images']:
        value.update(image.numpy().tobytes())
    return value.hexdigest()


def state(model, optimizer):
    return {'model': shared.state_cpu(model), 'optimizer': copy.deepcopy(optimizer.state_dict()), 'rng': shared.snapshot_rng()}


def gate_checks():
    contract = shared.load(shared.QUEUE)['gates']
    def blank():
        return {'b40': dict.fromkeys(contract['minimum_delta_pp'], 0.),
                'mean': dict.fromkeys(contract['minimum_delta_pp'], 0.),
                'extra': dict.fromkeys(contract['b40_each_condition_guards_pp'], 0.)}
    def positive():
        observations = [blank(), blank()]
        for observation in observations:
            observation['b40'].update(core_BA=.8, core_AUC=.25)
        return observations
    checks = 0
    shared.require(verdict([blank(), blank()])['status'] == 'inconclusive', 'Flat gate failed')
    shared.require(verdict(positive())['signal'] == 'core_processing', 'Core path missing')
    checks += 2
    for denominator, allowed in ((29, 2), (39, 3), (116, 11)):
        observations = positive()
        observations[0]['extra']['each_historical_AI_group_raw_recall'] = -100 * allowed / denominator
        shared.require(verdict(observations)['eligible'], 'Group inclusive boundary failed')
        observations[0]['extra']['each_historical_AI_group_raw_recall'] = -100 * (allowed + 1) / denominator
        shared.require(not verdict(observations)['eligible'], 'Group overrun accepted')
        checks += 2
    for scope, denominator, allowed in (('b40', 300, 4), ('mean', 600, 9)):
        observations = positive()
        observations[0][scope]['raw_real_recall'] = -100 * allowed / denominator
        shared.require(verdict(observations)['eligible'], 'Real recall boundary failed')
        observations[0][scope]['raw_real_recall'] = -100 * (allowed + 1) / denominator
        shared.require(not verdict(observations)['eligible'], 'Real recall overrun accepted')
        checks += 2
    observations = positive()
    observations[0]['b40']['core_AUC'] = float('nan')
    shared.require(verdict(observations)['status'] == 'invalid', 'NaN accepted')
    observations = [blank(), blank()]
    observations[0]['b40']['raw_BA'] = .6
    observations[1]['b40'].update(core_BA=.8, core_AUC=.25)
    shared.require(not verdict(observations)['eligible'], 'Different paths combined across references')
    return checks + 2


def run():
    destination = shared.STATE / 'checks/preflight.json'
    if destination.exists():
        shared.require(shared.load(destination)['passed'], 'Existing V23 preflight failed')
        return
    shared.status('preflight', detail='data roles and initialization')
    prepare_roles()
    shared.require(shared.load(shared.ROOT / 'research/history_control_v22_20261206/checks/seed17_block001_replay.json')['passed'],
                   'Historical first block replay absent')
    members = shared.role('fit6800')
    dataset = TrainingImages(members, 'M', 17)
    sampler = Sampler(members, 'M', 17)
    keys = next(iter(sampler))
    batch = collate([dataset[key] for key in keys])
    original_first = shared.read_rows(shared.ROOT / 'runs/V22_M_OLD_s17/exposure/block001.csv')[:32]
    for position, reference in enumerate(original_first):
        shared.require(batch['image_ids'][position] == reference['image_id']
                       and batch['pixel_sha256'][position] == reference['pixel_sha256'], 'Parent first batch differs')
    images = torch.stack(batch['images'][:4]).cuda()
    initial_checks = []
    for seed in (17, 29):
        records = {}
        for kind in ('F_S', 'C_DUP', 'C_COMP'):
            shared.setup(seed)
            model = model_for(kind).cuda().eval()
            rng = shared.snapshot_rng()
            parameters = shared.state_cpu(model)
            with torch.inference_mode():
                logits = forward(model, images).float().cpu()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    bf16 = forward(model, images).float().cpu()
            records[kind] = {'rng': rng, 'parameters': parameters, 'logits': logits, 'BF16': bf16}
            del model
        reference = records['F_S']
        if seed == 17:
            shared.setup(17)
            model = model_for().cuda()
            expected = shared.load(shared.ROOT / 'runs/V16_F_S_s17/environment.json')['initial_weights_sha256']
            shared.require(shared.state_hash(model) == expected, 'F_S initial state differs')
            del model
        for kind in ('C_DUP', 'C_COMP'):
            actual = records[kind]
            shared.require(equal_tree(reference['rng'], actual['rng']), 'Constructor changed CPU/CUDA RNG')
            for key, value in reference['parameters'].items():
                if key == 'cbr1.0.weight':
                    shared.require(torch.equal(value, actual['parameters'][key][:, :3])
                                   and bool((actual['parameters'][key][:, 3:] == 0).all()), 'First convolution initialization differs')
                else:
                    shared.require(torch.equal(value, actual['parameters'][key]), 'Common tensor initialization differs: ' + key)
            torch.testing.assert_close(actual['logits'], reference['logits'], rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(actual['BF16'], reference['BF16'], rtol=1e-2, atol=1e-2)
            initial_checks.append({'seed': seed, 'model': kind, 'CPU_CUDA_rng_exact': True,
                                   'FP32_max_abs_error': float((actual['logits'] - reference['logits']).abs().max()),
                                   'BF16_max_abs_error': float((actual['BF16'] - reference['BF16']).abs().max())})
        del records
    probe = torch.arange(3 * 4 * 4, dtype=torch.float32).reshape(1, 3, 4, 4)
    expected_npr = (probe - probe[:, :, ::2, ::2].repeat_interleave(2, 2).repeat_interleave(2, 3)) * (2 / 3)
    shared.require(torch.equal(npr_residual(probe), expected_npr)
                   and bool((npr_residual(probe)[:, :, ::2, ::2] == 0).all()), 'NPR definition differs')
    shared.setup(17)
    model = model_for().cuda()
    values = torch.ones(1, 3, 5, 5)
    masked = model.lpd(values)
    shared.require(bool((masked[:, :, 1:-1, 1:-1] == 1).all()) and bool((masked[:, :, 0, 0] == 0).all()),
                   'Masked median center/padding convention differs')
    optimizer = optimizer_for(model)
    shared.engineering(1, 'archived ordinary F_S step')
    archived = archived_step(model, optimizer, batch, 0, microbatch=8, rate_override=shared.previous.legacy.rate_for(0))
    archived_state = state(model, optimizer)
    shared.setup(17)
    model = model_for().cuda()
    optimizer = optimizer_for(model)
    shared.engineering(1, 'V23 F_S step parity')
    repeated = train_step(model, optimizer, batch, 0, profile=True)
    shared.require(equal_tree(archived_state, state(model, optimizer)) and torch.equal(archived['logits'], repeated['logits']),
                   'V23 train_step differs from archived F_S')
    first_state = state(model, optimizer)
    shared.engineering(1, 'ordinary full-state forward replay source')
    first_repeat = train_step(model, optimizer, batch, 1)
    expected_state = state(model, optimizer)
    model.load_state_dict(first_state['model'])
    optimizer.load_state_dict(first_state['optimizer'])
    shared.restore_rng(first_state['rng'])
    shared.engineering(1, 'ordinary full-state replay')
    second_repeat = train_step(model, optimizer, batch, 1)
    shared.require(equal_tree(expected_state, state(model, optimizer)) and torch.equal(first_repeat['logits'], second_repeat['logits']),
                   'V23 model/optimizer/RNG replay differs')
    gradient_checks = []
    for kind in ('C_DUP', 'C_COMP'):
        shared.setup(17)
        model = model_for(kind).cuda()
        optimizer = optimizer_for(model)
        shared.engineering(1, kind + ' new-channel gradient check')
        result = train_step(model, optimizer, batch, 0)
        gradient = model.cbr1[0].weight.grad
        shared.require(bool(torch.isfinite(gradient).all()) and bool((gradient[:, 3:] != 0).any())
                       and bool((model.cbr1[0].weight[:, 3:] != 0).any()), 'New channels failed to learn')
        if kind == 'C_DUP':
            torch.testing.assert_close(gradient[:, :3], gradient[:, 3:], rtol=1e-4, atol=1e-5)
        gradient_checks.append({'model': kind, 'gradient': result['gradient'], 'new_channel_gradient_finite_nonzero': True})
    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    benchmarks = []
    expected_hashes = None
    expected_model = None
    for workers in (0, 2, 4):
        shared.status('preflight_performance', workers=workers)
        shared.setup(17)
        model = model_for('C_COMP').cuda()
        optimizer = optimizer_for(model)
        batches = loader(TrainingImages(members, 'M', 17), Sampler(members, 'M', 17), workers=workers)
        iterator = iter(batches)
        hashes, timing_rows = [], []
        shared.engineering(11, f'discarded throughput benchmark workers={workers}')
        for step in range(11):
            waiting = time.perf_counter()
            current = next(iterator)
            wait_seconds = time.perf_counter() - waiting
            hashes.append(input_hash(current))
            started = time.perf_counter()
            result = train_step(model, optimizer, current, step, profile=step == 10)
            seconds = time.perf_counter() - started
            if step >= 3:
                timing_rows.append({'data_wait_seconds': wait_seconds, 'step_seconds': seconds})
        current_hash = shared.state_hash(model)
        if expected_hashes is None:
            expected_hashes, expected_model = hashes, current_hash
        else:
            shared.require(hashes == expected_hashes and current_hash == expected_model,
                           'Worker tuning changed pixels or model trajectory')
        median = float(np.median([row['data_wait_seconds'] + row['step_seconds'] for row in timing_rows]))
        benchmarks.append({'workers': workers, 'median_step_with_data_seconds': median, 'images_per_second': 32 / median,
                           'mean_data_wait_seconds': float(np.mean([row['data_wait_seconds'] for row in timing_rows])),
                           'H2D_milliseconds': result['H2D_milliseconds'],
                           'forward_backward_milliseconds': result['forward_backward_milliseconds'],
                           'pixels_and_final_state_exact': True})
        del iterator, batches, model, optimizer
        gc.collect()
        torch.cuda.empty_cache()
    workers = min(benchmarks, key=lambda value: value['median_step_with_data_seconds'])['workers']
    saved = torch.load(shared.ROOT / 'runs/V22_M_OLD_s17/checkpoints/resume/block035.pt', map_location='cpu', weights_only=False)
    shared.setup(17)
    model = model_for().cuda()
    model.load_state_dict(saved['model'])
    optimizer = optimizer_for(model)
    optimizer.load_state_dict(saved['optimizer'])
    sampler = Sampler(members, 'M', 17)
    batches = loader(TrainingImages(members, 'M', 17), sampler, workers=workers)
    restore_loader(batches, sampler, saved, 35)
    shared.engineering(2, 'historical b35 complete loader/model/optimizer/RNG resume check')
    replay = []
    for offset, current in enumerate(batches):
        if offset == 2:
            break
        result = train_step(model, optimizer, current, 6125 + offset)
        expected = torch.load(shared.ROOT / f'runs/V22_M_OLD_s17/checks/replay_step{6126 + offset:05d}.pt',
                              map_location='cpu', weights_only=False)
        from history_control_v22.training import batch_digest
        passed = (batch_digest(current) == expected['batch_digest'] and equal_tree(shared.state_cpu(model), expected['model'])
                  and equal_tree(optimizer.state_dict(), expected['optimizer']) and equal_tree(shared.snapshot_rng(), expected['rng'])
                  and torch.equal(batches.generator.get_state(), expected['loader_rng']) and torch.equal(result['logits'], expected['logits']))
        shared.require(passed, 'Historical b35 complete loader resume failed')
        replay.append({'step': 6126 + offset, 'passed': passed})
    checks = gate_checks()
    receipt = {'passed': True, 'at': shared.timestamp(), 'workers': workers, 'initial_checks': initial_checks,
               'gradient_checks': gradient_checks, 'archived_step_parity_exact': True, 'complete_state_replay_exact': True,
               'historical_loader_resume': replay, 'performance': benchmarks, 'synthetic_gate_cases': checks,
               'engineering_updates': shared.budget()['engineering_updates'], 'EMA_created': False,
               'test_images_read': 0, 'delayed_cal_pixels_read': 0}
    shared.freeze(destination, receipt)
    shared.event('preflight_passed', workers=workers, engineering_updates=receipt['engineering_updates'])
    del model, optimizer, batches, saved
    gc.collect()
    torch.cuda.empty_cache()

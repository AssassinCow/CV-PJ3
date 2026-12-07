import copy
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as functional

import restart_v1_core as core


common = core.common


def checks():
    import restart_v1 as engine
    import restart_v1_features as features
    core.setup()
    fit, dev = core.train_rows(), common.split_rows('dev')
    predictor, classifier = core.partitions()
    common.require(not ({row['image_id'] for row in predictor} & {row['image_id'] for row in classifier}), 'Real split overlap')
    rejected = False
    try:
        core.FitDataset(dev)
    except ValueError:
        rejected = True
    common.require(rejected, 'Development images accepted by fit dataset')
    sampler = core.BalancedSampler(fit, 0, 177)
    batches = list(sampler)
    for batch in batches:
        common.require(len(batch) == len({index for index, step in batch}) == 32, 'Duplicate originals')
        common.require([int(fit[index]['label']) for index, step in batch] == [0] * 16 + [1] * 16, 'Unbalanced batch')
    common.require(batches[173:] == list(core.BalancedSampler(fit, 173, 177)), 'Sampler resume differs')
    dataset = core.FitDataset(fit)
    first = dataset[batches[0][0]]
    repeated = dataset[batches[0][0]]
    common.require(torch.equal(first['images'], repeated['images']), 'View determinism failure')
    row = fit[batches[0][0][0]]
    image = core.load_image(row)
    for index, (left, top) in enumerate(first['trace']['xy']):
        patch = core.jpeg(image.crop((left, top, left + 128, top + 128)))
        if first['trace']['flip']:
            patch = patch.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        expected = torch.from_numpy(np.asarray(patch, dtype=np.uint8).copy()).permute(2, 0, 1)
        common.require(torch.equal(expected, first['images'][index]), 'Coordinate or JPEG mismatch')
    common.require(core.area_covered([(0, 0)] * 9) == 128 * 128, 'Duplicate coverage incorrect')
    common.require(core.area_covered([(0, 0), (64, 0)]) == 192 * 128, 'Overlapping coverage incorrect')
    for phase in range(4):
        images = torch.rand(2, 3, 128, 128, device='cuda')
        phases = torch.full((2,), phase, device='cuda', dtype=torch.long)
        inputs, hidden = core.mask_inputs(images, phases)
        changed = torch.where(hidden, 1 - images, images)
        changed_inputs, _ = core.mask_inputs(changed, phases)
        common.require(torch.equal(inputs, changed_inputs), 'Masked target is visible to predictor')
        first_mean, first_gradient = features.neighbor_prediction(images)
        second_mean, second_gradient = features.neighbor_prediction(changed)
        common.require(torch.equal(first_mean[hidden.expand_as(images)], second_mean[hidden.expand_as(images)]), 'B0 target leakage')
        common.require(torch.equal(first_gradient[hidden[:, 0]], second_gradient[hidden[:, 0]]), 'B0 gradient target leakage')
        common.require(int(hidden.sum()) == 2 * 128 * 128 // 4, 'Mask quota mismatch')
    model = core.AttentionDetector().cuda().eval()
    inputs = torch.rand(4, 9, 3, 128, 128, device='cuda') * 2 - 1
    labels = torch.tensor([0., 1., 0., 1.], device='cuda')
    logits, attention, patch_logits = model(inputs, details=True)
    common.require(float((attention - 1 / 9).abs().max()) < 1e-7, 'Attention is not initially uniform')
    common.require(float((logits - patch_logits.mean(1)).abs().max()) < 1e-6, 'Image aggregation mismatch')
    loss = functional.binary_cross_entropy_with_logits(logits, labels)
    loss.backward()
    reference = {name: parameter.grad.detach().clone() for name, parameter in model.named_parameters() if parameter.grad is not None}
    common.require(float(model.attention_score.weight.grad.abs().sum()) > 0, 'Attention scorer has no gradient')
    model.zero_grad(set_to_none=True)
    for offset in range(4):
        partial = functional.binary_cross_entropy_with_logits(model(inputs[offset:offset + 1]), labels[offset:offset + 1], reduction='sum') / 4
        partial.backward()
    numerator = sum((parameter.grad - reference[name]).double().square().sum() for name, parameter in model.named_parameters() if name in reference)
    denominator = sum(values.double().square().sum() for values in reference.values())
    relative_error = float((numerator / denominator).sqrt())
    common.require(relative_error < 1e-4, 'Per-original gradient accumulation differs')
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)
    optimizer.step()
    temporary = core.STATE / 'health/resume.pt'
    temporary.parent.mkdir(parents=True, exist_ok=True)
    configuration = {'health_check': True}
    engine.save_checkpoint(temporary, model, optimizer, 1, configuration, 'health')
    before = common.model_hash(model)
    random_before = torch.rand(4, device='cuda')
    engine.read_checkpoint(temporary, model, optimizer)
    common.require(before == common.model_hash(model) and torch.equal(random_before, torch.rand(4, device='cuda')), 'Checkpoint/RNG resume mismatch')
    del model, optimizer, inputs, reference, numerator, denominator, logits, loss, partial
    torch.cuda.empty_cache()
    predictor_model = core.ConditionalPredictor().cuda().train()
    images = torch.rand(4, 3, 128, 128, device='cuda')
    phases = torch.arange(4, device='cuda')
    loss = core.predictor_loss(predictor_model, images, phases)
    common.require(bool(torch.isfinite(loss)), 'Predictor loss nonfinite')
    loss.backward()
    common.require(all(parameter.grad is not None and bool(torch.isfinite(parameter.grad).all()) for parameter in predictor_model.parameters()), 'Predictor gradient failure')
    with torch.inference_mode():
        mean, sigma = features.prediction(predictor_model.eval(), images)
        values, _ = features.patch_features(images, mean, sigma)
        common.require(values.shape == (4, 21), 'Feature dimensions changed')
        flat = torch.ones_like(images) * .5
        flat_values, zeros = features.patch_features(flat, flat, torch.ones_like(flat) * .1)
        common.require(bool(torch.isfinite(flat_values).all()) and zeros == 24, 'Constant patch feature failure')
    result = {'passed': True, 'at': common.now(), 'source_hashes': core.sources(), 'fit': len(fit), 'dev': len(dev),
              'predictor_R': len(predictor), 'classifier_C': len(classifier), 'mask_and_B0_no_target_leakage': True,
              'uniform_initial_attention': True, 'gradient_accumulation_relative_error': relative_error,
              'checkpoint_and_RNG_resume': True, 'sampler_resume': True, 'feature_and_predictor_gradients': True,
              'first_view_sha256': common.digest(first['trace'])}
    common.save_json(core.STATE / 'preflight.json', result)
    print(json.dumps(result), flush=True)


def benchmark():
    import restart_v1 as engine
    common.require(common.load_json(core.STATE / 'preflight.json')['passed'], 'Preflight must precede benchmark')
    core.setup()
    model = core.AttentionDetector().cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.05)
    loader = engine.fit_loader(core.train_rows(), 0, 100)
    timings, data_waits = [], []
    started = time.monotonic()
    last = started
    micro = 32
    torch.cuda.reset_peak_memory_stats()
    for index, batch in enumerate(loader):
        before = time.monotonic()
        data_waits.append(before - last)
        images = batch['images'].cuda().float() / 127.5 - 1
        labels = batch['labels'].cuda()
        optimizer.zero_grad(set_to_none=True)
        for offset in range(0, 32, micro):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(images[offset:offset + micro])
            loss = functional.binary_cross_entropy_with_logits(logits, labels[offset:offset + micro], reduction='sum') / 32
            common.require(bool(torch.isfinite(loss)), 'Benchmark loss nonfinite')
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        timings.append(time.monotonic() - before)
        last = time.monotonic()
        if index == 0 or (index + 1) % 25 == 0:
            print(json.dumps({'benchmark_step': index + 1, 'loss': float(loss.detach()), 'update_seconds': timings[-1]}), flush=True)
    result = {'at': common.now(), 'steps': 100, 'chosen_micro_originals': micro,
              'mean_seconds_after_warmup': float(np.mean(timings[10:])), 'mean_data_wait_after_warmup': float(np.mean(data_waits[10:])),
              'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'elapsed_seconds': time.monotonic() - started,
              'A1_training_hours_excluding_evaluation': float(np.mean(timings[10:])) * 26250 / 3600,
              'formal_initialization_reset_required': True, 'health_weights_saved_as_candidate': False}
    common.save_json(core.STATE / 'benchmark.json', result)
    print(json.dumps(result), flush=True)

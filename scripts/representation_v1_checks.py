import copy
from collections import Counter
import hashlib
import io
import json
import time

import numpy as np
from PIL import Image
from scipy.special import logsumexp
import torch
from torch.nn import functional

import representation_v1_core as core


def graph_backward(model, globals_batch, locals_batch, labels, micro=4):
    globals_parts, locals_parts = [], []
    for start in range(0, len(labels), micro):
        global_features, local_features = core.encode(model, globals_batch[start:start + micro], locals_batch[start:start + micro], False)
        globals_parts.append(global_features)
        locals_parts.append(local_features)
    loss, _ = core.objective(model, torch.cat(globals_parts), torch.cat(locals_parts), labels, 'T2', .1)
    loss.backward()
    return float(loss.detach())


def gradient_error(first, second):
    error, scale = 0., 0.
    for (name, parameter), (second_name, reference) in zip(first.named_parameters(), second.named_parameters()):
        core.require(name == second_name and (parameter.grad is None) == (reference.grad is None), 'Gradient availability mismatch')
        if parameter.grad is not None:
            error = max(error, float((parameter.grad - reference.grad).abs().max()))
            scale = max(scale, float(reference.grad.abs().max()))
    return {'maximum_absolute_error': error, 'maximum_reference_magnitude': scale, 'relative_maximum_error': error / max(scale, 1e-12)}


def step_once(model, optimizer, globals_batch, locals_batch, labels, amp=True):
    optimizer.zero_grad(set_to_none=True)
    model.train()
    result = core.cached_backward(model, globals_batch, locals_batch, labels, 'T2', .1, micro=4, amp=amp)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return result


def run_checks(fitting, development):
    started = time.monotonic()
    evidence = {}
    metadata = core.load_json(core.ROOT / 'analysis/data_audit/training_image_metadata.json')['records']
    for row in metadata:
        core.require(core.file_hash(core.image_path(row)) == row['file_sha256'], 'Original image changed: ' + row['image_id'])
    evidence['all_8000_original_image_hashes_unchanged'] = True
    try:
        core.TrainingDataset(development[:1])
    except ValueError:
        evidence['dev_rejected_by_training_dataset'] = True
    else:
        raise AssertionError('Development image accepted for training')
    try:
        core.split_rows('test')
    except ValueError:
        evidence['test_rejected_by_training_split_api'] = True
    else:
        raise AssertionError('Test split accepted for fitting')
    exposure = hashlib.sha256()
    blocks_checked = 0
    for block in range(150):
        sampler = core.ExposureSampler(fitting)
        batches = list(sampler.block_batches(block))
        core.require(len(batches) == 44, 'Block update count mismatch')
        for keys in batches:
            exposure.update(core.payload(keys))
            core.require(len(set(index for index, _, _ in keys)) == 128, 'Repeated original in full contrastive batch')
            for label in (0, 1):
                selected = keys[label * 64:(label + 1) * 64]
                core.require(all(int(fitting[index]['label']) == label for index, _, _ in selected), 'Class mixup')
                core.require(Counter(quality for _, _, quality in selected) == {0: 32, 75: 16, 85: 8, 95: 8}, 'JPEG quota mismatch')
        blocks_checked += 1
    full_fingerprint = exposure.hexdigest()
    for next_step in (1, 43, 44, 220, 6599):
        resumed = next(iter(core.ExposureSampler(fitting, next_step, next_step + 1)))
        expected = list(core.ExposureSampler(fitting).block_batches(next_step // 44))[next_step % 44]
        core.require(resumed == expected, 'Sampler resume changed next batch')
    evidence.update(blocks_checked=blocks_checked, sampler_full_fingerprint=full_fingerprint, sampler_resume_passed=True)
    dataset = core.TrainingDataset(fitting)
    keys = next(iter(core.ExposureSampler(fitting, 0, 1)))
    first_items = [dataset[key] for key in keys]
    repeated = dataset[keys[0]]
    core.require(torch.equal(repeated['global'], first_items[0]['global']) and torch.equal(repeated['local'], first_items[0]['local']), 'View RNG is not replayable')
    core.require(repeated['trace'] == first_items[0]['trace'], 'Coordinate trace differs')
    batch = core.collate_training(first_items)
    core.save_json(core.STATE / 'preflight/first_batch_trace.json', batch['traces'])
    evidence['first_batch_pixel_hash'] = {kind: hashlib.sha256(batch[kind].numpy().tobytes()).hexdigest() for kind in ('global', 'local')}
    sample = next(row for row in fitting if row['label'] == '1')
    with Image.open(core.image_path(sample)) as source:
        rgb = source.convert('RGB')
    with io.BytesIO() as buffer:
        rgb.save(buffer, format='PNG')
        buffer.seek(0)
        with Image.open(buffer) as source:
            roundtrip = source.convert('RGB')
    original_views = core.training_views(rgb, sample['image_id'], 0, 0)
    roundtrip_views = core.training_views(roundtrip, sample['image_id'], 0, 0)
    core.require(all(torch.equal(original_views[kind], roundtrip_views[kind]) for kind in ('global', 'local')), 'Lossless file wrapper changed input')
    evidence['lossless_roundtrip_pixels_equal'] = True
    globals_batch, locals_batch = core.normalize(batch['global']), core.normalize(batch['local'])
    indices = [0, 1, 2, 3, 64, 65, 66, 67]
    small_globals, small_locals = globals_batch[indices], locals_batch[indices]
    labels = batch['labels'][indices].cuda()
    positive = core.positive_indices(labels)
    core.require(bool(torch.all(positive != torch.arange(8, device='cuda'))) and bool(torch.all(labels[positive] == labels)), 'Invalid positive ID or class')
    query = torch.randn(8, 12, device='cuda', requires_grad=True)
    bank = torch.randn(8, 12, device='cuda', requires_grad=True)
    actual_loss = core.contrastive(query, bank, labels)
    first_numpy = functional.normalize(query.detach(), dim=-1).cpu().numpy().astype(np.float64)
    second_numpy = functional.normalize(bank.detach(), dim=-1).cpu().numpy().astype(np.float64)
    scores = first_numpy @ second_numpy.T / .1
    label_values, positive_values = labels.cpu().numpy(), positive.cpu().numpy()
    expected_loss = np.mean([logsumexp(np.r_[scores[index, positive_values[index]], scores[index, label_values != label_values[index]]]) - scores[index, positive_values[index]] for index in range(8)])
    core.require(abs(float(actual_loss.detach()) - expected_loss) < 2e-6, 'InfoNCE differs from independent reference')
    actual_loss.backward()
    core.require(query.grad.abs().sum() > 0 and bank.grad.abs().sum() > 0, 'Contrastive keys must receive gradients')
    evidence['independent_infonce_error'] = abs(float(actual_loss.detach()) - expected_loss)
    hashes = []
    for experiment in ('T0', 'T1', 'T2'):
        core.setup()
        instance = core.build_model(experiment)
        hashes.append(core.model_hash(instance))
        del instance
    core.require(len(set(hashes)) == 1, 'ViT initializations not matched')
    evidence['common_vit_initialization_hash'] = hashes[0]
    core.setup()
    cached_model = core.build_model('T2').cuda().train()
    with torch.no_grad():
        from timm.layers import resample_abs_pos_embed
        interpolated = resample_abs_pos_embed(cached_model.pos_embed, new_size=(6, 6), old_size=(14, 14), num_prefix_tokens=1)
        mapped = torch.cat((cached_model.pos_embed[:, :1], cached_model.local_position_map @ cached_model.pos_embed[:, 1:]), dim=1)
        interpolation_error = float((interpolated - mapped).abs().max())
    core.require(interpolation_error <= 1e-7, 'Stable interpolation differs from official bicubic-AA forward')
    evidence['position_interpolation_max_error'] = interpolation_error
    reference_model = copy.deepcopy(cached_model).train()
    beginning = core.rng_state()
    reference_loss = graph_backward(reference_model, small_globals, small_locals, labels)
    core.restore_rng(beginning)
    cached_values = core.cached_backward(cached_model, small_globals, small_locals, labels, 'T2', .1, micro=4, amp=False)
    comparison = gradient_error(cached_model, reference_model)
    core.require(comparison['relative_maximum_error'] <= 1e-4, 'Gradient cache does not match graph-retaining reference')
    core.require(abs(reference_loss - cached_values['loss']) <= 1e-6, 'Cached loss mismatch')
    evidence['gradient_cache_fp32'] = comparison
    del reference_model
    optimizer = core.optimizer_for(cached_model)
    for group in optimizer.param_groups:
        for parameter in group['params']:
            if parameter.ndim <= 1:
                core.require(group['weight_decay'] == 0, 'Bias/norm weight decay mismatch')
    from representation_v1 import checkpoint_read, checkpoint_save
    step_once(cached_model, optimizer, small_globals, small_locals, labels)
    configuration = {'diagnostic_only': True, 'seed': 17}
    checkpoint_path = core.STATE / 'preflight/resume.pt'
    checkpoint_save(checkpoint_path, cached_model, optimizer, 1, None, 'diagnostic', configuration)
    result_first = step_once(cached_model, optimizer, small_globals, small_locals, labels)
    restored_model = core.build_model('T2').cuda()
    restored_optimizer = core.optimizer_for(restored_model)
    checkpoint_read(checkpoint_path, restored_model, restored_optimizer)
    result_second = step_once(restored_model, restored_optimizer, small_globals, small_locals, labels)
    core.require(result_first == result_second, 'Resume changed loss or input-dependent metrics')
    maximum_parameter_error = max(float((parameter - restored).abs().max().detach()) for parameter, restored in zip(cached_model.parameters(), restored_model.parameters()))
    core.require(maximum_parameter_error == 0, 'Resume changed next optimizer update')
    evidence['resume_next_update_max_parameter_error'] = maximum_parameter_error
    initial_losses, final_losses = [], []
    for step in range(50):
        optimizer.zero_grad(set_to_none=True)
        values = core.cached_backward(cached_model, small_globals, small_locals, labels, 'T0', 0., micro=4, amp=True)
        torch.nn.utils.clip_grad_norm_(cached_model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step < 5:
            initial_losses.append(values['bce'])
        if step >= 45:
            final_losses.append(values['bce'])
    core.require(np.mean(final_losses) < np.mean(initial_losses), 'Tiny fixed training set did not learn')
    evidence['tiny_learning_check'] = {'first_5_bce': float(np.mean(initial_losses)), 'last_5_bce': float(np.mean(final_losses)),
                                      'purpose': 'implementation sanity only, not generalization evidence'}
    del cached_model, optimizer, restored_model, restored_optimizer
    torch.cuda.empty_cache()
    timings = {}
    full_labels = batch['labels'].cuda()
    for experiment in ('T2', 'M0'):
        core.setup()
        model = core.build_model(experiment).cuda().train()
        optimizer = core.optimizer_for(model)
        durations = []
        for update in range(3):
            torch.cuda.synchronize()
            update_start = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            values = core.cached_backward(model, globals_batch, locals_batch, full_labels, experiment, .1, micro=64)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize()
            durations.append(time.monotonic() - update_start)
        model.eval()
        with torch.inference_mode():
            global_outputs = model(small_globals[:, 0])
            local_outputs = model(small_locals[:, 0])
        core.require(global_outputs.shape == (8, 1) and local_outputs.shape == (8, 1), 'Model must support both input sizes')
        core.require(torch.isfinite(global_outputs).all() and torch.isfinite(local_outputs).all(), 'Nonfinite inference')
        timings[experiment] = {'seconds_per_full_128_update': float(np.mean(durations[1:])),
                               'parameters': sum(parameter.numel() for parameter in model.parameters()), 'last_health_values': values}
        del model, optimizer
        torch.cuda.empty_cache()
    evidence['throughput'] = timings
    estimate = (3 * timings['T2']['seconds_per_full_128_update'] + timings['M0']['seconds_per_full_128_update']) * core.TOTAL_STEPS
    evidence['estimated_four_run_training_hours_excluding_io_evaluation'] = estimate / 3600
    evidence['estimated_total_hours_planning_range'] = [estimate * 1.25 / 3600, estimate * 1.75 / 3600]
    require_eval = core.evaluation_views(rgb)
    core.require(len(require_eval['global']) == 1 and len(require_eval['local']) <= 5, 'Square-image crop deduplication failed')
    with torch.no_grad():
        reference_logits = torch.tensor([-.5, .1, .8, -1.])
        owners = torch.tensor([0, 0, 1, 1])
        sums = torch.zeros(2).index_add_(0, owners, reference_logits) / torch.tensor([2, 2])
    core.require(torch.allclose(sums, torch.tensor([-.2, -.1])), 'Per-image mean-logit reduction failed')
    test_metrics = core.metrics([{'label': 1, 'logit': .1}, {'label': 1, 'logit': -.1}])
    core.require(test_metrics['auc'] is None and test_metrics['balanced_accuracy'] is None, 'Single-class metrics must not invent AUC/BAcc')
    core.require(core.learning_rate(0) > 0 and abs(core.learning_rate(6599) - 1e-6) < 1e-12, 'Learning rate endpoints wrong')
    evidence['elapsed_seconds'] = time.monotonic() - started
    core.setup()
    return evidence

from collections import Counter
import copy
import gc

import numpy as np
import torch
from torch.nn import functional

from robust_single_v19 import common as shared
from robust_single_v19.data import Sampler, TrainingImages, collate, normalized
from robust_single_v19.models import BranchBatchNorm, Detector, alignment_loss, model_for
from robust_single_v19.training import train_step


def supplement():
    destination = shared.STATE / 'checks/supplement.json'
    if destination.exists():
        shared.require(shared.load(destination)['passed'], 'Invalid supplemental preflight')
        return
    shared.verify()
    shared.status('supplemental_preflight')
    fit = shared.role('fit6800')
    shared.setup(17)
    original = Detector({**shared.configuration('P00_s17'), 'views': 'single', 'BN_momentum': .1})
    expected = shared.load(shared.previous.previous.v16.STATE / 'checks/training_preflight.json')['initial_hashes']['F_S']
    shared.require(shared.state_hash(original) == expected, 'F_S initial state identity failed')
    pixel_config = shared.configuration('F1024_A_NM_s17')
    keys = next(iter(Sampler(fit, pixel_config)))
    current = TrainingImages(fit, pixel_config)
    prior = shared.previous.TrainingImages(fit, 'M', 17)
    shared.require(all(torch.equal(current[key]['images'], prior[key]['images']) for key in keys), 'Single-view processing identity failed')
    bn_checks = []
    for name in ('P00_s17', 'P01_s17'):
        shared.setup(17)
        config = shared.configuration(name)
        dataset = TrainingImages(fit, config)
        keys = next(iter(Sampler(fit, config)))
        batch = collate([dataset[key] for key in keys])
        model = Detector(config).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        train_step(model, optimizer, batch, 1750, config)
        counts = [int(module.num_batches_tracked) for module in model.modules() if isinstance(module, torch.nn.BatchNorm2d)]
        expected_count = 4 if model.auxiliary else 8
        shared.require(counts and all(value == expected_count for value in counts), 'BN update count failed')
        bn_checks.append({'name': name, 'updates_per_branch': expected_count, 'modules': len(counts), 'discarded_updates': 1})
        del model, optimizer
        gc.collect()
        torch.cuda.empty_cache()
    anchor = {'alignment': torch.randn(8, 128, requires_grad=True)}
    encoded = {'alignment': torch.randn(8, 128, requires_grad=True)}
    loss = alignment_loss(anchor, encoded).mean()
    native_gradient, encoded_gradient = torch.autograd.grad(loss, (anchor['alignment'], encoded['alignment']), allow_unused=True)
    shared.require(native_gradient is None and bool(torch.isfinite(encoded_gradient).all()), 'Stop-gradient direction failed')
    shared.setup(17)
    model = Detector(shared.configuration('P10_s17')).cuda().train()
    captured = []
    handle = model.avg_pool.register_forward_hook(lambda module, inputs, output: captured.append(output.detach().flatten(1).clone()))
    inputs = torch.stack(batch['native'][:8]).cuda()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        description = model.describe(normalized(inputs))
    handle.remove()
    shared.require(torch.equal(description['alignment'].detach(), captured[0]), 'Alignment was changed by classifier dropout')
    del model, description, captured
    statistics = []
    config = shared.configuration('F1024_C_COV32_s17')
    model = Detector(config).cuda().eval()
    checkpoint = shared.ROOT / 'runs/V18_C_COV32_s17/checkpoints/raw/block040.pt'
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=False)['model'])
    dataset = TrainingImages(shared.role('diagnostic256'), {**config, 'views': 'paired'})
    sampling = Sampler(shared.role('diagnostic256'), {**config, 'views': 'paired'})
    for batch_index, keys in enumerate(sampling):
        batch = collate([dataset[key] for key in keys])
        for view, field in (('native', 'native'), ('encoded', 'images')):
            norms = {key: [] for key in ('mean', 'std', 'cov')}
            with torch.inference_mode():
                for offset in range(0, 32, 8):
                    inputs = torch.stack(batch[field][offset:offset + 8]).cuda()
                    output = model.describe(normalized(inputs))
                    for key in norms:
                        norms[key].extend(output[key].norm(dim=1).cpu().tolist())
            statistics.append({'batch': batch_index, 'view': view,
                               **{key + '_L2_mean': float(np.mean(values)) for key, values in norms.items()},
                               **{key + '_L2_median': float(np.median(values)) for key, values in norms.items()}})
        if batch_index == 7:
            break
    del model
    numerical = []
    from representation_v18.models import covariance_root
    for amplitude in (0., 1e-8, 1.):
        values = (amplitude * torch.randn(2, 32, 8, 8, device='cuda', dtype=torch.bfloat16)).requires_grad_()
        with torch.autocast('cuda', enabled=False):
            floating = values.float().flatten(2)
            centered = floating - floating.mean(2, keepdim=True)
            standard = (centered.square().sum(2).div(63).clamp_min(0) + 1e-6).sqrt()
            root = covariance_root(values)
            loss = standard.sum() + root.square().sum()
        gradient = torch.autograd.grad(loss, values)[0]
        shared.require(bool(torch.isfinite(standard).all() and torch.isfinite(root).all() and torch.isfinite(gradient).all()), 'Mixed-statistics finite gradient failed')
        numerical.append({'amplitude': amplitude, 'finite_forward_backward': True, 'input': 'BF16', 'statistics': 'FP32'})
    contributions = []
    for name in ('H_MS_s17', 'H_MIX_s17'):
        shared.setup(17)
        config = shared.configuration(name)
        model = Detector(config).cuda().eval()
        inputs = torch.stack(batch['images'][:8]).cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            output = model.describe(normalized(inputs))
        widths = (32, output['representation'].shape[1] - 32)
        start = 0
        blocks = []
        for width in widths:
            selected = output['representation'][:, start:start + width].float()
            weights = model.logit[-1].weight[:, start:start + width].float()
            blocks.append({'dimensions': width, 'L2_mean': float(selected.detach().norm(dim=1).mean()),
                           'RMS_mean': float(selected.detach().square().mean(1).sqrt().mean()),
                           'absolute_linear_contribution_mean': float((selected.detach() * weights.detach()).sum(1).abs().mean())})
            start += width
        gradients = torch.autograd.grad(output['logits'].float().sum(), tuple(model.projection.parameters()))
        shared.require(all(bool(torch.isfinite(value).all()) for value in gradients), 'Statistical-head gradient failed')
        contributions.append({'name': name, 'blocks': blocks, 'finite_projection_gradient': True})
        del model, output
    shared.save(destination, {'passed': True, 'F_S_initialization_exact': True,
                'single_processing_pixels_exact': True, 'BN_checks': bn_checks,
                'stop_gradient_direction': True, 'statistical_block_norms': statistics,
                'alignment_before_dropout_exact': True,
                'numerical_edge_cases': numerical, 'initial_head_contributions': contributions,
                'discarded_optimizer_updates': 2, 'training_originals_only': True})
    gc.collect()
    torch.cuda.empty_cache()
    shared.event('supplemental_preflight_complete', passed=True)


def conditional_preflight(name):
    destination = shared.STATE / 'checks' / (name + '_topology.json')
    if destination.exists():
        shared.require(shared.load(destination)['passed'], 'Conditional preflight failed')
        return
    shared.setup(17)
    config = shared.configuration(name)
    members = shared.role(config['fit_role'])
    dataset = TrainingImages(members, config)
    keys = next(iter(Sampler(members, config)))
    batch = collate([dataset[key] for key in keys])
    model = model_for(config).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    first = train_step(model, optimizer, batch, 1750, config)
    saved = {'model': shared.state_cpu(model), 'optimizer': copy.deepcopy(optimizer.state_dict()), 'rng': shared.snapshot_rng()}
    expected = train_step(model, optimizer, batch, 1751, config)
    expected_hash = shared.state_hash(model)
    model.load_state_dict(saved['model'])
    optimizer.load_state_dict(saved['optimizer'])
    shared.restore_rng(saved['rng'])
    observed = train_step(model, optimizer, batch, 1751, config)
    shared.require(expected_hash == shared.state_hash(model) and torch.equal(expected['logits'], observed['logits']), 'Conditional exact recovery failed')
    shared.save(destination, {'passed': True, 'name': name, 'exact_recovery': True, 'first_loss': first['loss'],
                'discarded_optimizer_updates': 3, 'parameters': sum(value.numel() for value in model.parameters())})
    del model, optimizer, saved
    gc.collect()
    torch.cuda.empty_cache()

from collections import Counter
import copy
import gc
import hashlib

import torch
from torch.nn import functional

from representation_v18 import common as shared
from representation_v18.models import Median8, covariance_root
from representation_v18.runner import train_step


def prepare():
    proof = shared.STATE / 'checks/preflight.json'
    if proof.exists():
        shared.require(shared.load(proof)['passed'], 'Invalid preflight marker')
        shared.verify()
        return
    shared.previous.verify()
    for name in ('fit6800', 'fit5946', 'select600', 'select_panel256', 'cal600', 'dev1200',
                 'target627', 'target_panel256', 'cal_fit300', 'cal_check300'):
        shared.table(shared.STATE / 'roles' / (name + '.csv'), shared.previous.role(name))
    fit, dev = shared.role('fit6800'), shared.role('dev1200')
    shared.require(len(fit) == 6800 and len(dev) == 1200 and not {row['image_id'] for row in fit} & {row['image_id'] for row in dev}, 'Fit/dev overlap')
    shared.require(not {row['image_id'] for row in shared.role('fit5946')} & {row['image_id'] for row in shared.role('target627')}, 'Target overlap')
    subset = []
    for label in ('0', '1'):
        members = sorted([row for row in shared.role('select600') if row['label'] == label],
                         key=lambda row: hashlib.sha256(('V18-scale|' + row['image_id']).encode()).hexdigest())
        subset.extend(members[:64])
    shared.table(shared.STATE / 'roles/scale128.csv', subset)
    pixel_checks = []
    for recipe in ('M', 'N0', 'S0', 'D_256', 'D_NEAR'):
        keys = next(iter(shared.Sampler(fit, recipe)))
        dataset = shared.TrainingImages(fit, recipe)
        for label in ('0', '1'):
            chosen = [key for key in keys if fit[key[0]]['label'] == label]
            shared.require(Counter(key[4] for key in chosen) == {'raw': 6, 'JPEG95': 2, 'JPEG75': 8}, 'Class JPEG quota')
            expected = {'raw': 6, 'direct': 10} if recipe == 'N0' else {'raw': 6, 'direct': 4, 'pre': 3, 'mid': 3}
            shared.require(Counter(key[5] for key in chosen) == expected, 'Class chain quota')
        for key in keys:
            shared.require(dataset[key]['images'].shape == (3, 512, 512), 'Invalid native512 input')
        if recipe in ('M', 'N0', 'S0'):
            reference = shared.previous.TrainingImages(fit, recipe)
            shared.require(all(torch.equal(dataset[key]['images'], reference[key]['images']) for key in keys), 'Frozen processing pixel mismatch')
        pixel_checks.append({'recipe': recipe, 'images': 32, 'passed': True})
    shared.setup()
    images = torch.randn(2, 3, 16, 16)
    median = Median8()
    shift_error = float(((images + .25 - median(images + .25)) - (images - median(images)))[:, :, 1:-1, 1:-1].abs().max())
    shared.require(shift_error < 1e-6, 'Median8 interior affine property')
    spectra = []
    for rank in (0, 3, 32):
        values = torch.randn(2, 32, 12, 12, requires_grad=True)
        with torch.no_grad():
            values[:, rank:] = 0
        restored = covariance_root(values)
        centered = values.double().flatten(2)
        centered = centered - centered.mean(2, keepdim=True)
        covariance = centered @ centered.transpose(1, 2) / (centered.shape[2] - 1)
        identity = torch.eye(32).double()[None]
        trace = covariance.diagonal(dim1=1, dim2=2).sum(1)
        covariance = covariance + (1e-4 * trace / 32)[:, None, None] * identity
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        exact = (eigenvectors * eigenvalues.clamp_min(0).sqrt()[:, None]) @ eigenvectors.transpose(1, 2)
        error = float((restored.double() - exact).norm() / exact.norm().clamp_min(1e-12))
        reconstruction = float((restored.double() @ restored.double() - covariance).norm() / covariance.norm().clamp_min(1e-12))
        scale_error = float((covariance_root(values * 2) - restored * 2).abs().max())
        restored.square().sum().backward()
        shared.require(bool(torch.isfinite(values.grad).all()) and bool(torch.isfinite(restored).all()) and scale_error < 1e-5, 'Covariance numerical failure')
        spectra.append({'rank': rank, 'relative_root_error': error, 'relative_square_error': reconstruction, 'scale_error': scale_error})
    keys = next(iter(shared.Sampler(fit, 'M')))
    batch = shared.collate([shared.TrainingImages(fit, 'M')[key] for key in keys])
    checks = []
    initial = shared.load(shared.previous.v16.STATE / 'checks/training_preflight.json')['initial_hashes']['F_S']
    for variant in shared.BASES:
        name = variant + '_s17'
        shared.setup()
        config = shared.configuration(name)
        model = shared.model_for(config).cuda()
        initial_hash = shared.previous.old.base.bridge.legacy.state_hash(model)
        if config['pooling'] == 'original' and config['operator'] != 'learned_predictor':
            shared.require(initial_hash == initial, 'Ferret common initialization differs')
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        first = train_step(model, optimizer, batch, 0, config)
        saved = {'model': shared.previous.old.base.bridge.state_cpu(model), 'optimizer': copy.deepcopy(optimizer.state_dict()),
                 'rng': shared.previous.old.base.bridge.legacy.rng_state()}
        expected = train_step(model, optimizer, batch, 1, config)
        expected_hash = shared.previous.old.base.bridge.legacy.state_hash(model)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        shared.previous.old.base.bridge.legacy.restore_rng(saved['rng'])
        observed = train_step(model, optimizer, batch, 1, config)
        shared.require(expected_hash == shared.previous.old.base.bridge.legacy.state_hash(model) and torch.equal(expected['logits'], observed['logits']), 'Exact restore failure: ' + name)
        shared.require(first['backward_calls'] == 32 // config['microbatch'], 'Gradient accumulation count')
        checks.append({'name': name, 'loss': first['loss'], 'gradient': first['gradient'], 'backward_calls': first['backward_calls'],
                       'parameters': sum(parameter.numel() for parameter in model.parameters()), 'exact_restore': True,
                       'peak_cuda_bytes': torch.cuda.max_memory_allocated(), 'discarded_updates': 3})
        shared.event('variant_preflight_complete', **checks[-1])
        del model, optimizer, saved
        gc.collect()
        torch.cuda.empty_cache()
    logits = torch.randn(32, requires_grad=True)
    labels = torch.tensor([0., 1.] * 16)
    full = functional.binary_cross_entropy_with_logits(logits, labels, reduction='sum') / 32
    full_gradient = torch.autograd.grad(full, logits, retain_graph=True)[0]
    accumulated = sum(functional.binary_cross_entropy_with_logits(logits[offset:offset + 8], labels[offset:offset + 8], reduction='sum') / 32 for offset in range(0, 32, 8))
    accumulated_gradient = torch.autograd.grad(accumulated, logits)[0]
    shared.require(torch.allclose(full_gradient, accumulated_gradient, atol=1e-8), 'Loss scaling mismatch')
    hashes = {str((shared.ROOT / path).relative_to(shared.ROOT)): expected for path, expected in shared.load(shared.previous.STATE / 'contract.json')['source_hashes'].items()}
    paths = [shared.PLAN] + [shared.ROOT / 'scripts/representation_v18' / name for name in ('__init__.py', 'models.py', 'common.py', 'runner.py', 'prepare.py', 'entry.py')]
    paths += list((shared.STATE / 'roles').glob('*.csv'))
    hashes.update({str(path.relative_to(shared.ROOT)): shared.digest(path) for path in paths})
    shared.freeze(shared.STATE / 'training_contract.json', {'source_hashes': hashes, 'ordinary_only': True,
                  'user_authorized': True, 'maximum_updates': 98000, 'maximum_runs': 14, 'at': shared.timestamp()})
    shared.save(proof, {'passed': True, 'models': checks, 'pixel_checks': pixel_checks, 'median8_interior_shift_error': shift_error,
                'covariance_spectra': spectra, 'loss_scaling_check': True, 'discarded_optimizer_updates': 24, 'formal_updates': 0,
                'test_training': False, 'EMA_states_created': 0})
    shared.event('preflight_complete', formal_updates=0, discarded_updates=24)

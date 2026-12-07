from collections import Counter
import copy
import gc
import hashlib
import json
from unittest.mock import patch

import numpy as np
import torch

from domain_v15 import common as shared
from domain_v15.models import model_for
from domain_v15.runner import train_step


TRAINING_SOURCES = ['__init__.py', 'common.py', 'models.py', 'diagnostics.py', 'entry.py',
                    'prepare.py', 'runner.py', 'review.py', 'decisions.py', 'execution.py']


def exposure_audit():
    findings = []
    for fit_name, reference_name in [('fit6800', 'P68_B0'), ('fit5946', 'V12_D0')]:
        rows = shared.role(fit_name)
        for variant in ('B1', 'B2', 'B3'):
            sampler = shared.Sampler(rows, variant)
            coverage, chains, qualities = Counter(), Counter(), Counter()
            for block_index in range(40):
                sampler.epoch = block_index
                identities = []
                for keys in sampler:
                    for label in ('0', '1'):
                        selected = [key for key in keys if rows[key[0]]['label'] == label]
                        expected = {'raw': 1, 'JPEG95': 3, 'JPEG75': 12} if variant == 'B2' else {'raw': 6, 'JPEG95': 2, 'JPEG75': 8}
                        shared.require(Counter(key[4] for key in selected) == expected, 'Processing class quota differs')
                        chain = Counter(key[5] for key in selected)
                        shared.require(chain['raw'] == expected['raw'] and chain['direct'] == (6 if variant == 'B2' else 4), 'Chain quota')
                        shared.require(chain['pre'] + chain['mid'] == (9 if variant == 'B2' else 6), 'Pre/mid quota')
                    for key in keys:
                        row = rows[key[0]]
                        identities.append((row['image_id'], row['label']))
                        coverage[row['image_id']] += 1
                        chains[key[5]] += 1
                        qualities[key[4]] += 1
                reference = shared.read_rows(shared.ROOT / f'runs/{reference_name}_s17/exposure/epoch{block_index + 1:03d}.csv')
                shared.require(identities == [(row['image_id'], row['label']) for row in reference], 'Original exposure differs')
            shared.require(len(coverage) == len(rows) and sum(coverage.values()) == 224000, 'Training coverage missing IDs')
            findings.append({'variant': variant, 'fit_role': fit_name, 'unique_images': len(coverage),
                             'exposures': sum(coverage.values()), 'quality_counts': dict(qualities), 'chain_counts': dict(chains)})
    shared.save(shared.STATE / 'checks/exposure.json', {'passed': True, 'findings': findings, 'test_used': False})


def prepare():
    if (shared.STATE / 'checks/training_preflight.json').exists():
        shared.verify_stage('training')
        shared.require(shared.load(shared.STATE / 'checks/training_preflight.json')['passed'], 'Preflight incomplete')
        return
    shared.require((shared.STATE / 'stage_A/result.json').exists(), 'Stage A must complete first')
    shared.prepare_roles()
    shared.source_snapshot('training', TRAINING_SOURCES)
    exposure_audit()
    reference_config = shared.load(shared.ROOT / 'runs/P68_B0_s17/config.json')
    for step in range(7000):
        reference = shared.base.old.parent.experiment.rate_for(reference_config, step)
        shared.require(abs(reference - shared.rate_for(step)) < 1e-14, 'Learning-rate trajectory differs')
    findings, initial_hashes, states = [], {}, {}
    with patch.object(shared, 'processing_parent', return_value='B1'):
        rows = shared.role('fit6800')
        dataset = shared.TrainingImages(rows, 'B1')
        keys = next(iter(shared.Sampler(rows, 'B1')))
        full = shared.collate([dataset[key] for key in keys])
        small = {**full, 'images': full['images'][:4], 'labels': full['labels'][:4], 'image_ids': full['image_ids'][:4]}
        for variant in ('B1', 'B2', 'B3', 'C1', 'E0', 'E1', 'E2'):
            shared.setup()
            shared.status('training_preflight', variant=variant)
            model = model_for(variant).cuda()
            initial_hashes[variant] = shared.base.bridge.legacy.state_hash(model)
            if variant == 'B1':
                expected = shared.load(shared.ROOT / 'runs/P68_B0_s17/environment.json')['initial_weights_sha256']
                shared.require(initial_hashes[variant] == expected, 'NPR initialization differs from original B0')
            states[variant] = shared.base.bridge.state_cpu(model)
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
            smoothing = .05 if variant == 'C1' else 0.
            first = train_step(model, optimizer, small, 0, smoothing, rate_override=1e-5)
            saved = {'model': shared.base.bridge.state_cpu(model), 'optimizer': copy.deepcopy(optimizer.state_dict()),
                     'rng': shared.base.bridge.legacy.rng_state()}
            path = shared.STATE / f'checks/preflight_{variant}.pt'
            shared.save_checkpoint(path, saved)
            expected_result = train_step(model, optimizer, small, 1, smoothing, rate_override=1e-5)
            expected_hash = shared.base.bridge.legacy.state_hash(model)
            restored = torch.load(path, map_location='cpu', weights_only=False)
            model.load_state_dict(restored['model'])
            optimizer.load_state_dict(restored['optimizer'])
            shared.base.bridge.legacy.restore_rng(restored['rng'])
            repeated = train_step(model, optimizer, small, 1, smoothing, rate_override=1e-5)
            shared.require(expected_hash == shared.base.bridge.legacy.state_hash(model) and torch.equal(expected_result['logits'], repeated['logits']), 'Exact recovery failed')
            if variant in ('E0', 'E1', 'E2'):
                shared.require(any(parameter.grad is not None and bool(parameter.grad.abs().max() > 0) for parameter in model.parameters()), 'New expert has no gradients')
            findings.append({'variant': variant, 'passed': True, 'parameters': sum(parameter.numel() for parameter in model.parameters()),
                             'exact_recovery': True, 'first_loss': first['objective'], 'discarded_optimizer_updates': 3})
            shared.save(shared.STATE / 'checks/preflight_progress.json', findings)
            del model, optimizer, saved, restored
            gc.collect(); torch.cuda.empty_cache()
        for variant in ('B2', 'B3', 'C1', 'E0', 'E2'):
            shared.require(all(torch.equal(value, states[variant][name]) for name, value in states['B1'].items()), 'Public random initialization differs')
        shared.require(all(torch.equal(value, states['E1'][name]) for name, value in states['E0'].items() if not name.startswith('fc1.')), 'E1 trunk initialization differs')
        shared.setup()
        rgb, statistics = model_for('E0').cuda().eval(), model_for('E1').cuda().eval()
        rgb.load_state_dict(states['E0']); statistics.load_state_dict(states['E1'])
        with torch.inference_mode():
            inputs = torch.stack(small['images']).cuda()
            identity_error = float((shared.forward(rgb, inputs) - shared.forward(statistics, inputs)).abs().max())
        shared.require(identity_error < 1e-6, 'MeanStd identity initialization failed')
        del rgb, statistics
        gc.collect(); torch.cuda.empty_cache()
    shared.save(shared.STATE / 'checks/training_preflight.json', {'passed': True, 'initial_hashes': initial_hashes,
                'checks': findings, 'MeanStd_initial_max_logit_error': identity_error, 'discarded_optimizer_updates': 21,
                'EMA_states_created': 0, 'test_used': False, 'learning_rate_all7000_steps_identical': True,
                'role_and_exposure_passed': True, 'at': shared.timestamp()})
    shared.save(shared.STATE / 'resource_accounting.json', {'discarded_preflight_updates': 21, 'formal_updates': 0,
                'EMA_updates': 0, 'interruption_overhead': [], 'ordinary_weights_only': True})
    shared.event('training_preflight_complete', discarded_optimizer_updates=21, EMA=False)

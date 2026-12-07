from collections import Counter
import copy
import gc
import hashlib
from pathlib import Path
import time

import torch
from torch.nn import functional

from hypotheses_v16 import common as shared
from hypotheses_v16.models import margin_loss, model_for
from hypotheses_v16.runner import microbatch_order, train_step


def freeze_contract():
    paths = sorted((shared.ROOT / 'scripts/hypotheses_v16').glob('*.py')) + [shared.PLAN]
    paths += [shared.ROOT / 'scripts/domain_v15_resume.py']
    paths += [shared.ROOT / 'research/debias_v5/content/annotations.csv']
    paths += [shared.ROOT / 'scripts/processing_bridge_v2_review.py']
    paths += [shared.STATE / 'implementation_repair.json']
    hashes = {str(path.relative_to(shared.ROOT)): shared.digest(path) for path in paths}
    hashes.update(shared.load(shared.previous.STATE / 'contracts/training.json')['source_hashes'])
    shared.freeze(shared.STATE / 'contract.json', {'source_hashes': hashes, 'V15_contract_sha256': shared.digest(shared.previous.STATE / 'contracts/training.json'),
                  'ordinary_weights_only': True, 'authorised': True, 'adapter': 'Bound Python function globals; frozen V15 bytecode and sources preserved'})


def mathematics():
    scores = torch.tensor([-.8, -.2, .3, .6, .9], dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([1., 0., 1., 0., 1.], dtype=torch.float64)
    first = functional.binary_cross_entropy_with_logits(8 * (.3 - scores), labels, reduction='none')
    second = margin_loss(scores, labels, .3, .3)
    gradient_first = torch.autograd.grad(first.sum(), scores, retain_graph=True)[0]
    gradient_second = torch.autograd.grad(second.sum(), scores)[0]
    shared.require(torch.allclose(first, second, atol=1e-14, rtol=1e-14) and torch.allclose(gradient_first, gradient_second, atol=1e-14, rtol=1e-14), 'Coincident margin BCE equivalence failed')
    for label in (0., 1.):
        similarity = torch.tensor([-.5, .8], requires_grad=True)
        loss = margin_loss(similarity, torch.full_like(similarity, label))
        derivative = torch.autograd.grad(loss.sum(), similarity)[0]
        shared.require(bool((derivative < 0).all()) if label == 0 else bool((derivative > 0).all()), 'Center supervision direction reversed')
    shared.require(bool(((8 * (.3 - torch.tensor([.8, -.5])) >= 0) == torch.tensor([False, True])).all()), 'AI threshold direction reversed')
    shared.save(shared.STATE / 'checks/mathematics.json', {'passed': True, 'coincident_margin_loss_and_gradient': True, 'class_directions': True})


def exposure():
    results = []
    for role, reference in [('fit6800', 'B1'), ('fit5946', 'T_B1')]:
        members = shared.role(role)
        sampler = shared.Sampler(members, 'F_S')
        seen = Counter()
        for block in range(40):
            sampler.epoch = block
            rows = []
            for keys in sampler:
                for label in ('0', '1'):
                    selected = [key for key in keys if members[key[0]]['label'] == label]
                    shared.require(Counter(key[4] for key in selected) == {'raw': 6, 'JPEG95': 2, 'JPEG75': 8}, 'Quality exposure differs')
                    shared.require(Counter(key[5] for key in selected) == {'raw': 6, 'direct': 4, 'pre': 3, 'mid': 3}, 'Chain exposure differs')
                rows.extend((members[key[0]]['image_id'], members[key[0]]['label'], key[4], key[5], str(key[6]), key[7]) for key in keys)
            old = shared.read_rows(shared.previous.run_path(reference) / f'exposure/block{block + 1:03d}.csv')
            expected = [(row['image_id'], row['label'], row['condition'], row['chain'], row['scale'], row['kernel']) for row in old]
            shared.require(rows == expected, 'Matched B1 exposure differs')
            seen.update(row[0] for row in rows)
        shared.require(len(seen) == len(members) and sum(seen.values()) == 224000, 'Fit coverage missing')
        results.append({'role': role, 'unique_IDs': len(seen), 'exposures': sum(seen.values()), 'all40_blocks_exactly_match_B1': True})
    shared.save(shared.STATE / 'checks/exposure.json', {'passed': True, 'results': results})


def prepare():
    proof = shared.STATE / 'checks/training_preflight.json'
    if proof.exists():
        shared.verify_stage()
        shared.require(shared.load(proof)['passed'], 'Incomplete V16 preflight')
        return
    shared.require(shared.load(shared.previous.STATE / 'completion.json')['completed'], 'V15 must finish first')
    freeze_contract()
    mathematics()
    exposure()
    shared.setup()
    members = shared.role('fit6800')
    dataset = shared.TrainingImages(members, 'F_S')
    keys = next(iter(shared.Sampler(members, 'F_S')))
    batch = shared.collate([dataset[key] for key in keys])
    order = microbatch_order(batch['labels'])
    shared.require(sorted(order) == list(range(32)), 'BN reorder dropped an original')
    for microbatch in (4, 8):
        for offset in range(0, 32, microbatch):
            shared.require(Counter(batch['labels'][order[offset:offset + microbatch]].tolist()) == {0.: microbatch // 2, 1.: microbatch // 2}, 'BN reorder class imbalance')
    shared.save(shared.STATE / 'checks/BN_microbatch_order.json', {'passed': True, 'original_labels': batch['labels'].tolist(),
                'forward_order': order, 'microbatch_4_and_8_balanced': True, 'logits_restored_to_original_order': True})
    findings, initial, states = [], {}, {}
    ferret_microbatch = 8
    for variant in ('F_B', 'F_S', 'N_D1', 'G1', 'G2'):
        attempts = (8, 4) if variant == 'F_B' else (ferret_microbatch if variant.startswith('F_') else 8,)
        for microbatch in attempts:
            shared.setup()
            model = model_for(variant).cuda()
            initial[variant] = shared.base.bridge.legacy.state_hash(model)
            states[variant] = shared.base.bridge.state_cpu(model)
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
            shared.status('training_preflight', variant=variant, microbatch=microbatch)
            torch.cuda.reset_peak_memory_stats()
            started = time.monotonic()
            updates = 0
            try:
                first = train_step(model, optimizer, batch, 0, microbatch=microbatch, rate_override=1e-5)
                updates += 1
                path = shared.STATE / f'checks/preflight_{variant}.pt'
                shared.save_checkpoint(path, {'model': shared.base.bridge.state_cpu(model), 'optimizer': copy.deepcopy(optimizer.state_dict()), 'rng': shared.base.bridge.legacy.rng_state()})
                expected = train_step(model, optimizer, batch, 1, microbatch=microbatch, rate_override=1e-5)
                updates += 1
                expected_hash = shared.base.bridge.legacy.state_hash(model)
                saved = torch.load(path, map_location='cpu', weights_only=False)
                model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
                shared.base.bridge.legacy.restore_rng(saved['rng'])
                repeated = train_step(model, optimizer, batch, 1, microbatch=microbatch, rate_override=1e-5)
                updates += 1
                shared.require(expected_hash == shared.base.bridge.legacy.state_hash(model) and torch.equal(expected['logits'], repeated['logits']), 'Exact model/optimizer/RNG recovery failed')
                if variant.startswith('G'):
                    shared.require(model.real_center.grad is not None and bool(model.real_center.grad.norm() > 0), 'Center gradient missing')
                result = {'variant': variant, 'passed': True, 'microbatch': microbatch, 'parameters': sum(parameter.numel() for parameter in model.parameters()),
                          'peak_cuda_bytes': torch.cuda.max_memory_allocated(), 'seconds': time.monotonic() - started,
                          'first_loss': first['objective'], 'discarded_updates': updates, 'exact_recovery': True}
                if variant.startswith('F_'):
                    result['BN_statistics_microbatch'] = microbatch
                    result['BN_updates_per_optimizer_update'] = 32 // microbatch
                findings.append(result)
                if variant == 'F_B':
                    ferret_microbatch = microbatch
                del saved, expected, repeated
                break
            except torch.cuda.OutOfMemoryError as error:
                findings.append({'variant': variant, 'passed': False, 'microbatch': microbatch, 'error': str(error),
                                 'discarded_updates': updates, 'failed_attempt_preserved': True})
                shared.save(shared.STATE / 'checks/preflight_attempts.json', findings)
                if variant != 'F_B' or microbatch == 4:
                    raise
            finally:
                del model, optimizer
                gc.collect(); torch.cuda.empty_cache()
        shared.save(shared.STATE / 'checks/preflight_attempts.json', findings)
    baseline_hash = shared.load(shared.previous.STATE / 'checks/training_preflight.json')['initial_hashes']['B1']
    shared.require(initial['N_D1'] == baseline_hash, 'Delayed pooling weights differ')
    shared.require(all(torch.equal(value, states['G2'][name]) for name, value in states['G1'].items()), 'G1/G2 random initialization differs')
    shared.setup()
    base = model_for('N_D1')
    for variant in ('G1', 'G2'):
        shared.require(all(torch.equal(value, states[variant][name]) for name, value in base.state_dict().items() if not name.startswith('fc1.')), 'Geometry shared trunk differs')
    for variant in ('G1', 'G2', 'N_D1'):
        model = model_for(variant).cuda().eval()
        model.load_state_dict(states[variant])
        with torch.inference_mode():
            values = shared.forward(model, torch.stack(batch['images'][:2]).cuda())
        if variant == 'G1':
            first_logits = values.cpu()
        elif variant == 'G2':
            shared.require(torch.equal(first_logits, values.cpu()), 'G1/G2 initial logits differ')
        else:
            shapes = {}
            hooks = [module.register_forward_hook(lambda module, inputs, output, name=name: shapes.update({name: list(output.shape)}))
                     for name, module in [('conv1', model.conv1), ('first_bottleneck', model.layer1[0]), ('maxpool', model.maxpool), ('layer2', model.layer2)]]
            with torch.inference_mode():
                shared.forward(model, torch.stack(batch['images'][:1]).cuda())
            for hook in hooks:
                hook.remove()
            shared.require(shapes['first_bottleneck'][-2:] == [256, 256] and shapes['layer2'][-2:] == [64, 64], 'Delayed pooling geometry differs')
            shared.save(shared.STATE / 'checks/delayed_shapes.json', shapes)
        del model
        gc.collect(); torch.cuda.empty_cache()
    shared.save(proof, {'passed': True, 'initial_hashes': initial, 'ferret_microbatch': ferret_microbatch,
                'findings': findings, 'discarded_optimizer_updates': sum(row['discarded_updates'] for row in findings),
                'test_used': False, 'EMA_states_created': 0, 'at': shared.timestamp()})
    shared.event('training_preflight_complete', ferret_microbatch=ferret_microbatch, EMA=False)

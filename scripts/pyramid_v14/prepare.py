from collections import Counter
import copy
import gc
import hashlib
import math
from pathlib import Path
import shutil
import time

import numpy as np
from PIL import Image
import torch

from pyramid_v14 import common as shared
from pyramid_v14.models import chroma, model_for, pyramid
from src.data import sample_rng, to_tensor


def ordered(rows, salt):
    return sorted(rows, key=lambda row: hashlib.sha256((salt + '|' + row['image_id']).encode()).hexdigest())


def sample_groups(rows, count, salt, groups):
    counts = Counter(shared.old.historical_group(row) for row in rows)
    weights = {group: count * counts[group] / len(rows) for group in groups}
    quota = {group: math.floor(weights[group]) for group in groups}
    remainder = count - sum(quota.values())
    for group in sorted(groups, key=lambda group: (-(weights[group] - quota[group]), groups.index(group)))[:remainder]:
        quota[group] += 1
    selected = sum([ordered([row for row in rows if shared.old.historical_group(row) == group], salt)[:quota[group]]
                    for group in groups], [])
    shared.require(len(selected) == count, 'Stratified allocation failed')
    return selected


def prepare_roles():
    source = shared.ROOT / 'splits/transfer_v12_20261130'
    roles = {name: shared.read_rows(source / (filename + '.csv')) for name, filename in
             [('fit6800', 'fit6800'), ('fit5946', 'fit_D0'), ('target627', 'target627'),
              ('dev1200', 'dev1200'), ('select600', 'select600'), ('cal600', 'cal600'), ('target_panel256', 'panel256')]}
    roles['old_panel256'] = shared.old.roles()['panel256']
    real_groups = ['short_le250', 'short251_400', 'short401_600', 'short_gt600', 'unmatched']
    ai_groups = ['128x128', '256x256', '512x512', '1024x1024']
    reference = sample_groups([row for row in roles['fit5946'] if row['label'] == '0'], 400, 'V14-reference-real400', real_groups)
    main_ai = sample_groups([row for row in roles['fit6800'] if row['label'] == '1'], 400, 'V14-main-exclude-ai400', ai_groups)
    transfer_ai = sample_groups([row for row in roles['fit5946'] if row['label'] == '1'], 400, 'V14-transfer-exclude-ai400', ai_groups)
    roles.update(reference400=reference, excluded_main_AI400=main_ai, excluded_transfer_AI400=transfer_ai)
    for source_name, output, excluded in [('fit6800', 'fit6000', reference + main_ai), ('fit5946', 'fit5146', reference + transfer_ai)]:
        identities = {row['image_id'] for row in excluded}
        roles[output] = [row for row in roles[source_name] if row['image_id'] not in identities]
    for source_name, output, salt in [('select600', 'select_panel256', 'V14-select-panel'), ('cal600', 'cal_panel256', 'V14-cal-panel')]:
        roles[output] = sum([ordered([row for row in roles[source_name] if row['label'] == label], salt)[:128]
                             for label in ('0', '1')], [])
    for pool, output in [('fit6800', 'fit_panel6800'), ('fit6000', 'fit_panel6000'), ('fit5946', 'fit_panel5946'), ('fit5146', 'fit_panel5146')]:
        groups = sorted({(row['label'], shared.old.historical_group(row)) for row in roles[pool]})
        roles[output] = sum([ordered([row for row in roles[pool] if (row['label'], shared.old.historical_group(row)) == group],
                                    'V14-fit-diagnostic')[:64] for group in groups], [])
    expected = {'fit6800': 6800, 'fit5946': 5946, 'fit6000': 6000, 'fit5146': 5146,
                'reference400': 400, 'select600': 600, 'cal600': 600, 'target627': 627}
    for name, count in expected.items():
        shared.require(len(roles[name]) == count, 'Wrong role count: ' + name)
        if name not in ('reference400', 'target627'):
            shared.require(Counter(row['label'] for row in roles[name]) == {'0': count // 2, '1': count // 2}, 'Unbalanced role')
    disjoint = [('fit6800', 'dev1200'), ('reference400', 'fit6000'), ('reference400', 'fit5146'),
                ('reference400', 'target627'), ('fit5146', 'target627'), ('fit5946', 'target627'),
                ('fit6000', 'dev1200'), ('fit5146', 'dev1200'), ('select600', 'cal600')]
    for first, second in disjoint:
        for key in ('image_id', 'pixel_sha256', 'group_id'):
            shared.require(not ({row[key] for row in roles[first]} & {row[key] for row in roles[second]}),
                           f'Role overlap: {first}/{second}/{key}')
    for name, rows in roles.items():
        path = shared.STATE / 'roles' / (name + '.csv')
        if path.exists():
            shared.require(shared.read_rows(path) == rows, 'Prepared role changed: ' + name)
        else:
            shared.table(path, rows)
    audit = shared.load(shared.bridge.current.STATE / 'dataset_audit.json')
    shared.require(not audit['near_duplicate_pairs'] and audit['training_duplicate_groups'] == 0, 'Unresolved duplicates')
    shared.save(shared.STATE / 'checks/roles.json', {'passed': True, 'counts': {name: len(rows) for name, rows in roles.items()},
                'disjoint_pairs_by_ID_pixels_groups': disjoint,
                'main_fit_target_overlap': len({row['image_id'] for row in roles['fit6000']} & {row['image_id'] for row in roles['target627']}),
                'test_in_training': False, 'existing_duplicate_audit_sha256': shared.digest(shared.bridge.current.STATE / 'dataset_audit.json')})


def fixed_scales():
    path = shared.STATE / 'scales.json'
    if path.exists():
        return
    rows = shared.role('reference400')
    images = shared.TrainingImages(rows, 'P1')
    totals = np.zeros(4, dtype=np.float64)
    weights = [('raw', 6 / 16), ('JPEG95', 2 / 16), ('JPEG75', 8 / 16)]
    started = time.monotonic()
    with torch.inference_mode():
        for index in range(len(rows)):
            image = images._image(index)
            for condition, weight in weights:
                for flipped in (False, True):
                    transformed = shared.transform(image, 512, condition, flipped)
                    values, unused = pyramid(to_tensor(transformed)[None].cuda())
                    totals += np.array([float(value.square().double().mean()) for value in values]) * weight / 2
            if index % 25 == 0:
                shared.status('fixed_scale_statistics', reference_images=index + 1, total=400)
    shared.save(path, {'scales': np.maximum(np.sqrt(totals / len(rows)), 1e-6).tolist(),
                'weighted_mean_square_sum': totals.tolist(), 'reference_images': 400,
                'reference_sha256': shared.digest(shared.STATE / 'roles/reference400.csv'),
                'JPEG_weights': dict(weights), 'flip_probability': .5, 'precision': 'FP32_front_FP64_accumulation',
                'seconds': time.monotonic() - started})


def exposure_preflight():
    rows = shared.role('fit6800')
    sampling = shared.sampler(rows, 'H1')
    all_counts, fingerprints = Counter(), []
    for block in range(40):
        sampling.epoch = block
        planned = []
        for step, batch in enumerate(sampling, block * 175 + 1):
            for label in (0, 1):
                selected = [key for key in batch if rows[key[0]]['label'] == str(label)]
                shared.require(Counter(key[4] for key in selected) == {512: 8, 448: 4, 384: 4}, 'Scale quota changed')
                shared.require(Counter(shared.bridge.effective_condition('J0', key[3]) for key in selected) == {'raw': 6, 'JPEG95': 2, 'JPEG75': 8}, 'JPEG quota changed')
            for index, cycle, position, original, size, reference in batch:
                row = rows[index]
                planned.append((row['image_id'], row['label'], step, shared.bridge.effective_condition('J0', original), original,
                                size, bool(sample_rng(17, cycle, index, 11).random() < .5), cycle + 1, position + 1))
                all_counts[row['image_id']] += 1
        saved = shared.read_rows(shared.ROOT / f'runs/V13_R1_s17/exposure/epoch{block + 1:03d}.csv')
        actual = [(row['image_id'], row['label'], int(row['global_step']), row['condition'], row['original'], int(row['scale']),
                   row['flipped'] == 'True', int(row['data_cycle']), int(row['data_position'])) for row in saved]
        shared.require(planned == actual, 'H1 planned exposure differs from existing R1')
        fingerprints.append({'block': block + 1, 'slot_sha256': sampling.fingerprint(), 'compared_exposures': len(planned)})
    shared.require(len(all_counts) == 6800 and sum(all_counts.values()) == 224000, 'Planned coverage mismatch')
    shared.table(shared.STATE / 'checks/H1_R1_stream.csv', fingerprints)
    for role in ('fit6000', 'fit5146'):
        members = shared.role(role)
        sampler = shared.sampler(members, 'P1')
        coverage = Counter()
        for block in range(40):
            sampler.epoch = block
            for batch in sampler:
                coverage.update(members[key[0]]['image_id'] for key in batch)
        shared.require(len(coverage) == len(members) and sum(coverage.values()) == 224000, 'Pyramid sampler omits members')
        shared.table(shared.STATE / f'checks/{role}_planned_coverage.csv', [{'image_id': identity, 'exposures': count} for identity, count in coverage.items()])


def preflight():
    from pyramid_v14.runner import train_step
    shared.setup()
    fit = shared.role('fit6800')
    dataset = shared.TrainingImages(fit, 'H1')
    selected = next(iter(shared.sampler(fit, 'H1')))
    first = shared.collate([dataset[key] for key in selected])
    second = {**first, 'images': [torch.flip(image, [-1]) for image in first['images']]}
    prior = shared.old.TrainingImages(fit, 'R1')
    chain_checks = []
    for key in selected:
        index, cycle, position, original, size, reference = key
        source = dataset._image(index)
        condition = shared.bridge.effective_condition('J0', original)
        flipped = bool(sample_rng(17, cycle, index, 11).random() < .5)
        old_pixels = to_tensor(shared.transform(source, size, condition, flipped, intermediate=False))
        shared.require(torch.equal(old_pixels, prior[key]['images']), 'Reference transform differs from frozen R1')
        new_pixels = dataset[key]['images']
        if size == 512 or condition == 'raw':
            shared.require(torch.equal(new_pixels, old_pixels), 'Unchanged transform should be identical')
        chain_checks.append({'image_id': fit[index]['image_id'], 'size': size, 'condition': condition,
                             'mean_pixel_difference': float((old_pixels - new_pixels).abs().mean())})
    shared.table(shared.STATE / 'checks/processing_chain_pixels.csv', chain_checks)
    reference = first['images'][0][None].cuda()
    detail, coarse = pyramid(reference)
    shared.require([value.shape[-1] for value in detail] == [512, 256, 128, 64], 'Wrong pyramid shapes')
    constant_detail, unused = pyramid(torch.ones_like(reference))
    shared.require(max(float(value.abs().max()) for value in constant_detail) < 1e-6, 'Constant residual is nonzero')
    chroma_detail, unused = pyramid(chroma(reference))
    chroma_error = max(float((left - chroma(right)).abs().max()) for left, right in zip(chroma_detail, detail))
    shared.require(chroma_error < 2e-6, 'Chroma/pyramid linearity failed')
    checks, initial_hashes, public_states = [], {}, {}
    for variant in shared.CORE:
        shared.status('preflight', variant=variant)
        shared.setup()
        model = model_for(variant).cuda()
        initial_hashes[variant] = shared.bridge.legacy.state_hash(model)
        if variant == 'H1':
            expected = shared.load(shared.ROOT / 'runs/V13_R1_s17/environment.json')['initial_weights_sha256']
            shared.require(initial_hashes[variant] == expected, 'NPR initialization changed')
        else:
            public_states[variant] = shared.bridge.state_cpu(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        torch.cuda.reset_peak_memory_stats()
        first_result = train_step(model, optimizer, first, 0, rate_override=1e-5)
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        snapshot = {'model': shared.bridge.state_cpu(model), 'ema': shared.bridge.state_cpu(ema),
                    'optimizer': copy.deepcopy(optimizer.state_dict()), 'rng': shared.bridge.legacy.rng_state()}
        path = shared.STATE / f'checks/{variant}_recovery.pt'
        shared.save_checkpoint(path, snapshot)
        expected_result = train_step(model, optimizer, second, 1, rate_override=1e-5)
        shared.old.shared.update_ema(ema, model, 2000)
        hashes = shared.bridge.legacy.state_hash(model), shared.bridge.legacy.state_hash(ema)
        saved = torch.load(path, map_location='cpu', weights_only=False)
        model.load_state_dict(saved['model']); ema.load_state_dict(saved['ema'])
        optimizer.load_state_dict(copy.deepcopy(saved['optimizer']))
        shared.bridge.legacy.restore_rng(saved['rng'])
        repeated = train_step(model, optimizer, second, 1, rate_override=1e-5)
        shared.old.shared.update_ema(ema, model, 2000)
        shared.require(hashes == (shared.bridge.legacy.state_hash(model), shared.bridge.legacy.state_hash(ema))
                       and torch.equal(expected_result['logits'], repeated['logits']), 'Exact recovery failed')
        shared.require(all(left.data_ptr() != right.data_ptr() for left, right in zip(model.parameters(), ema.parameters())), 'EMA aliases model')
        model.eval()
        with torch.inference_mode():
            one = shared.forward(model, reference)
            shared.require(torch.isfinite(one).all() and torch.equal(one, shared.forward(model, reference)), 'Fixed inference is unstable')
        checks.append({'variant': variant, 'passed': True, 'parameters': sum(parameter.numel() for parameter in model.parameters()),
                       'peak_cuda_bytes': torch.cuda.max_memory_allocated(), 'discarded_AdamW_updates': 3,
                       'first_loss': first_result['objective'], 'exact_recovery': True})
        shared.save(shared.STATE / 'checks/preflight_progress.json', checks)
        shared.event('preflight_variant_passed', **checks[-1])
        del model, optimizer, ema, snapshot, saved
        gc.collect(); torch.cuda.empty_cache()
    shared.require(all(torch.equal(public_states['P0'][name], public_states[variant][name])
                       for variant in ('P1', 'C1') for name in public_states['P0']), 'Shared pyramid initialization differs')
    accumulation = []
    for variant in ('H1', 'P1'):
        shared.setup()
        model = model_for(variant).cuda()
        initial = shared.bridge.state_cpu(model)
        images = torch.stack(first['images'][:4]).cuda()
        labels = first['labels'][:4].cuda()
        gradients = []
        for width in (1, 4):
            model.load_state_dict(initial); model.zero_grad(set_to_none=True)
            for offset in range(0, 4, width):
                logits = shared.forward(model, images[offset:offset + width])
                torch.nn.functional.binary_cross_entropy_with_logits(logits, labels[offset:offset + width], reduction='sum').div(4).backward()
            gradients.append(torch.cat([parameter.grad.flatten() for parameter in model.parameters() if parameter.grad is not None]))
        error = float((gradients[0] - gradients[1]).abs().max())
        shared.require(torch.allclose(gradients[0], gradients[1], atol=3e-5, rtol=3e-4), 'Microbatch gradients differ')
        accumulation.append({'variant': variant, 'maximum_gradient_error': error, 'reference_images': 4})
        del model, gradients
        gc.collect(); torch.cuda.empty_cache()
    receipt = {'passed': True, 'initial_hashes': initial_hashes, 'variants': checks, 'accumulation': accumulation,
               'discarded_preflight_AdamW_updates': 12, 'zero_optimizer_gradient_checks': 4,
               'chroma_max_error': chroma_error, 'test_used': False}
    shared.save(shared.STATE / 'checks/preflight.json', receipt)


def prepare():
    shared.STATE.mkdir(parents=True, exist_ok=True)
    if (shared.STATE / 'contract.json').exists():
        shared.verify_contract()
        shared.require(shared.load(shared.STATE / 'checks/preflight.json')['passed'], 'Incomplete preflight')
        return
    shared.status('preparing_roles')
    prepare_roles()
    shared.setup()
    fixed_scales()
    shared.status('preparing_exposure_audit')
    exposure_preflight()
    preflight()
    hashes = shared.source_hashes()
    shared.freeze(shared.STATE / 'contract.json', {'version': 'v14_execution_v1', 'authorized': True,
                  'authorization': 'User实施afterV14specificplan', 'prepared_at': shared.timestamp(),
                  'source_hashes': hashes, 'core_variants': list(shared.CORE), 'maximum_classifier_trajectories': 8,
                  'seed': 17, 'test_used_for_training_or_selection': False, 'automatic_upload': False,
                  'condition_rule': '35/40rawEMA_processing_meanAUC_3of4_positive_with_one_imageCI_nativeBA_nonregression_or_fixed_system_path',
                  'deployment_requires_frozen_recipe_and_support': True})
    for name in hashes:
        path = shared.ROOT / name
        if path.suffix == '.py' or path == shared.PLAN:
            target = shared.STATE / 'sources' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    shared.status('prepared', variants=list(shared.CORE))
    shared.event('preflight_completed', variants=list(shared.CORE))

from collections import Counter
import copy
import gc
import hashlib

import numpy as np
from PIL import Image
import torch

from history_v17 import common as shared
from history_v17.runner import train_step


def prepare():
    proof = shared.STATE / 'checks/preflight.json'
    if proof.exists():
        shared.verify()
        shared.require(shared.load(proof)['passed'], 'Invalid preflight')
        return
    for name in ('fit6800', 'fit5946', 'select600', 'select_panel256', 'cal600', 'dev1200', 'target627',
                 'target_panel256', 'cal_fit300', 'cal_check300'):
        shared.table(shared.STATE / 'roles' / (name + '.csv'), shared.old.role(name))
    fit = shared.role('fit6800')
    dev = shared.role('dev1200')
    tests = shared.read_rows(shared.old.base.bridge.current.STATE / 'test_manifest.csv')
    shared.require(not {row['image_id'] for row in fit} & {row['image_id'] for row in dev + tests}, 'Train ownership failure')
    shared.require(not {row['image_id'] for row in shared.role('fit5946')} & {row['image_id'] for row in shared.role('target627')}, 'Target leakage')
    exposure_checks = []
    for role in ('fit6800', 'fit5946'):
        members = shared.role(role)
        first = shared.Sampler(members, 'M', 17)
        reference = shared.old.Sampler(members, 'B1')
        coverage = Counter()
        for block_index in range(40):
            first.epoch = reference.epoch = block_index
            for keys, old_keys in zip(first, reference):
                shared.require([key[:8] for key in keys] == old_keys, 'M sampler does not exactly match B1')
                coverage.update(members[key[0]]['image_id'] for key in keys)
        shared.require(len(coverage) == len(members) and sum(coverage.values()) == 224000, 'Full original coverage failed')
        exposure_checks.append({'role': role, 'unique_images': len(coverage), 'exposures': sum(coverage.values()), 'all40_blocks_match_B1': True})
    pixel_checks = []
    reference_keys = next(iter(shared.old.Sampler(fit, 'B1')))
    reference_images = shared.old.TrainingImages(fit, 'B1')
    new_images = shared.TrainingImages(fit, 'M')
    new_keys = next(iter(shared.Sampler(fit, 'M')))
    for key, old_key in zip(new_keys, reference_keys):
        shared.require(torch.equal(new_images[key]['images'], reference_images[old_key]['images']), 'B1 compatibility pixels differ')
    for recipe in ('L0', 'S0', 'R0', 'C0', 'RS0'):
        keys = next(iter(shared.Sampler(fit, recipe)))
        dataset = shared.TrainingImages(fit, recipe)
        for label in ('0', '1'):
            chosen = [key for key in keys if fit[key[0]]['label'] == label]
            shared.require(Counter(key[4] for key in chosen) == {'raw': 6, 'JPEG95': 2, 'JPEG75': 8}, 'Quality class quota')
            expected = {'raw': 6, 'direct': 10} if recipe == 'L0' else {'raw': 6, 'direct': 4, 'pre': 3, 'mid': 3}
            shared.require(Counter(key[5] for key in chosen) == expected, 'Chain quota')
        for index, key in enumerate(keys):
            item = dataset[key]
            shared.require(tuple(item['images'].shape) == (3, 512, 512), 'Invalid geometry output')
            if recipe in ('S0', 'RS0'):
                shared.require(key[6] >= 240, 'Final short edge under lower protection')
            if index in (0, 8, 16, 24):
                pixels = np.rint(item['images'].permute(1, 2, 0).numpy() * 255).clip(0, 255).astype('uint8')
                destination = shared.STATE / 'processing_previews' / f'{recipe}_{index:02d}.png'
                destination.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(pixels).save(destination)
        pixel_checks.append({'recipe': recipe, 'images_checked': 32, 'passed': True})
    probe = np.arange(512 * 512 * 3, dtype=np.uint32).reshape(512, 512, 3) % 251
    image = Image.fromarray(probe.astype('uint8'))
    meta = {'m': 400, 'orientation': 'horizontal', 'rectangle': [0, 56, 512, 456], 'effective_box': [56, 56, 456, 456]}
    first = np.asarray(shared.transform(image, 'C0', 'mid', None, 300, 'bilinear', meta, encoded=False)[0]).astype(float)
    second = np.asarray(shared.transform(image, 'R0', 'mid', None, 300, 'bilinear', meta, encoded=False)[0]).astype(float)
    coordinate_error = float(np.abs(first[8:-8, 8:-8] - second[8:-8, 8:-8]).max())
    shared.require(coordinate_error <= 1, 'No-JPEG C/R common interior mismatch')
    findings = []
    keys = next(iter(shared.Sampler(fit, 'M')))
    batch = shared.collate([shared.TrainingImages(fit, 'M')[key] for key in keys])
    for recipe in ('M', 'N1'):
        shared.setup()
        model = shared.model_for(recipe).cuda()
        initial = shared.old.base.bridge.legacy.state_hash(model)
        expected = shared.load(shared.v16.STATE / 'checks/training_preflight.json')['initial_hashes']['F_S']
        shared.require(initial == expected, 'Shared initialization changed')
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        first = train_step(model, optimizer, batch, 0, microbatch=8, rate_override=1e-5)
        saved = {'model': shared.old.base.bridge.state_cpu(model), 'optimizer': copy.deepcopy(optimizer.state_dict()),
                 'rng': shared.old.base.bridge.legacy.rng_state()}
        expected_result = train_step(model, optimizer, batch, 1, microbatch=8, rate_override=1e-5)
        expected_hash = shared.old.base.bridge.legacy.state_hash(model)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        shared.old.base.bridge.legacy.restore_rng(saved['rng'])
        repeated = train_step(model, optimizer, batch, 1, microbatch=8, rate_override=1e-5)
        shared.require(expected_hash == shared.old.base.bridge.legacy.state_hash(model) and torch.equal(expected_result['logits'], repeated['logits']), 'Exact restoration differs')
        findings.append({'recipe': recipe, 'exact_restore': True, 'first_loss': first['hard_BCE'], 'initial_sha256': initial,
                         'discarded_optimizer_updates': 3, 'BN_microbatch_real_AI': [4, 4]})
        del model, optimizer, saved
        gc.collect()
        torch.cuda.empty_cache()
    source = shared.ROOT / 'runs/V16_F_S_s17/last.pt'
    shared.require(shared.digest(source) == 'cfbba29efd40c59a6b2e11bde4178860ae636675ce63a35f506d864ea3ff054e', 'Tail source hash differs')
    tails = {name: {'recipe': 'M', 'fit_role': 'fit6800', 'source_checkpoint': str(source.relative_to(shared.ROOT)),
                   'source_sha256': shared.digest(source), 'schedule': schedule}
             for name, schedule in [('END_OLD_s17', 'old'), ('END_LOW_s17', 'low')]}
    shared.save(shared.STATE / 'tail_sources.json', tails)
    paths = [shared.ROOT / 'scripts/history_v17' / name for name in
             ('__init__.py', 'common.py', 'runner.py', 'prepare.py', 'entry.py')] + [shared.PLAN]
    hashes = dict(shared.load(shared.v16.STATE / 'contract.json')['source_hashes'])
    hashes.update({str(path.relative_to(shared.ROOT)): shared.digest(path) for path in paths})
    hashes.update({str(path.relative_to(shared.ROOT)): shared.digest(path) for path in (shared.STATE / 'roles').glob('*.csv')})
    shared.freeze(shared.STATE / 'contract.json', {'source_hashes': hashes, 'authorized': True, 'ordinary_only': True,
                  'training_budget_updates': 70000, 'actual_first_stage': 'L0_s17', 'at': shared.timestamp()})
    shared.save(proof, {'passed': True, 'exposure': exposure_checks, 'pixels': pixel_checks, 'restore': findings,
                'C_R_noJPEG_interior_max_8bit_error': coordinate_error, 'discarded_optimizer_updates': 6,
                'test_pixels_used': False, 'EMA_states_created': 0})
    shared.event('preflight_complete', formal_updates=0, discarded_updates=6)

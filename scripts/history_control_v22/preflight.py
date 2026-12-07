import copy
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

from hypotheses_v16 import common as v16
from history_control_v22 import common as shared
from history_control_v22.data import Sampler, TrainingImages, collate
from history_control_v22.models import model_for
from history_control_v22.training import equal_tree, train_step


def run():
    destination = shared.STATE / 'checks/engineering_preflight.json'
    if destination.exists():
        shared.require(shared.load(destination)['passed'], 'Prior preflight failure')
        return
    shared.mark_task('A2', 'running')
    ledger_path = shared.STATE / 'budget.json'
    ledger = shared.load(ledger_path) if ledger_path.exists() else {'maximum_updates': 43750, 'engineering_updates': 0, 'attempts': []}
    shared.require(not ledger['attempts'], 'Cannot start new preflight after formal training')
    ledger.setdefault('preflight_attempts', [])
    shared.require(len(ledger['preflight_attempts']) < 2, 'Automatic preflight repair allowance exhausted')
    ledger['preflight_attempts'].append({'at': shared.timestamp(), 'status': 'started'})
    shared.save(ledger_path, ledger)
    members = shared.role('fit6800')
    legacy_sampler = v16.Sampler(members, 'F_S')
    legacy_dataset = v16.TrainingImages(members, 'F_S')
    sampler = Sampler(members, 'M', 17)
    dataset = TrainingImages(members, 'M', 17)
    original_batches = iter(legacy_sampler)
    new_batches = iter(sampler)
    pixel_comparisons = 0
    for offset in range(5):
        original_keys, new_keys = next(original_batches), next(new_batches)
        for original_key, new_key in zip(original_keys, new_keys):
            old, new = legacy_dataset[original_key], dataset[new_key]
            shared.require(old['image_id'] == new['image_id'] and torch.equal(old['images'], new['images']),
                           'Seed17 legacy input/pixel mismatch')
            for field in ('condition', 'original', 'chain', 'scale', 'kernel', 'flipped', 'data_cycle', 'data_position'):
                shared.require(old[field] == new[field], 'Legacy sample metadata differs: ' + field)
            pixel_comparisons += 1
    untouched = []
    first_keys = next(iter(sampler))
    for recipe in ('NR', 'GE', 'NR_GE'):
        candidate_sampler = Sampler(members, recipe, 17)
        candidate_dataset = TrainingImages(members, recipe, 17)
        candidate_keys = next(iter(candidate_sampler))
        count = 0
        for original, changed in zip(first_keys, candidate_keys):
            shared.require(original[0] == changed[0], 'Factor changed image order')
            unchanged = ((recipe == 'NR' and original[4] != 'raw')
                         or (recipe == 'GE' and original[5] not in ('pre', 'mid'))
                         or (recipe == 'NR_GE' and original[5] == 'direct'))
            if unchanged:
                shared.require(torch.equal(dataset[original]['images'], candidate_dataset[changed]['images']),
                               'Unchanged factor slot pixels differ')
                count += 1
        untouched.append({'recipe': recipe, 'unchanged_slots_pixel_equal': count})
    from history_v17.common import transform
    probe = Image.fromarray(np.arange(512 * 512 * 3, dtype=np.uint8).reshape(512, 512, 3))
    meta = {'m': 512, 'orientation': 'horizontal', 'rectangle': [0, 0, 512, 512], 'effective_box': [0, 0, 512, 512]}
    for chain in ('pre', 'mid'):
        baseline = transform(probe, 'M', chain, 75, 421, 'bilinear', meta)[0]
        geometric = transform(probe, 'R0', chain, 75, 421, 'bilinear', meta)[0]
        shared.require(baseline.tobytes() == geometric.tobytes(), 'GE m512 does not reduce to M')
    shared.setup(17)
    model = model_for().cuda()
    initial_hash = shared.state_hash(model)
    expected_initial = shared.load(shared.ROOT / 'runs/V16_F_S_s17/environment.json')['initial_weights_sha256']
    shared.require(initial_hash == expected_initial, 'Initial weights differ from original F_S')
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    batch = collate([dataset[key] for key in first_keys])
    started = time.perf_counter()
    ledger['engineering_updates'] += 3
    shared.require(ledger['engineering_updates'] <= 32, 'Engineering update budget exceeded')
    shared.save(ledger_path, ledger)
    first = train_step(model, optimizer, batch, 0)
    saved = {'model': shared.state_cpu(model), 'optimizer': copy.deepcopy(optimizer.state_dict()),
             'rng': shared.snapshot_rng()}
    expected = train_step(model, optimizer, batch, 1)
    expected_model, expected_optimizer, expected_rng = shared.state_cpu(model), copy.deepcopy(optimizer.state_dict()), shared.snapshot_rng()
    model.load_state_dict(saved['model'])
    optimizer.load_state_dict(saved['optimizer'])
    shared.restore_rng(saved['rng'])
    repeated = train_step(model, optimizer, batch, 1)
    shared.require(equal_tree(expected_model, shared.state_cpu(model)) and equal_tree(expected_optimizer, optimizer.state_dict())
                   and equal_tree(expected_rng, shared.snapshot_rng()) and torch.equal(expected['logits'], repeated['logits']),
                   'Model/optimizer/RNG recovery failed')
    shared.require(first['gradient'] > 0 and np.isfinite(first['gradient']), 'Invalid gradient')
    ledger['preflight_attempts'][-1]['status'] = 'passed'
    shared.save(ledger_path, ledger)
    receipt = {'passed': True, 'at': shared.timestamp(), 'initial_weights_sha256': initial_hash,
               'legacy_pixels_checked': pixel_comparisons, 'factor_unchanged_slots': untouched,
               'GE_m512_pixel_equal': True, 'complete_state_replay_exact': True,
               'first_objective': first['objective'], 'first_gradient': first['gradient'],
               'discarded_engineering_updates': 3, 'seconds': time.perf_counter() - started,
               'microbatch': 8, 'accumulations': 4, 'BF16_training_FP32_evaluation': True,
               'EMA_created': False, 'test_images_read': 0, 'loader_workers_frozen': 4}
    shared.freeze(destination, receipt)
    del model, optimizer, saved, expected_model, expected_optimizer
    gc.collect()
    torch.cuda.empty_cache()
    shared.mark_task('A2', 'completed', receipt=receipt)


def freeze_training():
    paths = {shared.PLAN, shared.QUEUE}
    paths.update((shared.STATE / 'roles').glob('*.csv'))
    paths.update((shared.ROOT / 'scripts/history_control_v22').glob('*.py'))
    for module in list(sys.modules.values()):
        filename = getattr(module, '__file__', None)
        if filename:
            path = Path(filename).resolve()
            if path.is_relative_to(shared.ROOT) and path.suffix == '.py' and path.is_file():
                paths.add(path)
    value = {'protocol': 'PJ3-V22.2', 'ordinary_only': True, 'maximum_formal_updates': 43750,
             'diagnostic_fallback': 'V22_GE_s17', 'diagnostic_fallback_is_not_promoted': True,
             'source_hashes': {str(path.relative_to(shared.ROOT)): shared.digest(path) for path in sorted(paths)}}
    shared.freeze(shared.STATE / 'contracts/training.json', value)

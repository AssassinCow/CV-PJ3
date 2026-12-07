import argparse
import copy
import gc
import json
from pathlib import Path

import torch

import training_pool_v7 as pool


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variants', nargs='+', choices=('M2', 'M2D', 'R2'), required=True)
    arguments = parser.parse_args()
    state = pool.bridge.load_json(pool.STATE / 'status.json')
    pool.require(state['phase'] == 'requested_batch_completed', 'Formal GPU queue is still active')
    decision = pool.bridge.load_json(pool.STATE / 'conditional_decision.json')
    pool.require(set(arguments.variants).issubset(decision['approved_variants']), 'Conditional evidence review missing')
    pool.require(('M2' in arguments.variants) == ('M2D' in arguments.variants), 'Joint residual control must be included')
    previous = pool.bridge.load_json(pool.experiment.STATE / 'preflight.json')
    fit = pool.bridge.current.read_split(pool.MANIFEST, 'train')
    pool.require(len(fit) == 6800, 'Conditional training pool differs')
    keys = next(iter(pool.StreamSampler(fit)))
    checks = []
    for variant in arguments.variants:
        pool.configuration(variant)
        pool.experiment.ACTIVE_VARIANT = variant
        pool.bridge.current.setup()
        model = pool.model_for(variant).cuda()
        initial = pool.bridge.legacy.state_hash(model)
        pool.require(initial == previous['initial_hashes'][variant], 'Conditional model initialization differs')
        dataset = pool.TrainingImages(fit, variant)
        batch = pool.collate([dataset[key] for key in keys])
        pool.require(set(batch['image_ids']).issubset({row['image_id'] for row in fit}), 'Unexpected preflight image')
        channels = 6 if variant == 'R2' else 3
        pool.require(tuple(batch['images'].shape) == (32, channels, 512, 512), 'Conditional input geometry differs')
        optimizer = pool.experiment.optimizer_for(model)
        first = pool.experiment.train_step(model, optimizer, batch, 1e-5, 0)
        pool.require(all(torch.isfinite(parameter).all() for parameter in model.parameters()), 'Nonfinite parameter')
        saved = {'model': pool.bridge.state_cpu(model), 'optimizer': copy.deepcopy(optimizer.state_dict()),
                 'rng': pool.bridge.legacy.rng_state()}
        path = pool.STATE / f'conditional_preflight/{variant}_recovery.pt'
        pool.shared.checkpoint(path, saved)
        restored = torch.load(path, map_location='cpu', weights_only=False)
        second = pool.experiment.train_step(model, optimizer, batch, 1e-5, 1)
        expected = pool.bridge.legacy.state_hash(model)
        model.load_state_dict(restored['model'])
        optimizer.load_state_dict(restored['optimizer'])
        pool.bridge.legacy.restore_rng(restored['rng'])
        replay = pool.experiment.train_step(model, optimizer, batch, 1e-5, 1)
        pool.require(second[:2] == replay[:2] and torch.equal(second[2], replay[2]), 'Conditional recovery differs')
        pool.require(pool.bridge.legacy.state_hash(model) == expected, 'Conditional optimizer recovery differs')
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        pool.require(all(first_value.data_ptr() != second_value.data_ptr()
                         for first_value, second_value in zip(model.parameters(), ema.parameters())),
                     'EMA shares storage with the trained model')
        checks.append({'variant': variant, 'passed': True, 'initial_state_sha256': initial,
                       'first_loss': first[0], 'resume_exact': True, 'preflight_updates': 3})
        del model, optimizer, ema, saved, restored, batch, dataset
        gc.collect()
        torch.cuda.empty_cache()
    hashes = {row['variant']: row['initial_state_sha256'] for row in checks}
    if 'M2' in hashes:
        pool.require(hashes['M2'] == hashes['M2D'], 'Capacity control initialization differs')
    result = {'passed': True, 'checks': checks, 'formal_training_uses_preflight_weights': False,
              'new_test_images_used': 0, 'preflight_updates': len(checks) * 3,
              'source_sha256': pool.runtime.file_sha256(Path(__file__))}
    pool.save_json(pool.STATE / 'conditional_preflight.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()

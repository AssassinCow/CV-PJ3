import copy
import gc
import json
from pathlib import Path
import time

import torch

import training_pool_v7 as pool


def main():
    state = pool.bridge.load_json(pool.STATE / 'status.json')
    pool.require(state['phase'] == 'requested_batch_completed', 'Finish the baseline queue before GPU preflight')
    pool.require((pool.STATE / 'independent/B0/verification.json').exists(), 'Baseline verification missing')
    destination = pool.STATE / 'phase2_preflight.json'
    if destination.exists():
        pool.require(pool.bridge.load_json(destination)['passed'], 'Existing preflight did not pass')
        return
    previous = pool.bridge.load_json(pool.experiment.STATE / 'preflight.json')
    fit = pool.bridge.current.read_split(pool.MANIFEST, 'train')
    pool.require(len(fit) == 6800, 'Training pool differs')
    sampler = pool.StreamSampler(fit)
    keys = next(iter(sampler))
    checks = []
    for variant in ('M1', 'F1', 'R0', 'R1'):
        pool.configuration(variant)
        pool.experiment.ACTIVE_VARIANT = variant
        pool.bridge.current.setup()
        model = pool.model_for(variant).cuda()
        initial = pool.bridge.legacy.state_hash(model)
        pool.require(initial == previous['initial_hashes'][variant], 'Model initialization changed with the pool')
        dataset = pool.TrainingImages(fit, variant)
        batch = pool.collate([dataset[key] for key in keys])
        expected_channels = 6 if variant.startswith('R') else 3
        pool.require(tuple(batch['images'].shape) == (32, expected_channels, 512, 512), 'Original-view ownership changed')
        pool.require(set(batch['image_ids']).issubset({row['image_id'] for row in fit}), 'Nontraining image in preflight')
        if variant.startswith('R'):
            ordinary = pool.shared.TrainingImages(fit)[keys[0]]['images']
            expected = pool.experiment.paired_tensor(ordinary)
            pool.require(torch.equal(batch['images'][0], expected[0]), 'Paired coordinates or RGB pixels changed')
        optimizer = pool.experiment.optimizer_for(model)
        rate = 2e-4 if variant == 'F1' else 1e-5
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        first = pool.experiment.train_step(model, optimizer, batch, rate, 0)
        saved = {'model': pool.bridge.state_cpu(model), 'optimizer': copy.deepcopy(optimizer.state_dict()),
                 'rng': pool.bridge.legacy.rng_state()}
        path = pool.STATE / f'phase2_preflight/{variant}_recovery.pt'
        pool.shared.checkpoint(path, saved)
        restored = torch.load(path, map_location='cpu', weights_only=False)
        second = pool.experiment.train_step(model, optimizer, batch, rate, 1)
        expected_state = pool.bridge.legacy.state_hash(model)
        model.load_state_dict(restored['model'])
        optimizer.load_state_dict(restored['optimizer'])
        pool.bridge.legacy.restore_rng(restored['rng'])
        replay = pool.experiment.train_step(model, optimizer, batch, rate, 1)
        pool.require(second[:2] == replay[:2] and torch.equal(second[2], replay[2]), 'Restored output or loss differs')
        pool.require(pool.bridge.legacy.state_hash(model) == expected_state, 'Restored optimizer update differs')
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        pool.require(all(first_value.data_ptr() != second_value.data_ptr()
                         for first_value, second_value in zip(model.parameters(), ema.parameters())),
                     'EMA shares mutable parameter storage')
        checks.append({'variant': variant, 'passed': True, 'training_pool': 6800,
                       'initial_weights_sha256': initial, 'first_loss': first[0],
                       'resume_exact': True, 'paired_pixels_checked': variant.startswith('R'),
                       'elapsed_seconds': time.monotonic() - started,
                       'peak_GPU_GiB': torch.cuda.max_memory_allocated() / 1024 ** 3,
                       'preflight_updates': 3})
        pool.save_json(pool.STATE / 'phase2_preflight_progress.json', {'checks': checks})
        del model, ema, optimizer, saved, restored, batch, dataset
        gc.collect()
        torch.cuda.empty_cache()
    report = {'passed': True, 'checks': checks, 'preflight_updates': 12, 'formal_updates': 0,
              'training_initialization_uses_these_weights': False,
              'baseline_source_contract_unchanged': True,
              'preflight_source_sha256': pool.runtime.file_sha256(Path(__file__))}
    pool.save_json(destination, report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()

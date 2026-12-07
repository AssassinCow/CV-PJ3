import gc
from pathlib import Path

import torch

import exploration_v6 as experiment


def main():
    torch.set_num_threads(2)
    fit = experiment.bridge.current.read_split(experiment.bridge.current.MANIFEST, 'train')
    development, panel = experiment.bridge.panels()
    tests = experiment.read_csv(experiment.bridge.current.STATE / 'test_manifest.csv')
    checks = []
    for variant in ('M1', 'F1', 'R0', 'R1'):
        experiment.ACTIVE_VARIANT = variant
        sampler = experiment.shared.PlannedSampler(fit, 'E0')
        sampler.epoch = 0
        keys = next(iter(sampler))
        dataset = experiment.TrainingImages(fit, variant)
        reference = experiment.collate([dataset[key] for key in keys])
        loader = experiment.shared.loader(dataset, sampler=sampler)
        loader.collate_fn = experiment.collate
        batch = next(iter(loader))
        if not torch.equal(batch['images'], reference['images']) or not torch.equal(batch['labels'], reference['labels']):
            raise AssertionError('Spawned training worker changes pixels or labels')
        if batch['image_ids'] != reference['image_ids']:
            raise AssertionError('Spawned worker changes original order')
        eval_dataset = experiment.EvaluationImages([(row, 'raw') for row in development[:16]])
        eval_loader = experiment.shared.loader(eval_dataset)
        eval_batch = next(iter(eval_loader))
        test_dataset = experiment.TestImages(tests[:16])
        test_loader = experiment.shared.loader(test_dataset)
        test_batch = next(iter(test_loader))
        expected_channels = 6 if variant.startswith('R') else 3
        if eval_batch['images'].shape != (16, expected_channels, 512, 512) or test_batch['images'].shape != (16, expected_channels, 512, 512):
            raise AssertionError('Spawned evaluation view ownership mismatch')
        if test_batch['image_ids'] != [row['image_id'] for row in tests[:16]]:
            raise AssertionError('Spawned test order mismatch')
        checks.append({'variant': variant, 'passed': True, 'spawned_workers': True,
                       'training_originals': 32, 'development_originals': 16, 'test_inference_originals': 16,
                       'channels_per_owned_tensor': expected_channels, 'new_GPU_inference': 0})
        del loader, eval_loader, test_loader, dataset, reference, batch, eval_batch, test_batch
        gc.collect()
    destination = experiment.STATE / 'spawned_loader_checks.json'
    experiment.save_json(destination, {'passed': True, 'checks': checks, 'new_training_updates': 0,
                                     'check_source_sha256': experiment.runtime.file_sha256(Path(__file__))})
    print('Spawned training/development/test loader checks passed for four core models', flush=True)


if __name__ == '__main__':
    main()

import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import torch
from torch.utils.data import DataLoader

from history_v17 import common as shared


def measure(workers, recipe):
    members = shared.role('fit6800')
    sampling = shared.Sampler(members, recipe)
    sampling.epoch = 8
    options = {'num_workers': workers, 'pin_memory': True, 'collate_fn': shared.collate,
               'generator': torch.Generator().manual_seed(10017)}
    if workers:
        options.update(persistent_workers=True, prefetch_factor=2)
    batches = DataLoader(shared.TrainingImages(members, recipe), batch_sampler=sampling, **options)
    started = time.perf_counter()
    hashes, waits, previous = [], [], started
    for index, batch in enumerate(batches):
        current = time.perf_counter()
        waits.append(current - previous)
        if index < 3:
            digest = hashlib.sha256('|'.join(batch['image_ids']).encode())
            for image in batch['images']:
                digest.update(image.numpy().tobytes())
            hashes.append(digest.hexdigest())
        if index == 35:
            break
        previous = time.perf_counter()
    result = {'workers': workers, 'recipe': recipe, 'startup_seconds': waits[0],
              'steady_batch_seconds': sum(waits[4:]) / len(waits[4:]), 'first3_pixel_hashes': hashes,
              'total_seconds': time.perf_counter() - started, 'concurrent_training': True}
    del batches
    return result


def main():
    shared.setup()
    results = []
    for recipe in ('L0', 'RS0'):
        expected = None
        for workers in (1, 2, 4):
            result = measure(workers, recipe)
            if expected is None:
                expected = result['first3_pixel_hashes']
            shared.require(result['first3_pixel_hashes'] == expected, 'Parallel loader changed IDs or pixels')
            results.append(result)
            print(json.dumps(result), flush=True)
            shared.save(shared.STATE / 'throughput/probe_progress.json', results)
    shared.save(shared.STATE / 'throughput/loader_probe.json', {'passed': True, 'results': results, 'training_math_changed': False})


if __name__ == '__main__':
    main()

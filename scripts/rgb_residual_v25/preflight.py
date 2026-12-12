import gc
import hashlib
import json
import platform
import time

import cv2
import numpy as np
import PIL
import psutil
import torch
from torch import nn

from rgb_residual_v25 import common as c
from rgb_residual_v25.data import TrainingImages, Sampler, loader, collate, native_indices, panel_path
from rgb_residual_v25.evaluation import predict_batch
from rgb_residual_v25.models import make, optimizer_for, d4
from rgb_residual_v25.training import train_step


def identity():
    roles = {name: c.role(name) for name in ('fit6800', 'select600', 'cal600')}
    for name, count in (('fit6800', 6800), ('select600', 600), ('cal600', 600)):
        rows = roles[name]
        c.require(len(rows) == count and len({r['image_id'] for r in rows}) == count, 'role count ' + name)
        c.require(sum(int(r['label']) for r in rows) == count // 2, 'role balance ' + name)
    for a, b in (('fit6800', 'select600'), ('fit6800', 'cal600'), ('select600', 'cal600')):
        c.require({r['image_id'] for r in roles[a]}.isdisjoint(r['image_id'] for r in roles[b]), 'ID overlap')
        c.require({r['group_id'] for r in roles[a]}.isdisjoint(r['group_id'] for r in roles[b]), 'group overlap')
    array = np.load(c.NATIVE, mmap_mode='r')
    mapping = native_indices()
    c.require(array.shape == (8000, 512, 512, 3) and array.dtype == np.uint8, 'native shape')
    checked = []
    for row in roles['fit6800'][:8] + roles['fit6800'][-8:]:
        c.require(hashlib.sha256(b'RGB:512x512:' + array[mapping[row['image_id']]].tobytes()).hexdigest() == row['pixel_sha256'], 'native mapping mismatch')
        checked.append(row['image_id'])
    cache_checks = []
    for condition in c.CONDITIONS:
        path = panel_path('select600', condition)
        receipt = c.load(path.with_suffix('.json'))
        pixels = np.load(path, mmap_mode='r')
        h = hashlib.sha256()
        for start in range(0, 600, 32):
            h.update(np.ascontiguousarray(pixels[start:start + 32]).tobytes())
        c.require(h.hexdigest() == receipt['pixel_sha256'], 'panel digest mismatch')
        cache_checks.append({'condition': condition, 'pixel_sha256': h.hexdigest(), 'path': str(path)})
        del pixels
    dataset = TrainingImages(roles['fit6800'])
    keys = next(iter(Sampler(roles['fit6800'])))
    items = [dataset[key] for key in keys]
    batch = collate(items)
    for pair in range(16):
        a, b = batch['metadata'][pair * 2:pair * 2 + 2]
        c.require(a['label'] == 0 and b['label'] == 1 and a['ticket'] == b['ticket'], 'ticket pairing')
        c.require(torch.equal(items[pair * 2]['images'], dataset[keys[pair * 2]]['images']), 'augmentation not deterministic')
    sample = torch.arange(3 * 8 * 8).reshape(1, 3, 8, 8)
    pixels = sample[0].permute(1, 2, 0).numpy()
    for view in range(8):
        expected = np.rot90(pixels, view % 4)
        if view >= 4:
            expected = np.flip(expected, 1)
        actual = d4(sample, view)[0].permute(1, 2, 0).numpy()
        c.require(np.array_equal(expected, actual), 'train/eval D4 mismatch')
    c.save(c.STATE / 'checks/identity.json', {'passed': True, 'role_counts': {k: len(v) for k, v in roles.items()},
             'role_hashes': {k: c.sha(c.ROLE_SOURCE / (k + '.csv')) for k in roles},
             'native_spotchecks': checked, 'cache_checks': cache_checks,
             'deterministic_augmentation': True, 'D4_pixel_equivalence': True,
             'original_metadata_sha256': c.sha(c.METADATA), 'no_test_pixels_read': True})
    return batch


def gpu_trial(batch, micro, fallback):
    model = optimizer = None
    try:
        c.setup(17)
        model = make(fallback).cuda()
        optimizer = optimizer_for(model)
        shapes = {}
        hooks = [model.layer1.register_forward_pre_hook(lambda m, args: shapes.update(layer1=list(args[0].shape))),
                 model.layer4.register_forward_hook(lambda m, args, output: shapes.update(layer4=list(output.shape)))]
        torch.cuda.reset_peak_memory_stats()
        model.capture_stats = True
        started = time.perf_counter()
        first = train_step(model, optimizer, batch, 0, micro)
        second = train_step(model, optimizer, batch, 1, micro)
        torch.cuda.synchronize()
        seconds = (time.perf_counter() - started) / 2
        free, total = torch.cuda.mem_get_info()
        c.require(shapes['layer1'][1:] == [64, 256, 256] and shapes['layer4'][1:] == [512, 32, 32], 'architecture shape')
        c.require(first['rgb_gradient'] > 0 and first['median_gradient'] > 0, 'dead input branch')
        for hook in hooks:
            hook.remove()
        peak = torch.cuda.max_memory_allocated()
        reserved = torch.cuda.max_memory_reserved()
        model.eval()
        model.capture_stats = False
        images = batch['images'][:8].cuda().float().div_(255)
        with torch.inference_mode():
            before = c.rng_state()
            a = model(images).float()
            b = model(images).float()
            c.require(torch.equal(a, b), 'fixed-model evaluation not deterministic')
            c.restore_rng(before)
        record = {'microbatch': micro, 'fallback': fallback, 'passed': True,
                  'two_update_mean_seconds': seconds, 'peak_allocated_bytes': peak,
                  'peak_reserved_bytes': reserved, 'device_free_after_trial_bytes': free,
                  'parameters': sum(p.numel() for p in model.parameters()), 'shapes': shapes,
                  'first_objective': first['objective'], 'gradient': first['gradient'],
                  'RGB_gradient': first['rgb_gradient'], 'median_gradient': first['median_gradient'],
                  'branch_activations': model.last_stats, 'FP32_batch8_repeat_exact': True,
                  'engineering_updates': 2}
        if free < 512 * 1024 ** 2:
            record['passed'] = False
            record['reason'] = 'less than512MiB driver memory headroom'
        return record
    except torch.cuda.OutOfMemoryError as exc:
        return {'microbatch': micro, 'fallback': fallback, 'passed': False, 'reason': 'CUDA_OOM',
                'error': str(exc)[:700], 'engineering_updates_at_most': 2}
    finally:
        del model, optimizer
        gc.collect()
        torch.cuda.empty_cache()


def throughput(workers):
    dataset = TrainingImages(c.role('fit6800'))
    batches = loader(dataset, sampler=Sampler(dataset.rows, steps=20), workers=workers)
    started = time.perf_counter()
    warm = None
    count = 0
    for i, batch in enumerate(batches):
        if i == 3:
            warm = time.perf_counter()
        if i >= 4:
            count += len(batch['labels'])
    elapsed = time.perf_counter() - warm
    result = {'workers': workers, 'steady_batches': 16, 'steady_images_per_second': count / elapsed,
              'steady_seconds_per_batch': elapsed / 16, 'total_seconds_with_startup': time.perf_counter() - started,
              'available_RAM_bytes': psutil.virtual_memory().available}
    del batches, dataset
    gc.collect()
    return result


def run():
    if (c.STATE / 'checks/preflight.json').exists():
        c.require(c.load(c.STATE / 'checks/preflight.json')['passed'], 'cached preflight failed')
        return
    c.setup(17)
    c.status('preflight_identity')
    batch = identity()
    trials = []
    chosen = None
    for fallback in (False, True):
        for micro in (32, 16, 8):
            c.status('preflight_GPU_trial', microbatch=micro, fallback=fallback)
            trial = gpu_trial(batch, micro, fallback)
            trials.append(trial)
            c.save(c.STATE / 'checks/GPU_trials.json', trials)
            c.status('preflight_GPU_result', **trial)
            if trial['passed']:
                chosen = trial
                break
        if chosen is not None:
            break
    c.require(chosen is not None, 'no viable GPU configuration at micro8')
    timings = []
    for workers in (2, 4, 8):
        c.status('preflight_loader', workers=workers)
        measured = throughput(workers)
        timings.append(measured)
        c.save(c.STATE / 'checks/loader_trials.json', timings)
        c.status('preflight_loader_result', **measured)
    # Prefer the smallest worker count that can keep up with measured GPU update time.
    adequate = [t for t in timings if t['steady_seconds_per_batch'] <= chosen['two_update_mean_seconds'] * .8]
    selected = min(adequate, key=lambda t: t['workers']) if adequate else max(timings, key=lambda t: t['steady_images_per_second'])
    result = {'passed': True, 'microbatch': chosen['microbatch'], 'fallback': chosen['fallback'],
              'workers': selected['workers'], 'GPU_trial': chosen, 'loader_trial': selected,
              'estimated_training_seconds': chosen['two_update_mean_seconds'] * 7000,
              'ordinary_only': True, 'new_formal_updates': 0, 'time': c.now(),
              'environment': {'python': __import__('sys').executable, 'torch': torch.__version__,
                 'numpy': np.__version__, 'Pillow': PIL.__version__, 'OpenCV': cv2.__version__,
                 'GPU': torch.cuda.get_device_name(0), 'RAM_total': psutil.virtual_memory().total,
                 'platform': platform.platform()}}
    c.save(c.STATE / 'checks/preflight.json', result)
    c.status('preflight_complete', microbatch=result['microbatch'], workers=result['workers'],
             fallback=result['fallback'], estimated_training_seconds=result['estimated_training_seconds'])

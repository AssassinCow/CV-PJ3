from collections import Counter
import copy
import gc
import hashlib
import math
import time

import numpy as np
from PIL import Image, __version__ as pillow_version
import torch

from architecture_methods_models_v1 import MaskMedianValues
from history_v17.common import transform
from normalization_v20 import common as shared
from normalization_v20.data import normalized, TrainingImages
from src.data import to_tensor

GROUPS = (
    ('cbr1.1',), ('cbr2.1',),
    ('feature.0.0.layers.1', 'feature.0.0.shortcut.1'),
    ('feature.0.0.layers.4',), ('feature.0.1.layers.1',), ('feature.0.1.layers.4',),
    ('feature.1.0.layers.1', 'feature.1.0.shortcut.1'),
    ('feature.1.0.layers.4',), ('feature.1.1.layers.1',), ('feature.1.1.layers.4',),
)
CACHE = shared.STATE / 'cache'
RESIDUALS = CACHE / 'median_residual_fp32.npy'

def hash_key(identity, suffix=''):
    return hashlib.sha256(('V20-BN-20017|' + identity + suffix).encode()).hexdigest()

def manifest():
    path = CACHE / 'encoded_manifest.json'
    if path.exists():
        return shared.load(path)['rows']
    members = shared.role('fit6800')
    settings = {}
    for label in ('0', '1'):
        selected = sorted((row for row in members if row['label'] == label), key=lambda row: hash_key(row['image_id']))
        count = len(selected)
        chains = ['direct'] * (count * 4 // 10) + ['pre'] * (count * 3 // 10)
        chains += ['mid'] * (count - len(chains))
        qualities = [95] * (count * 2 // 10) + [75] * (count - count * 2 // 10)
        kernels = ['bilinear'] * (count // 2) + ['bicubic'] * (count - count // 2)
        for field, values in (('chain', chains), ('quality', qualities), ('kernel', kernels)):
            ordered = sorted(selected, key=lambda row: hash_key(row['image_id'], '|' + field))
            for row, value in zip(ordered, values):
                settings.setdefault(row['image_id'], {})[field] = value
    records = []
    for index, row in enumerate(members):
        rng = np.random.default_rng(int(hash_key(row['image_id'], '|random')[:16], 16))
        config = settings[row['image_id']]
        factor = float(rng.uniform(.70, .95))
        records.append({'image_id': row['image_id'], 'label': int(row['label']), 'index': index,
                        'original_pixel_sha256': row['pixel_sha256'], **config,
                        'edge': round(512 * factor) if config['chain'] != 'direct' else 512,
                        'factor': factor, 'flipped': bool(rng.random() < .5)})
    shared.freeze(path, {'salt': 'V20-BN-20017|image_id', 'pillow': pillow_version,
                          'fit6800_sha256': shared.digest(shared.STATE / 'roles/fit6800.csv'), 'rows': records})
    quotas = []
    for role in ('fit6800', 'fit_F1024', 'fit_F128'):
        identities = {row['image_id'] for row in shared.role(role)}
        for label in (0, 1):
            subset = [row for row in records if row['image_id'] in identities and row['label'] == label]
            for field in ('chain', 'quality', 'kernel'):
                quotas.extend({'role': role, 'label': label, 'field': field, 'value': value, 'count': count, 'class_images': len(subset)}
                              for value, count in Counter(row[field] for row in subset).items())
    shared.table(CACHE / 'actual_fold_quotas.csv', quotas)
    return records

def build_cache():
    marker = CACHE / 'complete.json'
    if marker.exists():
        receipt = shared.load(marker)
        shared.require(receipt['manifest_sha256'] == shared.digest(CACHE / 'encoded_manifest.json'), 'Cache manifest changed')
        return
    records = manifest()
    required = len(records) * 2 * 3 * 512 * 512 * 4 + len(records) * 512 * 512 * 3
    shared.require(required <= 48 * 1024 ** 3, 'V20 cache exceeds 48 GiB')
    shared.require(__import__('shutil').disk_usage(shared.ROOT).free > required + 10 * 1024 ** 3, 'Insufficient cache space')
    CACHE.mkdir(parents=True, exist_ok=True)
    residuals = np.lib.format.open_memmap(RESIDUALS, mode='w+', dtype=np.float32, shape=(len(records), 2, 3, 512, 512))
    encoded_cache = np.lib.format.open_memmap(CACHE / 'encoded_uint8.npy', mode='w+', dtype=np.uint8, shape=(len(records), 512, 512, 3))
    operator = MaskMedianValues().cuda().eval()
    source_images = TrainingImages(shared.role('fit6800'), shared.configuration('GN_F0_s17'))
    digests = []
    started = time.perf_counter()
    with torch.inference_mode():
        for offset in range(0, len(records), 8):
            selected = records[offset:offset + 8]
            native_images, encoded_images = [], []
            for record in selected:
                original = source_images._image(record['index'])
                shared.require(hashlib.sha256(b'RGB:512x512:' + np.array(original).tobytes()).hexdigest() == record['original_pixel_sha256'], 'Original pixel identity changed')
                encoded, unused = transform(original, 'M', record['chain'], record['quality'], record['edge'], record['kernel'], {})
                if record['flipped']:
                    original = original.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                    encoded = encoded.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                pixels = np.array(encoded)
                encoded_cache[record['index']] = pixels
                digests.append({'image_id': record['image_id'], 'encoded_pixel_sha256': hashlib.sha256(pixels.tobytes()).hexdigest()})
                native_images.append(to_tensor(original))
                encoded_images.append(to_tensor(encoded))
            for view, images in enumerate((native_images, encoded_images)):
                values = normalized(torch.stack(images).cuda())
                residuals[offset:offset + len(images), view] = (values - operator(values)).cpu().numpy()
            if offset % 160 == 0:
                shared.status('cache_build', images_completed=offset + len(selected), images_total=len(records),
                              seconds=time.perf_counter() - started)
                residuals.flush()
                encoded_cache.flush()
    residuals.flush()
    encoded_cache.flush()
    del residuals, encoded_cache, operator
    shared.table(CACHE / 'pixel_hashes.csv', digests)
    shared.save(marker, {'completed': True, 'images': len(records), 'bytes': required,
                        'manifest_sha256': shared.digest(CACHE / 'encoded_manifest.json'),
                        'pixel_hashes_sha256': shared.digest(CACHE / 'pixel_hashes.csv'),
                        'seconds': time.perf_counter() - started, 'dtype': 'float32', 'operator': 'normalized masked_median3',
                        'native_encoded_same_flip': True, 'training_only': True})
    shared.event('cache_complete', **shared.load(marker))

def batches(members, recipe, batch_size=8, reverse=False):
    records = manifest()
    lookup = {row['image_id']: row['index'] for row in records}
    indices = [lookup[row['image_id']] for row in members]
    if reverse:
        indices.reverse()
    array = np.load(RESIDUALS, mmap_mode='r')
    for view, weight in ((0, .375), (1, .625)) if recipe == 'R_M' else ((1, 1.),):
        for offset in range(0, len(indices), batch_size):
            values = np.array(array[indices[offset:offset + batch_size], view], copy=True)
            yield torch.from_numpy(values).cuda(), weight

def early_inputs(model, residual, targets):
    found = {}
    def record(name, values):
        if name in targets:
            found[name] = values
        return len(found) == len(targets)
    values = model.cbr1[0](residual)
    if record('cbr1.1', values):
        return found
    values = model.cbr1[2](model.cbr1[1](values))
    values = model.cbr2[0](values)
    if record('cbr2.1', values):
        return found
    values = model.cbr2[2](model.cbr2[1](values))
    for stage in range(2):
        for position in range(2):
            block = model.feature[stage][position]
            prefix = 'feature.' + str(stage) + '.' + str(position)
            first = block.layers[0](values)
            first_target = prefix + '.layers.1'
            shortcut_target = prefix + '.shortcut.1'
            if first_target in targets:
                record(first_target, first)
                if shortcut_target in targets:
                    record(shortcut_target, block.shortcut[0](values))
                if len(found) == len(targets):
                    return found
            if shortcut_target in targets:
                record(shortcut_target, block.shortcut[0](values))
                if len(found) == len(targets):
                    return found
            first = block.layers[2](block.layers[1](first))
            second = block.layers[3](first)
            if record(prefix + '.layers.4', second):
                return found
            values = block.relu(block.layers[4](second) + block.shortcut(values))
    raise RuntimeError('Unresolved calibration targets: ' + repr(targets))

def from_residual(model, residual):
    features = model.feature(model.cbr2(model.cbr1(residual)))
    return model.logit(model.avg_pool(features).flatten(1)).flatten()

class Moments:
    def __init__(self):
        self.count, self.mean, self.m2 = 0., None, None

    def add(self, values, weight):
        variance, mean = torch.var_mean(values.double(), dim=(0, 2, 3), correction=0)
        count = values.shape[0] * values.shape[2] * values.shape[3] * weight
        m2 = variance * count
        if self.mean is None:
            self.count, self.mean, self.m2 = count, mean, m2
            return
        total = self.count + count
        difference = mean - self.mean
        self.m2 = self.m2 + m2 + difference.square() * (self.count * count / total)
        self.mean = self.mean + difference * (count / total)
        self.count = total

def recalibrate(model, members, recipe, batch_size=8, reference=False, reverse=False, context=None):
    model.eval().requires_grad_(False)
    before = shared.parameters_hash(model)
    modules = dict(model.named_modules())
    grouping = [(name,) for group in GROUPS for name in group] if reference else GROUPS
    observations = []
    started = time.perf_counter()
    with torch.inference_mode():
        for group_index, group in enumerate(grouping):
            statistics = {name: Moments() for name in group}
            for batch_index, (values, weight) in enumerate(batches(members, recipe, batch_size, reverse)):
                if reference:
                    captured = {}
                    handles = [modules[name].register_forward_pre_hook(lambda module, inputs, name=name: captured.update({name: inputs[0].clone()})) for name in group]
                    from_residual(model, values)
                    for handle in handles:
                        handle.remove()
                else:
                    captured = early_inputs(model, values, group)
                for name in group:
                    statistics[name].add(captured[name], weight)
                if context and batch_index % 80 == 0:
                    shared.status('BN_calibration', **context, group=group_index + 1, groups=len(grouping),
                                  batch=batch_index + 1, seconds=time.perf_counter() - started)
            for name, moments in statistics.items():
                shared.require(moments.count > 0 and bool(torch.isfinite(moments.m2).all()), 'Invalid BN moments')
                module = modules[name]
                module.running_mean.copy_(moments.mean.float())
                module.running_var.copy_((moments.m2 / moments.count).float().clamp_min(0))
                module.num_batches_tracked.fill_(1)
                observations.append({'module': name, 'weighted_elements': moments.count,
                                     'mean': moments.mean.cpu().tolist(), 'population_variance': (moments.m2 / moments.count).cpu().tolist()})
    shared.require(shared.parameters_hash(model) == before, 'BN calibration changed a learnable parameter')
    return {'recipe': recipe, 'observations': observations, 'groups': len(grouping),
            'seconds': time.perf_counter() - started, 'parameters_sha256': before,
            'buffers_sha256': shared.buffers_hash(model), 'training_images': len(members),
            'weighted_population_variance': True, 'optimizer_updates': 0}


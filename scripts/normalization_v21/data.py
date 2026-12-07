from collections import OrderedDict
import io

import numpy as np
from PIL import Image
from scipy.special import expit
import torch
from torch.utils.data import DataLoader

from src.data import sample_rng, to_tensor
from normalization_v21 import common as shared


PANELS = OrderedDict()


def process(image, condition, identity):
    jpeg = shared.old.previous.previous.old.jpeg
    if condition == 'U1':
        with io.BytesIO() as buffer:
            image.save(buffer, format='WEBP', quality=80, method=4)
            buffer.seek(0)
            with Image.open(buffer) as decoded:
                return decoded.convert('RGB')
    if condition == 'U2':
        return jpeg(image, 65, 2)
    if condition in ('U3', 'U4', 'U5', 'U6'):
        first_kernel = Image.Resampling.BOX if condition in ('U4', 'U6') else Image.Resampling.LANCZOS
        last_kernel = Image.Resampling.BILINEAR if condition in ('U4', 'U6') else Image.Resampling.LANCZOS
        if condition == 'U5':
            image = jpeg(image, 85, 2)
        image = image.resize((384, 384), first_kernel)
        if condition == 'U6':
            image = jpeg(image, 85, 2)
        return image.resize((512, 512), last_kernel)
    if condition == 'G1':
        image = image.resize((300, 300), Image.Resampling.LANCZOS)
        return jpeg(image, 80, 2).resize((512, 512), Image.Resampling.LANCZOS)
    if condition == 'G2':
        image = image.crop((38, 38, 473, 473)).resize((512, 512), Image.Resampling.BILINEAR)
        return jpeg(image, 80, 2)
    if condition.startswith('Dscale_'):
        unused, edge, chain = condition.split('_')
        image = image.resize((int(edge), int(edge)), Image.Resampling.BILINEAR)
        if chain == 'mid':
            image = jpeg(image, 80, 2)
        return image.resize((512, 512), Image.Resampling.BILINEAR)
    return shared.old.previous.previous.process(image, condition, identity)


class EvaluationImages(shared.old.previous.EvaluationImages):
    def __getitem__(self, index):
        condition_index, position = divmod(index, len(self.rows))
        condition = self.conditions[condition_index]
        if self.array is None:
            self.array = np.load(shared.old.previous.previous.old.base.bridge.current.CACHE, mmap_mode='r')
        row = self.rows[position]
        image = Image.fromarray(np.array(self.array[self.indices[row['image_id']]], copy=True))
        return {'images': to_tensor(process(image, condition, row['image_id'])),
                'label': int(row['label']), 'image_id': row['image_id'], 'condition': condition}


class Sampler(shared.old.previous.Sampler):
    def __init__(self, members, config):
        super().__init__(members, 'M', config['seed'])
        self.config = config
        self.encoded_schedules = {}

    def schedule(self, group, label):
        key = (group, label)
        if key not in self.encoded_schedules:
            chains = ['direct'] * 32 + ['pre'] * 24 + ['mid'] * 24
            qualities = ['JPEG95'] * 16 + ['JPEG75'] * 64
            random = sample_rng(self.seed, group, label, 19071)
            self.encoded_schedules[key] = (random.permutation(chains), random.permutation(qualities))
        return self.encoded_schedules[key]

    def __iter__(self):
        for offset, keys in enumerate(super().__iter__()):
            if self.config['views'] == 'single':
                yield keys
                continue
            global_step = self.epoch * 175 + offset
            group, within = divmod(global_step, 5)
            output = []
            positions = {0: 0, 1: 0}
            for original in keys:
                key = list(original)
                label = int(self.rows[key[0]]['label'])
                position = within * 16 + positions[label]
                positions[label] += 1
                chains, qualities = self.schedule(group, label)
                key[4], key[5] = str(qualities[position]), str(chains[position])
                random = sample_rng(self.seed, key[1], key[0], 15030)
                factor = float(random.uniform(.70, .95))
                key[6] = round(512 * factor) if key[5] in ('pre', 'mid') else 512
                key[7] = 'bicubic' if random.random() < .5 else 'bilinear'
                key[8] = {**key[8], 'factor': factor, 'paired': True}
                output.append(tuple(key))
            yield output


class TrainingImages(shared.old.previous.TrainingImages):
    def __init__(self, members, config):
        super().__init__(members, 'M', config['seed'])
        self.config = config

    def __getitem__(self, key):
        result = super().__getitem__(key)
        if self.config['views'] != 'single':
            image = self._image(key[0])
            if result['flipped']:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            result['native'] = to_tensor(image)
        return result


def collate(items):
    result = {field: [item[field] for item in items] for field in items[0]}
    result['labels'] = torch.tensor(result.pop('label'), dtype=torch.float32)
    result['image_ids'] = result.pop('image_id')
    return result


def loader(dataset, sampling=None, batch_size=8, workers=2):
    options = {'num_workers': workers, 'pin_memory': True,
               'generator': torch.Generator().manual_seed(10017), 'collate_fn': collate}
    if workers:
        options.update(persistent_workers=True, prefetch_factor=2)
    if sampling is None:
        return DataLoader(dataset, batch_size=batch_size, shuffle=False, **options)
    return DataLoader(dataset, batch_sampler=sampling, **options)


def normalized(images):
    return shared.old.previous.previous.old.base.normalized(images)


def predict(model, batches, branch='native', context=None):
    model.eval()
    output = []
    with shared.old.previous.previous.old.base.bridge.inference_settings(), torch.inference_mode():
        for batch_index, batch in enumerate(batches):
            shared.check_pause()
            images = torch.stack(batch['images']).cuda(non_blocking=True)
            scores = model(normalized(images), branch=branch).float().cpu().tolist()
            shared.require(np.isfinite(scores).all(), 'Nonfinite V21 FP32 inference')
            output.extend({'image_id': identity, 'label': int(label), 'condition': condition,
                           'logit': score, 'probability': float(expit(score)), 'prediction': int(score >= 0)}
                          for identity, label, condition, score in zip(batch['image_ids'], batch['labels'], batch['condition'], scores))
            if context and batch_index % 30 == 0:
                shared.status('evaluation', **context, branch=branch, inference_batch=batch_index + 1)
    return output


def panel(model, members, conditions=('A_raw',), branch='native', context=None):
    key = (shared.identity_hash(members), tuple(conditions))
    if key not in PANELS:
        while len(PANELS) >= 2:
            PANELS.popitem(last=False)
        PANELS[key] = loader(EvaluationImages(members, conditions))
    PANELS.move_to_end(key)
    return predict(model, PANELS[key], branch, context)


def clear():
    PANELS.clear()

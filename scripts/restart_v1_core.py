import collections
import io
import math
import os
from pathlib import Path

os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as functional
from torch.utils.data import Dataset, Sampler
import timm

import representation_v1_core as common


ROOT = common.ROOT
STATE = ROOT / 'research/restart_v1'
PROPOSAL = ROOT / 'research/next_round_20261125/protocol.json'
CONDITIONS = ('identity', 'jpeg75', 'jpeg85', 'down075_jpeg75', 'jpeg75_down075')
PATCHES = 9
SIDE = 128


def rng(*parts):
    import hashlib
    key = '/'.join(str(part) for part in ('RST1', 17, *parts))
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'little'))


def setup():
    common.setup()


def sources():
    paths = [Path(__file__), ROOT / 'scripts/restart_v1.py', ROOT / 'scripts/restart_v1_checks.py',
             ROOT / 'scripts/restart_v1_features.py', ROOT / 'scripts/representation_v1_core.py',
             common.MANIFEST, ROOT / 'data/sample_submission.csv', PROPOSAL]
    return {path.relative_to(ROOT).as_posix(): common.file_hash(path) for path in paths}


def validate():
    common.require(common.load_json(STATE / 'dependencies.json') == sources(), 'Frozen RST1 sources changed')


def train_rows():
    return [row for row in common.split_rows('train') if min(int(row['width']), int(row['height'])) >= SIDE]


def partitions():
    rows = train_rows()
    strata = collections.defaultdict(list)
    for row in rows:
        if int(row['label']) == 0:
            short = min(int(row['width']), int(row['height']))
            strata[sum(short >= boundary for boundary in (192, 256, 384, 512, 768))].append(row)
    ordered = []
    for key in sorted(strata):
        ordered.extend(sorted(strata[key], key=lambda row: common.digest(['RST1-real-split', row['image_id']])))
    predictor = ordered[::2]
    classifier_real = ordered[1::2]
    classifier = classifier_real + [row for row in rows if int(row['label']) == 1]
    common.require(len(predictor) == len(classifier_real) == 1364 and len(classifier) == 4164, 'R/C split counts differ')
    common.require(not ({row['image_id'] for row in predictor} & {row['image_id'] for row in classifier}), 'Predictor real leaked into classifier')
    return predictor, classifier


def prepare():
    STATE.mkdir(parents=True, exist_ok=True)
    original = common.load_json(PROPOSAL)
    common.require(original['budget']['seed'] == 17 and original['A1']['updates'] == 26250, 'Unexpected proposal')
    fit = train_rows()
    dev = common.split_rows('dev')
    predictor, classifier = partitions()
    common.require(len(fit) == 5528 and len(dev) == 1200, 'Manifest counts changed')
    common.require(not ({row['group_id'] for row in fit} & {row['group_id'] for row in dev}), 'Train/dev group overlap')
    for row in fit + dev:
        common.image_path(row)
    records = {'proposal_hash': common.file_hash(PROPOSAL), 'fit': [row['image_id'] for row in fit],
               'dev': [row['image_id'] for row in dev], 'predictor_R': [row['image_id'] for row in predictor],
               'classifier_C': [row['image_id'] for row in classifier],
               'resolved_defaults': {'A1_AdamW_betas': [.9, .999], 'A1_decay': 'all trainable parameters',
                                     'B1_mu': 'sigmoid', 'B1_sigma': '1/255 + (.5-1/255)*sigmoid',
                                     'B1_mask_fill': .5, 'B0_gradient_bins': 4, 'B1_feature_dimensions': 42,
                                     'B0_gradient_edges_sample': 'R center patch, 8-pixel grid, no dev or test',
                                     'queue': ['A1', 'B1'], 'A2_automatic': False}}
    for name, value in (('protocol.json', records), ('dependencies.json', sources())):
        path = STATE / name
        if path.exists():
            common.require(common.load_json(path) == value, f'Existing frozen record differs: {name}')
        else:
            common.save_json(path, value)
    for role, rows in (('fit', fit), ('predictor_R', predictor), ('classifier_C', classifier), ('dev', dev)):
        path = STATE / 'splits' / f'{role}.csv'
        if not path.exists():
            common.write_csv(path, rows)
    return fit, dev


def jpeg(image, quality=75):
    with io.BytesIO() as buffer:
        image.save(buffer, format='JPEG', quality=quality, subsampling=2, optimize=False, progressive=False)
        buffer.seek(0)
        with Image.open(buffer) as encoded:
            return encoded.convert('RGB')


def load_image(row, purpose='train'):
    with Image.open(common.image_path(row, purpose)) as source:
        return source.convert('RGB')


def supplemental(image):
    scale = SIDE / min(image.size)
    return image.resize((max(SIDE, math.ceil(image.width * scale)), max(SIDE, math.ceil(image.height * scale))), Image.Resampling.BICUBIC)


def locations(width, height, random=None):
    horizontal, vertical = width - SIDE, height - SIDE
    common.require(min(horizontal, vertical) >= 0, 'Native patch would require training resize')
    if random is None:
        return [(left, top) for top in (0, vertical // 2, vertical) for left in (0, horizontal // 2, horizontal)]
    capacity = (horizontal + 1) * (vertical + 1)
    selected = random.choice(capacity, size=min(PATCHES, capacity), replace=False).tolist()
    selected += [selected[index % len(selected)] for index in range(PATCHES - len(selected))]
    return [(position % (horizontal + 1), position // (horizontal + 1)) for position in selected]


def area_covered(coordinates):
    boundaries = sorted({left for left, top in coordinates} | {left + SIDE for left, top in coordinates})
    area = 0
    for left, right in zip(boundaries, boundaries[1:]):
        intervals = sorted((top, top + SIDE) for origin, top in coordinates if origin <= left < origin + SIDE)
        upper = -1
        length = 0
        for start, stop in intervals:
            length += max(0, stop - max(start, upper))
            upper = max(upper, stop)
        area += (right - left) * length
    return area


def bag(image, image_id, step=None, condition='identity'):
    original_size = image.size
    if condition != 'identity' and condition != 'half_restore_region':
        for part in condition.split('_'):
            if part == 'down075':
                image = image.resize(tuple(max(1, round(value * .75)) for value in image.size), Image.Resampling.BILINEAR)
            elif part.startswith('jpeg'):
                image = jpeg(image, int(part[4:]))
            else:
                raise ValueError(condition)
    upsampled = min(image.size) < SIDE
    common.require(step is None or not upsampled, 'Training interpolation forbidden')
    if upsampled:
        image = supplemental(image)
    random = rng('bag', image_id, step) if step is not None else None
    coordinates = locations(*image.size, random)
    flip = bool(random.random() < .5) if random is not None else False
    patches = []
    for left, top in coordinates:
        patch = image.crop((left, top, left + SIDE, top + SIDE))
        if condition == 'half_restore_region':
            patch = patch.resize((64, 64), Image.Resampling.BICUBIC).resize((128, 128), Image.Resampling.BICUBIC)
        patch = jpeg(patch)
        if flip:
            patch = patch.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        patches.append(torch.from_numpy(np.asarray(patch, dtype=np.uint8).copy()).permute(2, 0, 1))
    trace = {'image_id': image_id, 'step': step, 'source_size': list(original_size), 'effective_size': list(image.size),
             'xy': coordinates, 'new_patch_JPEG_encodings': PATCHES, 'quality': 75, 'flip': flip,
             'supplemented': upsampled, 'unique_regions': len(set(coordinates)),
             'coverage': area_covered(coordinates) / (image.width * image.height), 'condition': condition}
    return torch.stack(patches), trace


class BalancedSampler(Sampler):
    def __init__(self, rows, start=0, stop=26250, batch=32, predictor=False):
        common.require(all(row['split'] == 'train' for row in rows), 'Training split required')
        common.require(all(min(int(row['width']), int(row['height'])) >= SIDE for row in rows), 'Small training image rejected')
        self.rows, self.start, self.stop, self.batch, self.predictor = rows, start, stop, batch, predictor
        self.groups = [[index for index, row in enumerate(rows) if int(row['label']) == label] for label in (0, 1)]

    def __iter__(self):
        for block in range(self.start // 175, math.ceil(self.stop / 175)):
            streams = {}
            randoms = {}
            for label in ((0,) if self.predictor else (0, 1)):
                randoms[label] = rng('sampler', block, label, self.predictor)
                streams[label] = collections.deque(randoms[label].permutation(self.groups[label]).tolist())
            for offset in range(175):
                step = block * 175 + offset
                keys = []
                for label in streams:
                    selected = []
                    required = self.batch if self.predictor else self.batch // 2
                    while len(selected) < required:
                        if not streams[label]:
                            streams[label].extend(randoms[label].permutation(self.groups[label]).tolist())
                        candidate = streams[label].popleft()
                        if candidate not in selected:
                            selected.append(candidate)
                    keys.extend((index, step) for index in selected)
                if self.start <= step < self.stop:
                    yield keys

    def __len__(self):
        return self.stop - self.start


class FitDataset(Dataset):
    def __init__(self, rows, predictor=False):
        common.require(rows and all(row['split'] == 'train' for row in rows), 'Only original fit is permitted')
        self.rows, self.predictor = rows, predictor
        self.cache = collections.OrderedDict()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        index, step = key
        row = self.rows[index]
        identifier = row['image_id']
        image = self.cache.pop(identifier) if identifier in self.cache else load_image(row)
        self.cache[identifier] = image
        while len(self.cache) > 16:
            self.cache.popitem(last=False)
        if self.predictor:
            random = rng('predictor-view', identifier, step)
            left, top = int(random.integers(image.width - SIDE + 1)), int(random.integers(image.height - SIDE + 1))
            patch = jpeg(image.crop((left, top, left + SIDE, top + SIDE)))
            flip = bool(random.random() < .5)
            if flip:
                patch = patch.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            images = torch.from_numpy(np.asarray(patch, dtype=np.uint8).copy()).permute(2, 0, 1)
            trace = {'image_id': identifier, 'step': step, 'xy': [left, top], 'flip': flip,
                     'new_patch_JPEG_encodings': 1, 'supplemented': False}
        else:
            images, trace = bag(image, identifier, step)
        return {'images': images, 'label': int(row['label']), 'trace': trace}


def collate_fit(items):
    return {'images': torch.stack([item['images'] for item in items]),
            'labels': torch.tensor([item['label'] for item in items], dtype=torch.float32),
            'traces': [item['trace'] for item in items]}


class EvaluationSource(Dataset):
    def __init__(self, rows, condition, purpose):
        self.rows, self.condition, self.purpose = rows, condition, purpose
        common.require(purpose in ('dev', 'test', 'fit'), 'Unknown evaluation role')
        expected = 'train' if purpose == 'fit' else purpose
        common.require(all(row['split'] == expected for row in rows), 'Evaluation split mismatch')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        images, trace = bag(load_image(row, 'test' if self.purpose == 'test' else 'train'), row['image_id'], condition=self.condition)
        return images, trace


def collate_source(items):
    return torch.stack([item[0] for item in items]), [item[1] for item in items]


def ensure_cache(rows, purpose='dev', condition='identity', workers=6):
    from torch.utils.data import DataLoader
    folder = STATE / 'cache' / f'{purpose}_{condition}_{common.digest([row["image_id"] for row in rows])[:12]}'
    receipt = folder / 'receipt.json'
    expected = {'rows': common.digest(rows), 'sources': common.load_json(STATE / 'dependencies.json'), 'condition': condition, 'purpose': purpose}
    if receipt.exists():
        common.require(common.load_json(receipt)['identity'] == expected, 'Cache identity changed')
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / 'images.npy'
    temporary = folder / 'images.writing.npy'
    pixels = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.uint8, shape=(len(rows), PATCHES, 3, SIDE, SIDE))
    loader = DataLoader(EvaluationSource(rows, condition, purpose), batch_size=8, num_workers=workers,
                        collate_fn=collate_source, generator=torch.Generator().manual_seed(17003))
    traces, offset = [], 0
    for images, items in loader:
        pixels[offset:offset + len(images)] = images.numpy()
        traces.extend(items)
        offset += len(images)
    common.require(offset == len(rows), 'Cache count mismatch')
    pixels.flush()
    del pixels
    os.replace(temporary, target)
    common.save_json(folder / 'traces.json', traces)
    common.write_csv(folder / 'rows.csv', rows)
    common.save_json(receipt, {'identity': expected, 'count': len(rows), 'pixels_sha256': common.file_hash(target)})
    return folder


class CachedBags(Dataset):
    def __init__(self, folder):
        self.folder = Path(folder)
        self.rows = common.read_csv(self.folder / 'rows.csv')
        self.traces = common.load_json(self.folder / 'traces.json')
        self.pixels = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if self.pixels is None:
            self.pixels = np.load(self.folder / 'images.npy', mmap_mode='r')
        return {'images': torch.from_numpy(self.pixels[index].copy()), 'row': self.rows[index], 'trace': self.traces[index]}


def collate_bags(items):
    return {'images': torch.stack([item['images'] for item in items]), 'rows': [item['row'] for item in items], 'traces': [item['trace'] for item in items]}


class AttentionDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = timm.create_model('convnextv2_pico', pretrained=False, num_classes=0, drop_path_rate=.1)
        features = self.encoder.num_features
        self.attention_tanh = nn.Linear(features, 128)
        self.attention_sigmoid = nn.Linear(features, 128)
        self.attention_score = nn.Linear(128, 1, bias=False)
        nn.init.zeros_(self.attention_score.weight)
        self.classifier = nn.Linear(features, 1)

    def forward(self, images, details=False):
        originals, slots = images.shape[:2]
        features = self.encoder(images.flatten(0, 1)).reshape(originals, slots, -1)
        hidden = self.attention_tanh(features).tanh() * self.attention_sigmoid(features).sigmoid()
        attention = self.attention_score(hidden).squeeze(-1).float().softmax(1)
        pooled = (features.float() * attention[:, :, None]).sum(1)
        logits = self.classifier(pooled).squeeze(-1).float()
        if details:
            patch_logits = self.classifier(features.float()).squeeze(-1).float()
            return logits, attention, patch_logits
        return logits


def conv_block(input_channels, output_channels):
    return nn.Sequential(nn.Conv2d(input_channels, output_channels, 3, padding=1), nn.GroupNorm(8, output_channels), nn.ReLU(),
                         nn.Conv2d(output_channels, output_channels, 3, padding=1), nn.GroupNorm(8, output_channels), nn.ReLU())


class ConditionalPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = conv_block(4, 32)
        self.second = conv_block(32, 64)
        self.third = conv_block(64, 128)
        self.pool = nn.MaxPool2d(2)
        self.up_second = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.decode_second = conv_block(128, 64)
        self.up_first = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.decode_first = conv_block(64, 32)
        self.output = nn.Conv2d(32, 6, 1)
        with torch.no_grad():
            self.output.bias[:3].zero_()
            self.output.bias[3:].fill_(math.log((.1 - 1 / 255) / (.5 - .1)))

    def forward(self, images):
        first = self.first(images)
        second = self.second(self.pool(first))
        third = self.third(self.pool(second))
        second = self.decode_second(torch.cat((self.up_second(third), second), dim=1))
        output = self.output(self.decode_first(torch.cat((self.up_first(second), first), dim=1))).float()
        return output[:, :3].sigmoid(), 1 / 255 + (.5 - 1 / 255) * output[:, 3:].sigmoid()


def mask_inputs(images, phases):
    height, width = images.shape[-2:]
    vertical = torch.arange(height, device=images.device)[:, None]
    horizontal = torch.arange(width, device=images.device)[None, :]
    parity = 2 * (vertical % 2) + horizontal % 2
    hidden = parity[None, None] == phases[:, None, None, None]
    masked = torch.where(hidden, .5, images)
    return torch.cat((masked, (~hidden).float()), dim=1), hidden


def predictor_loss(model, images, phases, amp=True):
    inputs, hidden = mask_inputs(images, phases)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
        mean, sigma = model(inputs)
    nll = sigma.log() + .5 * ((images - mean) / sigma).square()
    return (nll * hidden).sum() / (hidden.sum() * 3)


def learning_rate(step, total, maximum, warmup, minimum):
    if step < warmup:
        return maximum * (step + 1) / warmup
    fraction = (step - warmup) / (total - warmup - 1)
    return minimum + .5 * (maximum - minimum) * (1 + math.cos(math.pi * fraction))


def run_folder(experiment):
    common.require(experiment in ('A1', 'B1'), 'Only two core experiments are authorized without feedback')
    return ROOT / 'runs' / f'RST1_{experiment}_s17'

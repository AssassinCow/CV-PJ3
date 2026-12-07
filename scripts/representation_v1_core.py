import collections
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import types
import uuid

os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import numpy as np
from PIL import Image
from scipy.special import expit
from scipy.stats import rankdata
import torch
from torch import nn
from torch.nn import functional
from torch.utils.data import Dataset, Sampler
import timm


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/representation_v1'
MANIFEST = ROOT / 'splits/manifest.csv'
ORDER = ('T0', 'T2', 'T1', 'M0')
CONDITIONS = ('identity', 'jpeg75', 'jpeg85', 'down075_jpeg75', 'jpeg75_down075')
TOTAL_STEPS = 6600
STEPS_PER_BLOCK = 44
EVAL_INTERVAL = 220
FIELDS = ('image_id', 'group_id', 'label', 'width', 'height', 'condition', 'logit', 'probability', 'prediction', 'global_views', 'local_views')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def payload(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2) + '\n').encode('utf-8')


def digest(value):
    return hashlib.sha256(payload(value)).hexdigest()


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def atomic_bytes(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    with temporary.open('xb') as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def save_json(path, value):
    atomic_bytes(path, payload(value))


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def append_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
        handle.flush()


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields=None):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(path, stream.getvalue().encode('utf-8'))


@contextmanager
def lock(path):
    import msvcrt
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as handle:
        if path.stat().st_size == 0:
            handle.write(b'0')
            handle.flush()
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def setup(seed=17):
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state()}


def restore_rng(value):
    random.setstate(value['python'])
    np.random.set_state(value['numpy'])
    torch.set_rng_state(value['torch'].cpu())
    torch.cuda.set_rng_state(value['cuda'].cpu())


def model_hash(model):
    result = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        result.update(name.encode())
        result.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def protocol():
    return {'id': 'RP1_20261125', 'version': 1, 'created_at_local_date': '2026-11-25',
            'order': list(ORDER), 'maximum_full_trainings': 4, 'seed': 17,
            'split': 'original manifest train5600 / dev1200; historical audit not used',
            'test_fit': False, 'pretrained': False, 'external_images': False, 'pseudo_labels': False,
            'target': {'competition_accuracy_strictly_greater_than': .611, 'aspiration_not_prediction': .70},
            'models': {'T0': 'vit_tiny_patch16_224 BCE', 'T1': 'same ViT + global InfoNCE',
                       'T2': 'same ViT + global and local-to-global InfoNCE', 'M0': 'mambaout_femto BCE'},
            'timm': '1.0.31', 'pretrained_argument': False, 'drop_path_rate': .1, 'other_dropout': 0,
            'position_interpolation': 'fixed CPU-derived bicubic-AA 14x14 to 6x6 linear map; deterministic GPU matmul backward',
            'views': {'global_count': 2, 'global_output': 224, 'global_side_fraction': [.7, 1.],
                      'local_count': 2, 'local_output': 96, 'local_side_fraction': [.3, .5],
                      'interpolation': 'Pillow BICUBIC, isotropic square crop, no padding', 'flip_probability': .5},
            'jpeg_per_class_per_batch': {'identity': 32, '75': 16, '85': 8, '95': 8},
            'jpeg': {'position': 'whole RGB before crops; shared across four views', 'subsampling': 2, 'optimize': False, 'progressive': False},
            'decode': 'Pillow RGB, discard alpha, no EXIF transpose, no ICC conversion',
            'normalization': 'uint8 / 127.5 - 1',
            'batch_originals': 128, 'class_counts': [64, 64], 'micro_batch_originals': 64,
            'blocks': 150, 'steps_per_block': STEPS_PER_BLOCK, 'steps': TOTAL_STEPS,
            'original_exposures_per_class_per_block': 2816,
            'optimizer': {'name': 'AdamW', 'lr': .0005, 'betas': [.9, .99], 'eps': 1e-8, 'weight_decay': .05,
                          'warmup_steps': 440, 'minimum_lr': .000001, 'clip': 1.,
                          'no_decay': 'bias, 1D/norm parameters, positional/class embeddings'},
            'contrastive': {'temperature': .1, 'positive': 'next distinct image in within-class batch order',
                            'negatives': 'all 64 opposite-class originals in target view; keys receive gradients',
                            'global': 'mean C(g0,g1), C(g1,g0)',
                            'local_global': 'mean over 2 local x 2 global view pairs',
                            'projection_head': False, 'weight': .1, 'zero_until_step': 440, 'ramp_steps': 440},
            'classification': 'equal BCE mean over four views', 'precision': 'BF16 feature forwards; FP32 losses and evaluation; TF32 disabled',
            'evaluation_interval': EVAL_INTERVAL, 'selection': 'raw dev BAcc, lower BCE, earlier step',
            'evaluation': {'global_side': 'short side', 'local_side': 'round(.4*short side), minimum 1',
                           'positions': 'center and corners, deduplicated separately',
                           'aggregation': '.5*mean(global logits)+.5*mean(local logits)', 'threshold': .5,
                           'default_entry': 'RGB decode, no additional JPEG'},
            'conditions': list(CONDITIONS), 'monitor_seconds': 1200,
            'submission': 'one selected checkpoint CSV per run, manual upload; no local promotion gate, no threshold/fusion search',
            'interpretation': 'CoDE-inspired joint BCE adaptation, not original CoDE reproduction; comparisons are single seed and exploratory'}


def source_hashes():
    paths = [ROOT / 'scripts' / name for name in ('representation_v1.py', 'representation_v1_core.py', 'representation_v1_checks.py')]
    paths += [MANIFEST, ROOT / 'data/sample_submission.csv', ROOT / 'research/debias_v5/content/annotations.csv']
    return {str(path.relative_to(ROOT)): file_hash(path) for path in paths}


def validate_sources():
    require(load_json(STATE / 'protocol.json') == protocol(), 'Frozen protocol changed')
    require(load_json(STATE / 'dependencies.json') == source_hashes(), 'Frozen source, split or template changed')


def split_rows(role):
    require(role in ('train', 'dev'), 'Only original train and dev may be loaded')
    rows = [row for row in read_csv(MANIFEST) if row['split'] == role]
    return rows


def image_path(row, purpose='train'):
    path = (ROOT / 'data' / row['image_path']).resolve()
    allowed = (ROOT / 'data/dataset' / ('test' if purpose == 'test' else 'train')).resolve()
    require(path.is_relative_to(allowed) and path.is_file(), 'Forbidden image path')
    return path


def data_rng(*parts):
    key = '/'.join(str(part) for part in ('RP1', 17, *parts))
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'little'))


def jpeg(image, quality):
    with io.BytesIO() as buffer:
        image.save(buffer, format='JPEG', quality=int(quality), subsampling=2, optimize=False, progressive=False)
        buffer.seek(0)
        with Image.open(buffer) as source:
            return source.convert('RGB')


def external(image, condition):
    require(condition in CONDITIONS, 'Unknown diagnostic treatment')
    for part in condition.split('_'):
        if part == 'identity':
            continue
        if part == 'down075':
            image = image.resize(tuple(max(1, round(dimension * .75)) for dimension in image.size), Image.Resampling.BILINEAR)
        else:
            image = jpeg(image, int(part[4:]))
    return image


def pixels(image):
    return torch.from_numpy(np.asarray(image, dtype=np.uint8).copy()).permute(2, 0, 1)


def normalize(images, device='cuda'):
    return images.to(device=device, dtype=torch.float32, non_blocking=True).div_(127.5).sub_(1.)


def training_views(image, image_id, step, quality):
    if quality:
        image = jpeg(image, quality)
    side = min(image.size)
    output = {'global': [], 'local': [], 'trace': []}
    for kind, size, fractions in (('global', 224, (.7, 1.)), ('local', 96, (.3, .5))):
        for view_index in range(2):
            random_view = data_rng('views', step, image_id, kind, view_index)
            crop_side = min(side, max(1, round(float(random_view.uniform(*fractions)) * side)))
            left = int(random_view.integers(image.width - crop_side + 1))
            top = int(random_view.integers(image.height - crop_side + 1))
            flip = bool(random_view.random() < .5)
            patch = image.crop((left, top, left + crop_side, top + crop_side)).resize((size, size), Image.Resampling.BICUBIC)
            if flip:
                patch = patch.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            output[kind].append(pixels(patch))
            output['trace'].append({'kind': kind, 'view': view_index, 'xy': [left, top], 'source_side': crop_side,
                                    'output_side': size, 'scale': size / crop_side, 'upsampled': crop_side < size,
                                    'interpolations': int(crop_side != size), 'flip': flip})
    return {'global': torch.stack(output['global']), 'local': torch.stack(output['local']),
            'trace': {'image_id': image_id, 'step': step, 'quality': quality, 'new_jpeg_encodings': int(quality != 0),
                      'source_size': list(image.size), 'views': output['trace']}}


class ExposureSampler(Sampler):
    def __init__(self, rows, start_step=0, end_step=TOTAL_STEPS):
        self.rows, self.start_step, self.end_step = rows, start_step, end_step
        self.classes = [[index for index, row in enumerate(rows) if int(row['label']) == label] for label in (0, 1)]
        require([len(indices) for indices in self.classes] == [2800, 2800], 'Expected original fit 2800/class')

    def block_batches(self, block):
        streams, random_classes = [], []
        for label, indices in enumerate(self.classes):
            random_class = data_rng('sampler', block, label)
            streams.append(collections.deque(random_class.permutation(indices).tolist()))
            random_classes.append(random_class)
        for block_step in range(STEPS_PER_BLOCK):
            step = block * STEPS_PER_BLOCK + block_step
            keys = []
            for label in (0, 1):
                chosen = []
                while len(chosen) < 64:
                    if not streams[label]:
                        streams[label].extend(random_classes[label].permutation(self.classes[label]).tolist())
                    index = streams[label].popleft()
                    if index not in chosen:
                        chosen.append(index)
                qualities = data_rng('jpeg', step, label).permutation([0] * 32 + [75] * 16 + [85] * 8 + [95] * 8).tolist()
                keys += [(index, step, int(quality)) for index, quality in zip(chosen, qualities)]
            yield keys

    def __iter__(self):
        for block in range(self.start_step // STEPS_PER_BLOCK, math.ceil(self.end_step / STEPS_PER_BLOCK)):
            for keys in self.block_batches(block):
                if self.start_step <= keys[0][1] < self.end_step:
                    yield keys

    def __len__(self):
        return self.end_step - self.start_step


class TrainingDataset(Dataset):
    def __init__(self, rows):
        require(all(row['split'] == 'train' for row in rows), 'Only fit images may enter training')
        self.rows = rows
        self.cache = collections.OrderedDict()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        index, step, quality = key
        row = self.rows[index]
        image_id = row['image_id']
        if image_id in self.cache:
            image = self.cache.pop(image_id)
        else:
            with Image.open(image_path(row)) as source:
                image = source.convert('RGB')
        self.cache[image_id] = image
        while len(self.cache) > 16:
            self.cache.popitem(last=False)
        output = training_views(image, image_id, step, quality)
        output.update(label=int(row['label']), image_id=image_id)
        return output


def collate_training(items):
    return {'global': torch.stack([item['global'] for item in items]),
            'local': torch.stack([item['local'] for item in items]),
            'labels': torch.tensor([item['label'] for item in items], dtype=torch.float32),
            'ids': [item['image_id'] for item in items], 'traces': [item['trace'] for item in items]}


def positions(width, height, side):
    horizontal, vertical = width - side, height - side
    return list(dict.fromkeys(((horizontal // 2, vertical // 2), (0, 0), (horizontal, 0), (0, vertical), (horizontal, vertical))))


def evaluation_views(image):
    output = {'global': [], 'local': [], 'coordinates': {}}
    for kind, source_side, output_side in (('global', min(image.size), 224), ('local', max(1, round(.4 * min(image.size))), 96)):
        coords = positions(image.width, image.height, source_side)
        output['coordinates'][kind] = {'source_side': source_side, 'positions': coords, 'output_side': output_side,
                                       'upsampled': source_side < output_side, 'interpolations': int(source_side != output_side)}
        for left, top in coords:
            patch = image.crop((left, top, left + source_side, top + source_side)).resize((output_side, output_side), Image.Resampling.BICUBIC)
            output[kind].append(pixels(patch))
        output[kind] = torch.stack(output[kind])
    return output


def ensure_cache(rows, condition='identity', purpose='dev'):
    require(purpose in ('dev', 'test'), 'Invalid evaluation purpose')
    require(all(row.get('split') == purpose for row in rows), 'Evaluation role mismatch')
    identity = {'manifest': file_hash(MANIFEST), 'rows': digest(rows), 'condition': condition, 'protocol': digest(protocol()), 'purpose': purpose}
    folder = STATE / 'cache' / f'{purpose}_{condition}'
    receipt = folder / 'receipt.json'
    if receipt.exists():
        require(load_json(receipt)['identity'] == identity, 'Evaluation cache identity mismatch')
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for row in rows:
        width, height = int(row['width']), int(row['height'])
        if 'down075' in condition:
            width, height = max(1, round(width * .75)), max(1, round(height * .75))
        records.append({'global_count': len(positions(width, height, min(width, height))),
                        'local_count': len(positions(width, height, max(1, round(.4 * min(width, height)))))})
    globals_map = np.lib.format.open_memmap(folder / 'global.npy', mode='w+', dtype=np.uint8, shape=(sum(record['global_count'] for record in records), 3, 224, 224))
    locals_map = np.lib.format.open_memmap(folder / 'local.npy', mode='w+', dtype=np.uint8, shape=(sum(record['local_count'] for record in records), 3, 96, 96))
    global_offset, local_offset = 0, 0
    for row, record in zip(rows, records):
        with Image.open(image_path(row, purpose)) as source:
            changed = external(source.convert('RGB'), condition)
        output = evaluation_views(changed)
        require(len(output['global']) == record['global_count'] and len(output['local']) == record['local_count'], 'Cache geometry mismatch')
        globals_map[global_offset:global_offset + record['global_count']] = output['global'].numpy()
        locals_map[local_offset:local_offset + record['local_count']] = output['local'].numpy()
        record.update(row, condition=condition, global_offset=global_offset, local_offset=local_offset, coordinates=output['coordinates'])
        global_offset += record['global_count']
        local_offset += record['local_count']
    globals_map.flush()
    locals_map.flush()
    del globals_map, locals_map
    save_json(folder / 'items.json', records)
    save_json(receipt, {'identity': identity, 'count': len(rows), 'global_views': global_offset, 'local_views': local_offset,
                         'files': {name: file_hash(folder / name) for name in ('global.npy', 'local.npy', 'items.json')}})
    return folder


class EvaluationDataset(Dataset):
    def __init__(self, folder):
        self.folder, self.records = Path(folder), load_json(Path(folder) / 'items.json')
        self.global_map = self.local_map = None

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        if self.global_map is None:
            self.global_map = np.load(self.folder / 'global.npy', mmap_mode='r')
            self.local_map = np.load(self.folder / 'local.npy', mmap_mode='r')
        record = self.records[index]
        global_start, local_start = record['global_offset'], record['local_offset']
        return {'global': torch.from_numpy(self.global_map[global_start:global_start + record['global_count']].copy()),
                'local': torch.from_numpy(self.local_map[local_start:local_start + record['local_count']].copy()), 'record': record}


def collate_evaluation(items):
    return {'global': torch.cat([item['global'] for item in items]), 'local': torch.cat([item['local'] for item in items]),
            'global_owners': torch.tensor([index for index, item in enumerate(items) for _ in item['global']]),
            'local_owners': torch.tensor([index for index, item in enumerate(items) for _ in item['local']]),
            'global_counts': torch.tensor([len(item['global']) for item in items]),
            'local_counts': torch.tensor([len(item['local']) for item in items]), 'records': [item['record'] for item in items]}


def stable_position_embedding(model, patches):
    batch, height, width, channels = patches.shape
    core_grid = (14, 14)
    if (height, width) == core_grid:
        embedding = model.pos_embed
    else:
        require((height, width) == (6, 6), 'Only declared 224 and 96 inputs are supported')
        with torch.autocast(patches.device.type, enabled=False):
            resized = model.local_position_map.float() @ model.pos_embed[:, 1:].float()
        embedding = torch.cat((model.pos_embed[:, :1].float(), resized), dim=1).to(model.pos_embed.dtype)
    patches = patches.reshape(batch, height * width, channels)
    patches = torch.cat((model.cls_token.expand(batch, -1, -1), patches), dim=1)
    return model.pos_drop(patches + embedding)


def build_model(experiment):
    require(experiment in ORDER, 'Unknown experiment')
    kwargs = {'pretrained': False, 'num_classes': 1, 'drop_path_rate': .1, 'drop_rate': 0.}
    if experiment == 'M0':
        return timm.create_model('mambaout_femto', **kwargs)
    model = timm.create_model('vit_tiny_patch16_224', dynamic_img_size=True, **kwargs)
    basis = torch.eye(196).reshape(196, 1, 14, 14)
    mapping = functional.interpolate(basis, size=(6, 6), mode='bicubic', align_corners=False, antialias=True).reshape(196, 36).T.contiguous()
    model.register_buffer('local_position_map', mapping, persistent=False)
    model._pos_embed = types.MethodType(stable_position_embedding, model)
    return model


def optimizer_for(model):
    decayed, exempt = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        target = exempt if parameter.ndim <= 1 or name.endswith('.bias') or any(token in name for token in ('pos_embed', 'cls_token', 'reg_token')) else decayed
        target.append(parameter)
    return torch.optim.AdamW([{'params': decayed, 'weight_decay': .05}, {'params': exempt, 'weight_decay': 0.}], lr=.0005, betas=(.9, .99), eps=1e-8)


def learning_rate(step):
    if step < 440:
        return .0005 * (step + 1) / 440
    progress = (step - 440) / (TOTAL_STEPS - 440 - 1)
    return .000001 + .5 * (.0005 - .000001) * (1 + math.cos(math.pi * progress))


def contrast_weight(step):
    return .1 * min(1., max(0., (step - 440) / 440))


def encode(model, globals_batch, locals_batch, amp):
    count = len(globals_batch)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
        global_features = model.forward_head(model.forward_features(globals_batch.flatten(0, 1)), pre_logits=True)
        local_features = model.forward_head(model.forward_features(locals_batch.flatten(0, 1)), pre_logits=True)
    return global_features.float().reshape(count, 2, -1), local_features.float().reshape(count, 2, -1)


def positive_indices(labels):
    positives = torch.empty(len(labels), device=labels.device, dtype=torch.long)
    for label in (0, 1):
        indices = torch.where(labels == label)[0]
        require(len(indices) >= 2, 'At least two distinct originals per class are needed')
        positives[indices] = indices.roll(-1)
    return positives


def contrastive(query, bank, labels):
    scores = functional.normalize(query, dim=-1) @ functional.normalize(bank, dim=-1).T
    positives = positive_indices(labels)
    positive_scores = scores[torch.arange(len(labels), device=labels.device), positives, None]
    negative_mask = labels[:, None] != labels[None, :]
    require(len(torch.unique(negative_mask.sum(1))) == 1, 'Contrastive batch must be balanced')
    negatives = scores[negative_mask].reshape(len(labels), -1)
    logits = torch.cat((positive_scores, negatives), dim=1) / .1
    return functional.cross_entropy(logits, torch.zeros(len(labels), dtype=torch.long, device=labels.device))


def objective(model, globals_features, locals_features, labels, experiment, weight):
    classifier = model.get_classifier()
    global_logits = classifier(globals_features).squeeze(-1)
    local_logits = classifier(locals_features).squeeze(-1)
    expected = labels[:, None].expand_as(global_logits)
    bce = .5 * (functional.binary_cross_entropy_with_logits(global_logits, expected) + functional.binary_cross_entropy_with_logits(local_logits, expected))
    global_loss = local_loss = bce.new_zeros(())
    if experiment in ('T1', 'T2'):
        global_loss = .5 * (contrastive(globals_features[:, 0], globals_features[:, 1], labels) + contrastive(globals_features[:, 1], globals_features[:, 0], labels))
    if experiment == 'T2':
        local_loss = torch.stack([contrastive(locals_features[:, local_view], globals_features[:, global_view], labels) for local_view in range(2) for global_view in range(2)]).mean()
    loss = bce + weight * (global_loss + local_loss)
    image_logits = .5 * (global_logits.mean(1) + local_logits.mean(1))
    return loss, {'loss': float(loss.detach()), 'bce': float(bce.detach()), 'global_contrast': float(global_loss.detach()),
                  'local_global_contrast': float(local_loss.detach()), 'train_accuracy': float(((image_logits >= 0) == labels.bool()).float().mean().detach())}


def cached_backward(model, globals_batch, locals_batch, labels, experiment, weight, micro=64, amp=True):
    cached_globals, cached_locals, states = [], [], []
    for start in range(0, len(labels), micro):
        states.append(rng_state())
        with torch.no_grad():
            global_features, local_features = encode(model, globals_batch[start:start + micro], locals_batch[start:start + micro], amp)
        cached_globals.append(global_features)
        cached_locals.append(local_features)
    ending_rng = rng_state()
    global_leaf = torch.cat(cached_globals).detach().requires_grad_()
    local_leaf = torch.cat(cached_locals).detach().requires_grad_()
    loss, values = objective(model, global_leaf, local_leaf, labels, experiment, weight)
    require(bool(torch.isfinite(loss)), 'Nonfinite loss')
    loss.backward()
    for chunk_index, start in enumerate(range(0, len(labels), micro)):
        restore_rng(states[chunk_index])
        global_features, local_features = encode(model, globals_batch[start:start + micro], locals_batch[start:start + micro], amp)
        torch.autograd.backward((global_features, local_features), (global_leaf.grad[start:start + micro], local_leaf.grad[start:start + micro]))
    restore_rng(ending_rng)
    return values


def metrics(rows):
    labels = np.array([int(row['label']) for row in rows])
    logits = np.array([float(row['logit']) for row in rows], dtype=np.float64)
    require(len(rows) > 0 and np.isfinite(logits).all(), 'Invalid prediction rows')
    predictions = logits >= 0
    counts = {label: int(np.sum(labels == label)) for label in (0, 1)}
    recalls = {label: float(np.mean(predictions[labels == label] == bool(label))) if counts[label] else None for label in (0, 1)}
    auc = None
    if all(counts.values()):
        ranks = rankdata(logits)
        auc = float((ranks[labels == 1].sum() - counts[1] * (counts[1] + 1) / 2) / (counts[0] * counts[1]))
    return {'n': len(rows), 'real_n': counts[0], 'fake_n': counts[1], 'accuracy': float(np.mean(predictions == labels)),
            'balanced_accuracy': float(np.mean(list(recalls.values()))) if all(counts.values()) else None,
            'bce': float(np.mean(np.logaddexp(0, logits) - labels * logits)), 'auc': auc,
            'real_recall': recalls[0], 'fake_recall': recalls[1]}


def grouped_metrics(rows):
    annotations = {row['image_id']: row['category'] for row in read_csv(ROOT / 'research/debias_v5/content/annotations.csv')}
    groups = collections.defaultdict(list)
    for row in rows:
        width, height = int(row['width']), int(row['height'])
        export = f'AI_{width}x{height}' if int(row['label']) == 1 else f'real_longedge_{next((str(limit) for limit in (384, 512, 768) if max(width, height) <= limit), "over768")}'
        groups[f'export:{export}'].append(row)
        groups[f'content:{annotations.get(row["image_id"], "unknown")}'].append(row)
        groups[f'geometry:{"square" if width == height else "nonsquare"}'].append(row)
        groups[f'small:{min(width, height) < 128}'].append(row)
    return {name: metrics(group) for name, group in sorted(groups.items())}

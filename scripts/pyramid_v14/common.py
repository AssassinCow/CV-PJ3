import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import threading
import time
from datetime import datetime
from zoneinfo import ZoneInfo

os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import numpy as np
from PIL import Image
from scipy.special import expit
import torch
from torch.utils.data import DataLoader, Dataset

import transfer_v13_common as old
from exploration_v6_models import normalized
from pyramid_v14.atomic_io import read_text, replace_file, temporary_path, write_text
from src.data import sample_rng, to_tensor


ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / 'research/pyramid_v14_20261201'
PLAN = ROOT / '实验规划/PJ3_v14_处理历史与多尺度色度_具体实验方案_20261201.md'
CORE = ('H1', 'P0', 'P1', 'C1')
CONDITIONS = old.CONDITIONS[1:]
BOUNDARIES = ('JPEG80', 'resize0625_actual', 'resize0625_restore', 'resize0625_JPEG80_actual',
              'JPEG80_resize0625_actual', 'resize0625_JPEG80_restore', 'JPEG80_resize0625_restore', 'resize_half_restore')
PANEL_BLOCKS = (5, 10, 20, 30, 35, 40)
require = old.require
metrics = old.metrics
numeric = old.numeric
bridge = old.bridge
_state_lock = threading.RLock()


def timestamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(read_text(path))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _state_lock:
        write_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def freeze(path, value):
    path = Path(path)
    if path.exists():
        require(load(path) == value, 'Frozen record differs: ' + str(path))
    else:
        save(path, value)


def read_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def table(path, rows):
    require(bool(rows), 'Cannot save empty CSV: ' + str(path))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = temporary_path(path)
    with temporary.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    replace_file(temporary, path)


def event(name, **values):
    record = {'event': name, 'at': timestamp(), 'pid': os.getpid(), **values}
    STATE.mkdir(parents=True, exist_ok=True)
    with _state_lock, (STATE / 'events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)


def status(phase, **values):
    save(STATE / 'status.json', {'phase': phase, 'at': timestamp(), 'pid': os.getpid(), **values})


def setup():
    bridge.current.setup()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')


def role(name):
    return read_rows(STATE / 'roles' / (name + '.csv'))


def run_path(variant):
    return STATE / 'models' / variant


def recipe(variant):
    if variant.startswith('T_'):
        return variant[2:]
    if variant.startswith('DEP_'):
        return variant[4:]
    return variant


def fit_role(variant):
    if variant == 'T_H1':
        return 'fit5946'
    if variant.startswith('T_'):
        return 'fit5146'
    return 'fit6800' if recipe(variant) == 'H1' or variant.startswith('DEP_') else 'fit6000'


def select_role(variant):
    return 'dev1200' if recipe(variant) == 'H1' else 'select600'


def panel_role(variant):
    if variant == 'T_H1':
        return 'target_panel256'
    return 'old_panel256' if recipe(variant) == 'H1' else 'select_panel256'


def configuration(variant):
    config = {'variant': variant, 'recipe': recipe(variant), 'seed': 17, 'fit_role': fit_role(variant),
            'select_role': select_role(variant), 'panel_role': panel_role(variant),
            'updates': 7000, 'updates_per_block': 175, 'blocks': 40, 'batch_size': 32,
            'microbatch': 8, 'learning_rate': 3e-4, 'minimum_learning_rate': 1e-6, 'weight_decay': 1e-4,
            'warmup_updates': 875, 'cosine_horizon': 26250, 'quarter_LR_step': 5250,
            'gradient_clip': 10, 'EMA_start': 875, 'EMA_beta': 2 ** (-1 / 175),
            'threshold': .5, 'amp_dtype': 'bfloat16', 'front_and_evaluation_dtype': 'float32',
            'TF32': False, 'pretrained': False, 'test_training': False, 'test_each_block': False,
            'JPEG_per_class': {'raw': 6, 'JPEG95': 2, 'JPEG75': 8},
            'dataset_revision': '815319ff253dce73b08e4e7c19f5e857127bf0df',
            'contract_sha256': digest(STATE / 'contract.json')}
    protocol = STATE / 'raw_only_protocol.json'
    if protocol.exists():
        config.update(EMA_enabled=False, EMA_start=None, EMA_beta=None, raw_only_protocol_sha256=digest(protocol))
    return config


def weight_kinds():
    return ('raw',) if (STATE / 'raw_only_protocol.json').exists() else ('raw', 'ema')


def rate_for(step):
    config = {'learning_rate': 3e-4, 'minimum_learning_rate': 1e-6}
    return bridge.legacy.learning_rate(config, step, 26250, 875) * (.25 if step >= 5250 else 1)


def sampler(rows, variant):
    return old.Sampler(rows, 'R1' if recipe(variant) == 'H1' else 'P0')


def transform(image, size, condition, flipped, intermediate=True):
    if size != 512:
        image = image.resize((size, size), Image.Resampling.BICUBIC)
    if intermediate and condition != 'raw':
        image = old.shared.jpeg(image, int(condition[4:]))
    if size != 512:
        image = image.resize((512, 512), Image.Resampling.BICUBIC)
    if not intermediate and condition != 'raw':
        image = old.shared.jpeg(image, int(condition[4:]))
    return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flipped else image


class TrainingImages(old.shared.TrainingImages):
    def __init__(self, rows, variant):
        super().__init__(rows)
        self.variant = variant

    def __getitem__(self, key):
        index, cycle, position, original, size, reference = key
        image = self._image(index)
        require(image.size == (512, 512) and image.mode == 'RGB', 'Expected native RGB512')
        condition = bridge.effective_condition('J0', original)
        flipped = bool(sample_rng(17, cycle, index, 11).random() < .5)
        image = transform(image, size, condition, flipped, intermediate=True)
        row = self.rows[index]
        return {'images': to_tensor(image), 'label': int(row['label']), 'image_id': row['image_id'],
                'condition': condition, 'original': original, 'scale': size, 'flipped': flipped,
                'resize_count': 2 if size != 512 else 0, 'jpeg_count': int(condition != 'raw'),
                'data_cycle': cycle + 1, 'data_position': position + 1,
                'historical_group': old.historical_group(row)}


class EvaluationImages(Dataset):
    def __init__(self, rows, condition='raw'):
        self.rows = rows
        self.condition = condition
        self.array = None
        self.indices = {row['image_id']: index for index, row in enumerate(load(bridge.current.STATE / 'train_metadata.json')['records'])}
        require(all(row['image_id'] in self.indices for row in rows), 'Unknown labeled inference ID')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if self.array is None:
            self.array = np.load(bridge.current.CACHE, mmap_mode='r')
        row = self.rows[index]
        image = Image.fromarray(np.array(self.array[self.indices[row['image_id']]], copy=True))
        image = old.process(image, self.condition)
        return {'images': to_tensor(image), 'label': int(row['label']), 'image_id': row['image_id'], 'condition': self.condition}


class TestImages(Dataset):
    def __init__(self):
        self.rows = read_rows(bridge.current.STATE / 'test_manifest.csv')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = (bridge.current.DATA / row['image_path']).resolve()
        require(path.is_relative_to((bridge.current.DATA / 'dataset/test').resolve()), 'Test path escapes root')
        with Image.open(path) as source:
            image = source.convert('RGB')
        require(image.size == (512, 512), 'Unexpected test geometry')
        return {'images': to_tensor(image), 'label': -1, 'image_id': row['image_id'], 'condition': 'raw'}


def collate(items):
    result = {name: [item[name] for item in items] for name in items[0]}
    result['labels'] = torch.tensor(result.pop('label'), dtype=torch.float32)
    result['image_ids'] = result.pop('image_id')
    return result


def loader(dataset, sampling=None, batch_size=8):
    options = {'num_workers': 1, 'persistent_workers': True, 'prefetch_factor': 1, 'pin_memory': True,
               'generator': torch.Generator().manual_seed(10017), 'collate_fn': collate}
    if sampling is not None:
        return DataLoader(dataset, batch_sampler=sampling, **options)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, **options)


def forward(model, images):
    return (model(normalized(images)) if getattr(model, 'v14_recipe', None) == 'H1' else model(images)).flatten()


def predict(model, batches, phase=None, variant=None):
    model.eval()
    output = []
    with bridge.inference_settings(), torch.inference_mode():
        for batch_index, batch in enumerate(batches):
            images = torch.stack(batch['images']).cuda(non_blocking=True)
            if hasattr(model, 'context'):
                model.context(batch['image_ids'])
            logits = forward(model, images).float().cpu().tolist()
            require(all(math.isfinite(value) for value in logits), 'Nonfinite inference')
            for index, value in enumerate(logits):
                output.append({'image_id': batch['image_ids'][index], 'label': int(batch['labels'][index]),
                               'condition': batch['condition'][index], 'logit': value,
                               'probability': float(expit(value)), 'prediction': int(value >= 0)})
            if phase and batch_index % 20 == 0:
                status(phase, variant=variant, inference_batch=batch_index + 1)
    return output


def group_metrics(rows, mapping):
    output = []
    for label in (0, 1):
        groups = sorted({old.historical_group(row) for row in mapping.values() if int(row['label']) == label})
        for group in groups:
            selected = [row for row in rows if int(row['label']) == label and old.historical_group(mapping[row['image_id']]) == group]
            if selected:
                output.append({'label': label, 'historical_group': group, **metrics(selected)})
    return output


def source_hashes():
    files = sorted((ROOT / 'scripts/pyramid_v14').glob('*.py')) + [PLAN]
    files += sorted((STATE / 'roles').glob('*.csv'))
    files += [STATE / 'scales.json']
    prior = load(old.STATE / 'contract.json')['source_hashes']
    for name, expected in prior.items():
        require(digest(ROOT / name) == expected, 'Frozen historical dependency changed: ' + name)
    return {**prior, **{str(path.relative_to(ROOT)): digest(path) for path in files}}


def verify_contract():
    contract_path = STATE / 'contract.json'
    expected = dict(load(contract_path)['source_hashes'])
    repair_path = STATE / 'runtime_repair.json'
    if repair_path.exists():
        repair = load(repair_path)
        require(repair['base_contract_sha256'] == digest(contract_path), 'Repair base contract differs')
        require(repair['training_math_or_config_changes'] is False, 'Repair changes experiment protocol')
        for name, hashes in repair['changed_sources'].items():
            require(expected.get(name) == hashes['before'], 'Repair source parent differs: ' + name)
            expected[name] = hashes['after']
    protocol_path = STATE / 'raw_only_protocol.json'
    if protocol_path.exists():
        protocol = load(protocol_path)
        require(protocol['base_contract_sha256'] == digest(contract_path), 'Raw-only base contract differs')
        require(protocol['runtime_repair_sha256'] == digest(repair_path), 'Raw-only repair parent differs')
        require(protocol['EMA_enabled'] is False, 'Invalid raw-only protocol')
        for name, hashes in protocol['changed_sources'].items():
            require(expected.get(name) == hashes['before'], 'Raw-only source parent differs: ' + name)
            expected[name] = hashes['after']
    require(expected == source_hashes(), 'V14 source, roles or scales changed')


def save_checkpoint(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_path(path)
    torch.save(payload, temporary)
    replace_file(temporary, path)


def monitor(stop):
    while not stop.wait(1200):
        snapshot = load(STATE / 'status.json') if (STATE / 'status.json').exists() else {}
        snapshot.update(monitor_at=timestamp(), monitor_seconds=1200)
        save(STATE / 'monitor_latest.json', snapshot)
        with (STATE / 'monitor_20min.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(snapshot, ensure_ascii=False) + '\n')
        event('monitor_20min', snapshot=snapshot)

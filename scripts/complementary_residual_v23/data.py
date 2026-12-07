from collections import Counter
import hashlib
import shutil

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from src.data import to_tensor
from history_control_v22 import data as archived
from complementary_residual_v23 import common as shared


Sampler = archived.Sampler
collate = archived.collate
loader = archived.loader


class TrainingImages(archived.TrainingImages):
    def __init__(self, members, recipe='M', seed=17):
        if any(row['split'] != 'train' for row in members):
            shared.require(len(members) == 8000 and {row['image_id'] for row in members}
                           == {row['image_id'] for row in shared.role('fit8000')}, 'Unexpected development images in training')
            members = [{**row, 'split': 'train'} for row in members]
        super().__init__(members, recipe, seed)


def prepare_roles():
    source = shared.ROOT / shared.load(shared.QUEUE)['data']['roles_source']
    members = {}
    for name in ('fit6800', 'select600', 'cal600', 'dev1200', 'test1000'):
        original = source / (name + '.csv')
        target = shared.STATE / 'roles' / original.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            shared.require(shared.digest(original) == shared.digest(target), 'V23 role changed: ' + name)
        else:
            shutil.copyfile(original, target)
        members[name] = shared.read_rows(target)
    identities = {name: {row['image_id'] for row in rows} for name, rows in members.items()}
    for name, rows in members.items():
        shared.require(len(identities[name]) == len(rows), 'Duplicate ID: ' + name)
        if name != 'test1000':
            counts = Counter(int(row['label']) for row in rows)
            shared.require([counts[0], counts[1]] == shared.load(shared.QUEUE)['data']['role_counts'][name],
                           'Wrong class counts: ' + name)
    shared.require(identities['select600'].isdisjoint(identities['cal600']), 'select/cal overlap')
    shared.require(identities['select600'] | identities['cal600'] == identities['dev1200'], 'dev union differs')
    shared.require(identities['fit6800'].isdisjoint(identities['dev1200']), 'fit/dev overlap')
    full = sorted(members['fit6800'] + members['dev1200'], key=lambda row: row['image_id'])
    shared.require(len(full) == 8000 and Counter(int(row['label']) for row in full) == {0: 4000, 1: 4000},
                   'Full role is not balanced8000')
    shared.require({row['image_id'] for row in full}.isdisjoint(identities['test1000']), 'Train/test overlap')
    for first, second in (('fit6800', 'dev1200'), ('select600', 'cal600')):
        shared.require({row['group_id'] for row in members[first]}.isdisjoint({row['group_id'] for row in members[second]}),
                       'Group leakage: ' + first + '/' + second)
    official = shared.read_rows(shared.previous.legacy.old.base.bridge.current.MANIFEST)
    labels_path = shared.ROOT / 'data/versions/ai_detection_20261125/train_labels.csv'
    official_labels = {row['image_id']: int(row['label']) for row in shared.read_rows(labels_path)}
    official_train = {row['image_id']: row for row in official if row['image_id'] in official_labels}
    shared.require(len(official_labels) == 8000 and set(official_train) == set(official_labels),
                   'Official training labels and metadata differ')
    shared.require(set(official_train) == {row['image_id'] for row in full}, 'Full role differs from official training manifest')
    for row in full:
        reference = official_train[row['image_id']]
        shared.require(int(row['label']) == int(reference['label']) == official_labels[row['image_id']], 'Official label mismatch')
        for field in ('file_sha256', 'pixel_sha256'):
            if field in reference:
                shared.require(row[field] == reference[field], 'Official digest metadata mismatch')
    target = shared.STATE / 'roles/fit8000.csv'
    if target.exists():
        shared.require(shared.read_rows(target) == full, 'Full role ordering changed')
    else:
        shared.table(target, full)
    cached = TrainingImages(full, 'M', 17)
    shared.require(len(cached.cache_indices) == 8000 and len(set(cached.cache_indices)) == 8000,
                   'Native cache ID mapping incomplete')
    native = np.load(shared.previous.legacy.old.base.bridge.current.CACHE, mmap_mode='r')
    shared.require(native.shape == (8000, 512, 512, 3) and min(cached.cache_indices) == 0
                   and max(cached.cache_indices) == 7999, 'Native cache shape or index range differs')
    counts = Counter(row['historical_size'] for row in members['select600'] if int(row['label']) == 1)
    shared.freeze(shared.STATE / 'checks/data_roles.json', {'passed': True, 'fit8000': 8000,
                  'train_test_ID_disjoint': True, 'development_group_disjoint': True,
                  'official_manifest': str(shared.previous.legacy.old.base.bridge.current.MANIFEST),
                  'official_train_labels_SHA256': shared.digest(labels_path),
                  'full8000_runtime_split_relabel_preserves_source_role_files': True,
                  'select_AI_historical_counts': dict(counts), 'full8000_has_no_holdout_validation': True})


def panel_path(role, condition):
    if role == 'test1000':
        shared.require((shared.STATE / 'decisions/final_before_test.json').exists(), 'V23 test read before freeze')
    if role == 'cal600':
        shared.require((shared.STATE / 'decisions/confirmation_complete.json').exists(), 'V23 delayed review read too early')
    old = archived.cache_path(role, condition)
    if old.exists() and old.with_suffix('.json').exists():
        receipt = shared.load(old.with_suffix('.json'))
        shared.require(receipt['source_sha256'] == shared.digest(archived.__file__), 'Frozen panel source differs')
        shared.require(receipt['images'] == len(shared.role(role)) and receipt['bytes'] == old.stat().st_size,
                       'Frozen panel cache identity differs')
        shared.require(shared.previous.identity_hash(shared.role(role)) == shared.previous.identity_hash(shared.previous.role(role)),
                       'Frozen cache role ordering differs')
        return old
    path = shared.STATE / 'cache' / role / (condition + '.npy')
    if path.exists() and path.with_suffix('.json').exists():
        shared.require(shared.load(path.with_suffix('.json'))['bytes'] == path.stat().st_size, 'V23 cache incomplete')
        return path
    members = shared.role(role)
    path.parent.mkdir(parents=True, exist_ok=True)
    output = np.lib.format.open_memmap(path, mode='w+', dtype=np.uint8, shape=(len(members), 512, 512, 3))
    if role == 'test1000':
        native = shared.previous.legacy.TestImages()
        shared.require([row['image_id'] for row in native.rows] == [row['image_id'] for row in members], 'Test IDs changed')
    else:
        native = shared.previous.legacy.EvaluationImages(members, 'A_raw')
        native.array = np.load(shared.previous.legacy.old.base.bridge.current.CACHE, mmap_mode='r')
    pixel_hash = hashlib.sha256()
    for position, row in enumerate(members):
        if role == 'test1000':
            pixels = native[position]['images'].permute(1, 2, 0).mul(255).round().byte().numpy()
        else:
            pixels = native.array[native.indices[row['image_id']]]
        image = archived.process(Image.fromarray(np.array(pixels, copy=True)), condition, row['image_id'])
        output[position] = np.asarray(image)
        pixel_hash.update(image.tobytes())
    output.flush()
    del output
    shared.save(path.with_suffix('.json'), {'bytes': path.stat().st_size, 'images': len(members),
                'condition': condition, 'pixel_sha256': pixel_hash.hexdigest(), 'source_sha256': shared.digest(archived.__file__)})
    return path


class CachedImages(Dataset):
    def __init__(self, role, condition):
        self.rows = shared.role(role)
        self.condition = condition
        self.path = panel_path(role, condition)
        self.array = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if self.array is None:
            self.array = np.load(self.path, mmap_mode='r')
        row = self.rows[index]
        return {'images': to_tensor(Image.fromarray(np.array(self.array[index], copy=True))),
                'label': int(row['label']), 'image_id': row['image_id'], 'condition': self.condition}

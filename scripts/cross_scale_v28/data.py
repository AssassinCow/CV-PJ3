"""Original M training stream; locally owned fixed development caches."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader

from scripts.cross_scale_v28 import common as c


def role(name):
    if name == 'scale128':
        return c.rows(c.ROOT/'research/representation_v18_20261204/roles/scale128.csv')
    c.require(name in ('fit6800', 'select600', 'cal600', 'test1000'), 'Unknown role')
    return c.rows(c.ROLES/(name+'.csv'))


def collate(items):
    # Original convention: tensors remain a list and are stacked per microbatch.
    out = {name: [r[name] for r in items] for name in items[0]}
    out['labels'] = torch.tensor(out.pop('label'), dtype=torch.float32)
    out['image_ids'] = out.pop('image_id')
    return out


def loader(dataset, sampler=None, batch_size=8, workers=0):
    kw = {'num_workers': workers, 'pin_memory': True, 'collate_fn': collate,
          'generator': torch.Generator().manual_seed(10017)}
    if workers:
        kw.update(persistent_workers=True, prefetch_factor=2)
    if sampler is not None:
        return DataLoader(dataset, batch_sampler=sampler, **kw)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, **kw)


def training_loader(config):
    old, _, _, _ = c.legacy()
    members = role('fit6800')
    sampling = old.Sampler(members, 'F_S')
    # Frozen V16 helpers use the exact original B1 ticket transformations.
    return sampling, loader(old.TrainingImages(members, 'F_S'), sampler=sampling, workers=config['workers'])


def panel_path(name, condition):
    c.require(name in ('select600', 'cal600', 'scale128'), 'Only labeled development panels')
    if name == 'cal600':
        c.require((c.RUN/'decisions/finalists_before_cal.json').exists(), 'cal before candidate freeze')
    members = role(name)
    identity = hashlib.sha256(json.dumps([(r['image_id'], int(r['label'])) for r in members]).encode()).hexdigest()
    source_file = ('scripts/robust_single_v19/data.py' if condition.startswith('Dscale_')
                   else 'scripts/history_control_v22/data.py')
    source = c.sha(c.ROOT/source_file)
    path = c.STATE/'cache'/source[:12]/identity[:12]/(condition+'.npy')
    receipt = path.with_suffix('.json')
    if receipt.exists():
        saved = c.load(receipt)
        c.require(saved['condition'] == condition and saved['role'] == name and saved['source_sha256'] == source,
                  'Panel identity changed')
        c.require(path.stat().st_size == saved['bytes'] and saved['images'] == len(members), 'Panel incomplete')
        return path
    _, _, process, io = c.legacy()
    if condition.startswith('Dscale_'):
        from robust_single_v19.data import process
    archived = io.ARCHIVE/identity[:12]/(condition+'.npy')
    if archived.exists() and archived.with_suffix('.json').exists():
        saved = c.load(archived.with_suffix('.json'))
        c.require(saved['role'] == name and saved['condition'] == condition and saved['source_sha256'] == source,
                  'Archived panel identity changed')
        c.require(archived.stat().st_size == saved['bytes'] and saved['images'] == len(members), 'Archived panel incomplete')
        return archived
    # Future authorized execution writes only this run's cache, never an old study.
    mapping = {r['image_id']: i for i, r in enumerate(c.load(c.ROOT/'research/competition_update_20261125/train_metadata.json')['records'])}
    native = np.load(c.NATIVE, mmap_mode='r')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.building.npy')
    array = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.uint8, shape=(len(members), 512, 512, 3))
    digest = hashlib.sha256()
    for i, row in enumerate(members):
        pixels = np.asarray(process(Image.fromarray(np.array(native[mapping[row['image_id']]], copy=True)),
                                    condition, row['image_id']), dtype=np.uint8)
        c.require(pixels.shape == (512, 512, 3), 'Unexpected panel shape')
        array[i] = pixels
        digest.update(pixels.tobytes())
    array.flush()
    del array
    temporary.replace(path)
    c.save(receipt, {'role': name, 'condition': condition, 'images': len(members), 'bytes': path.stat().st_size,
                     'source_sha256': source, 'pixel_sha256': digest.hexdigest()})
    return path


class Development(Dataset):
    def __init__(self, name, condition):
        self.rows = role(name)
        self.path = panel_path(name, condition)
        self.array = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.array is None:
            self.array = np.load(self.path, mmap_mode='r')
        row = self.rows[i]
        pixels = np.array(self.array[i], copy=True)
        return {'images': torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255),
                'label': int(row['label']), 'image_id': row['image_id']}


class TestImages(Dataset):
    def __init__(self):
        c.require((c.RUN/'decisions/final_before_test.json').exists(), 'Test before freeze')
        self.rows = c.rows(c.ROOT/'research/competition_update_20261125/test_manifest.csv')
        c.require([r['image_id'] for r in self.rows] == [r['image_id'] for r in role('test1000')], 'Test order differs')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        base = c.ROOT/'data/versions/ai_detection_20261125'
        path = (base/row['image_path']).resolve()
        c.require(path.is_relative_to((base/'dataset/test').resolve()), 'Test path escaped')
        with Image.open(path) as im:
            pixels = np.array(im.convert('RGB'), copy=True)
        c.require(pixels.shape == (512, 512, 3), 'Test shape changed')
        return {'images': torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255),
                'label': -1, 'image_id': row['image_id']}

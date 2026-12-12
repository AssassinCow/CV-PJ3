"""Same M tickets, optionally followed by paired integer shifts, without interpolation."""
import hashlib
import numpy as np
import torch
from torch.utils.data import Dataset

from scripts.cross_scale_v28 import data as original
from scripts.phase_sampling_v30 import common as c

role, loader = original.role, original.loader


class Tickets:
    def __init__(self, variant):
        old, _, _, _ = c.legacy()
        self.original = old.Sampler(role('fit6800'), 'F_S')
        self.variant = variant

    @property
    def epoch(self):
        return self.original.epoch

    @epoch.setter
    def epoch(self, value):
        self.original.epoch = value

    def __len__(self):
        return len(self.original)

    def __iter__(self):
        for batch_index, batch in enumerate(self.original):
            output = []
            for position, key in enumerate(batch):
                digest = hashlib.sha256(f'V30|17|{self.epoch}|{batch_index}|{position%16}'.encode()).digest()
                phase = digest[0] % 4 if self.variant == 'SHIFT' else 0
                output.append((*key, phase//2, phase%2))
            yield output


class TrainingImages(Dataset):
    def __init__(self):
        old, _, _, _ = c.legacy()
        self.original = old.TrainingImages(role('fit6800'), 'F_S')

    def __len__(self):
        return len(self.original)

    def __getitem__(self, key):
        result = self.original[key[:8]]
        result['phase_dy'], result['phase_dx'] = key[-2:]
        if key[-2:] != (0, 0):
            result['images'] = torch.roll(result['images'], key[-2:], (-2, -1))
        return result


def training_loader(config, variant):
    sampler = Tickets(variant)
    return sampler, loader(TrainingImages(), sampler=sampler, workers=config['workers'])


class Development(Dataset):
    def __init__(self, name, condition):
        if name == 'cal600':
            c.require((c.RUN/'decisions/final_before_cal.json').exists(), 'cal before freeze')
        self.rows = role(name)
        self.path = c.load(c.STATE/'panels.json')[name+'|'+condition]
        self.array = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if self.array is None:
            self.array = np.load(self.path, mmap_mode='r')
        row = self.rows[index]
        pixels = np.array(self.array[index], copy=True)
        return {'images': torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255),
                'label': int(row['label']), 'image_id': row['image_id']}

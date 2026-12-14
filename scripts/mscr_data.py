"""Frozen F_S/B1 sampling on the original training PNGs, without the archived cache."""
import csv
import io
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from src.data import sample_rng, to_tensor

ROOT = Path(__file__).resolve().parents[1]
ROLES = ROOT / 'research/complementary_residual_v23_20261207/roles'
SPLITS = {'fit6800': 6800, 'select600': 600, 'cal600': 600}
# Match history_control_v1.QUOTA after processing_bridge_v2's J0 mapping.
QUALITY = np.array([0, 0, 95, 75, 0, 75, 75, 75] * 2)


class Ticket(NamedTuple):
    index: int
    quality: int
    chain: str
    size: int
    kernel: str
    flip: bool


def read_roles():
    roles, seen = {}, set()
    for name, count in SPLITS.items():
        with (ROLES / (name + '.csv')).open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        labels = [r['label'] for r in rows]
        if len(rows) != count or any(labels.count(y) != count // 2 for y in ('0', '1')):
            raise ValueError('Invalid split: ' + name)
        for row in rows:
            key = row['image_id']
            if key in seen or not key.startswith('train_') or key != Path(key).name:
                raise ValueError('Invalid or overlapping training ID: ' + key)
            seen.add(key)
        roles[name] = rows
    return roles


class BalancedBatches:
    """One zero-based block of 175 updates. Cycles continue across blocks."""
    def __init__(self, rows, seed=17):
        self.indices = [np.array([i for i, r in enumerate(rows) if int(r['label']) == y])
                        for y in (0, 1)]
        if [len(group) for group in self.indices] != [3400, 3400]:
            raise ValueError('Expected the fixed fit6800 split')
        self.seed, self.block = seed, 0

    def __len__(self):
        return 175

    def __iter__(self):
        cycle_steps = math.ceil(len(self.indices[0]) / 16)
        current = None
        for offset in range(len(self)):
            cycle, pos = divmod(self.block * len(self) + offset, cycle_steps)
            if cycle != current:
                rng = sample_rng(self.seed, cycle, 0, 101)
                orders = [rng.permutation(group) for group in self.indices]
                current = cycle
            groups = []
            for label, order in enumerate(orders):
                indices = order.take(range(pos * 16, pos * 16 + 16), mode='wrap')
                q = QUALITY[sample_rng(self.seed, cycle, pos, 9200 + label).permutation(16)]
                encoded = sample_rng(self.seed, cycle, pos, 15020 + label).permutation(np.flatnonzero(q))
                chains = ['raw'] * 16
                for j, slot in enumerate(encoded):
                    chains[slot] = 'direct' if j < 4 else 'pre' if j < 7 else 'mid'
                group = []
                for idx, quality, chain in zip(indices.tolist(), q.tolist(), chains):
                    rng = sample_rng(self.seed, cycle, idx, 15030)
                    size = round(512 * float(rng.uniform(.70, .95))) if chain in ('pre', 'mid') else 512
                    kernel = 'bicubic' if rng.random() < .5 else 'bilinear'
                    flip = bool(sample_rng(self.seed, cycle, idx, 11).random() < .5)
                    group.append(Ticket(idx, quality, chain, size, kernel, flip))
                groups.append(group)
            yield [item for pair in zip(*groups) for item in pair]


def jpeg(image, quality):
    with io.BytesIO() as buf:
        image.save(buf, format='JPEG', quality=quality, subsampling=2, optimize=False, progressive=False)
        buf.seek(0)
        with Image.open(buf) as decoded:
            return decoded.convert('RGB')


class Images(Dataset):
    def __init__(self, root, rows):
        self.rows = rows
        folder = (root / 'dataset/train').resolve()
        self.paths = [(folder / r['image_id']).resolve() for r in rows]
        for p in self.paths:
            if p.parent != folder or not p.is_file():
                raise FileNotFoundError(p)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        # Only the fitting sampler sends tickets. Evaluation reads native images.
        t = key if isinstance(key, Ticket) else Ticket(key, 0, 'raw', 512, 'bilinear', False)
        with Image.open(self.paths[t.index]) as source:
            if source.mode != 'RGB' or source.size != (512, 512):
                raise ValueError('Expected 512x512 RGB: ' + str(self.paths[t.index]))
            image = source.copy()
        if t.chain in ('direct', 'pre'):
            image = jpeg(image, t.quality)
        if t.chain in ('pre', 'mid'):
            kernel = Image.Resampling[t.kernel.upper()]
            image = image.resize((t.size, t.size), kernel)
            if t.chain == 'mid':
                image = jpeg(image, t.quality)
            image = image.resize((512, 512), kernel)
        if t.flip:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        return to_tensor(image), int(self.rows[t.index]['label'])

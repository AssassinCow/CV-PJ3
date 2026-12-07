import hashlib
import time
from collections import OrderedDict

import torch
from torch.utils.data import DataLoader


PANEL_LOADERS = OrderedDict()


def loader(dataset, sampling=None, batch_size=8):
    from history_v17 import common as shared
    options = {'num_workers': 2, 'persistent_workers': True, 'prefetch_factor': 2, 'pin_memory': True,
               'generator': torch.Generator().manual_seed(10017), 'collate_fn': shared.collate}
    if sampling is not None:
        return DataLoader(dataset, batch_sampler=sampling, **options)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, **options)


def panel_predict(model, members, conditions, context):
    from history_v17 import common as shared
    identities = hashlib.sha256('|'.join(row['image_id'] for row in members).encode()).hexdigest()
    key = (identities, tuple(conditions))
    if key not in PANEL_LOADERS:
        while len(PANEL_LOADERS) >= 2:
            PANEL_LOADERS.popitem(last=False)
        PANEL_LOADERS[key] = loader(shared.PanelImages(members, conditions))
    PANEL_LOADERS.move_to_end(key)
    started = time.perf_counter()
    rows = shared.predict(model, PANEL_LOADERS[key], context)
    shared.save(shared.STATE / 'throughput/latest_panel.json', {'at': shared.timestamp(), 'conditions': list(conditions),
                'images': len(rows), 'seconds': time.perf_counter() - started, 'workers': 2})
    return rows


def clear():
    PANEL_LOADERS.clear()

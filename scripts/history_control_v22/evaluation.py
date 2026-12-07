import time

import numpy as np
from scipy.special import expit
import torch

from history_control_v22 import common as shared
from history_control_v22.data import CachedImages, loader
from history_control_v22.models import forward


LOADERS = {}


def predict(model, role='select600', conditions=('P0_RAW',), branch='native', batch_size=8):
    model.eval()
    output = []
    with shared.legacy.old.base.bridge.inference_settings(), torch.inference_mode():
        for condition in conditions:
            key = (role, condition, batch_size)
            if key not in LOADERS:
                LOADERS[key] = loader(CachedImages(role, condition), batch_size=batch_size, workers=0)
            started = time.perf_counter()
            for batch_index, batch in enumerate(LOADERS[key]):
                images = torch.stack(batch['images']).cuda(non_blocking=True)
                scores = forward(model, images, branch).float().cpu().tolist()
                shared.require(np.isfinite(scores).all(), 'Nonfinite FP32 evaluation')
                output.extend({'image_id': identity, 'label': int(label), 'condition': condition, 'logit': score,
                               'probability': float(expit(score)), 'prediction': int(score >= 0)}
                              for identity, label, score in zip(batch['image_ids'], batch['labels'], scores))
                if batch_index % 30 == 0:
                    shared.status('evaluation', role=role, condition=condition, batch=batch_index + 1,
                                  total_batches=len(LOADERS[key]), branch=branch)
            shared.event('condition_evaluated', role=role, condition=condition, images=len(shared.role(role)),
                         seconds=time.perf_counter() - started)
    return output


def evaluate_saved(model, folder, block, role='select600', conditions=None, branch='native', batch_size=8):
    destination = folder / 'predictions' / role / ('block%03d.csv' % block)
    existing = shared.numeric(shared.read_rows(destination)) if destination.exists() else []
    present = {row['condition'] for row in existing}
    missing = [condition for condition in conditions or shared.ALL if condition not in present]
    if missing:
        existing.extend(predict(model, role, missing, branch, batch_size))
        shared.table(destination, existing)
    require_counts = {condition: sum(row['condition'] == condition for row in existing) for condition in set(row['condition'] for row in existing)}
    shared.require(all(count == len(shared.role(role)) for count in require_counts.values()), 'Evaluation count mismatch')
    return shared.condition_metrics(existing) if role != 'test1000' else {}


def stability(folder, role='select600', prefix=None):
    matrices, identities = [], None
    for block in range(35, 41):
        selected = folder
        path = selected / 'predictions' / role / ('block%03d.csv' % block)
        if not path.exists() and prefix is not None and block == 35:
            path = prefix / 'predictions' / role / 'block035.csv'
        rows = shared.numeric(shared.read_rows(path))
        rows = [row for row in rows if row['condition'] == 'P0_RAW']
        ids = [row['image_id'] for row in rows]
        if identities is None:
            identities = ids
        shared.require(identities == ids, 'Stability row alignment changed')
        matrices.append([row['logit'] for row in rows])
    values = np.array(matrices)
    changes = np.diff(values >= 0, axis=0) != 0
    differences = np.abs(np.diff(values, axis=0))
    from scipy.stats import spearmanr
    return {'flip_events': int(changes.sum()), 'distinct_images': int(changes.any(0).sum()),
            'repeat_events': int(changes.sum() - changes.any(0).sum()),
            'last_transition_flips': int(changes[-1].sum()),
            'median_absolute_logit_drift': float(np.median(differences)),
            'adjacent': [{'from': block + 35, 'to': block + 36, 'flips': int(changes[block].sum()),
                          'median_abs_drift': float(np.median(differences[block])),
                          'spearman': float(spearmanr(values[block], values[block + 1]).statistic)}
                         for block in range(5)], 'images': len(identities)}


def groups(folder, block=40, role='select600'):
    members = {row['image_id']: row for row in shared.role(role)}
    rows = shared.numeric(shared.read_rows(folder / 'predictions' / role / ('block%03d.csv' % block)))
    raw = [row for row in rows if row['condition'] == 'P0_RAW' and row['label'] == 1]
    result = {}
    for edge in (128, 256, 512, 1024):
        selected = [row for row in raw if members[row['image_id']]['historical_size'] == f'{edge}x{edge}']
        scores = [row['logit'] for row in selected]
        result[str(edge)] = {'n': len(selected), 'recall': float(np.mean(np.array(scores) >= 0)) if scores else None,
                             'logit_quantiles': np.quantile(scores, [.1, .5, .9]).tolist() if scores else []}
    return result

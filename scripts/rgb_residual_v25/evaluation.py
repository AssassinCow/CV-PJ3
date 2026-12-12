import math
from pathlib import Path
import time

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score
import torch
from torch.nn import functional as F

from rgb_residual_v25 import common as c
from rgb_residual_v25.data import EvaluationImages, TestImages, loader
from rgb_residual_v25.models import d4


def metrics(labels, logits):
    labels = np.asarray(labels, dtype=int)
    logits = np.asarray(logits, dtype=float)
    c.require(np.isfinite(logits).all() and set(labels) == {0, 1}, 'invalid evaluation labels or logits')
    pred = logits >= 0
    real = (pred[labels == 0] == 0).mean()
    ai = pred[labels == 1].mean()
    return {'BA': float((real + ai) / 2), 'accuracy': float((pred == labels).mean()),
            'AUC': float(roc_auc_score(labels, logits)),
            'BCE': float((np.logaddexp(0, logits) - labels * logits).mean()),
            'real_recall': float(real), 'AI_recall': float(ai), 'N': len(labels)}


def summarize(records):
    conditions = {}
    for condition in c.CONDITIONS:
        rows = [r for r in records if r['condition'] == condition]
        c.require(len(rows) == 600, 'incomplete evaluation condition')
        conditions[condition] = metrics([r['label'] for r in rows], [r['logit'] for r in rows])
    pressure = {field: float(np.mean([conditions[key][field] for key in c.PRESSURE]))
                for field in ('BA', 'accuracy', 'AUC', 'BCE', 'real_recall', 'AI_recall')}
    history = {}
    raw = [r for r in records if r['condition'] == 'P0_RAW']
    for size in ('128x128', '256x256', '512x512', '1024x1024'):
        rows = [r for r in raw if r['label'] == 1 and r['historical_size'] == size]
        c.require(bool(rows), 'historical group missing')
        history[size] = {'n': len(rows), 'AI_recall': float(np.mean([r['prediction'] for r in rows]))}
    return {'raw': conditions['P0_RAW'], 'pressure': pressure, 'conditions': conditions, 'historical_AI': history}


def predict_batch(model, images, tta=False):
    if not tta:
        return model(images).float().double()
    logits = torch.stack([model(d4(images, view)).float().double() for view in range(8)])
    # Exactly the arithmetic mean of sigmoid probabilities, evaluated in stable log space.
    log_p = torch.logsumexp(F.logsigmoid(logits), dim=0) - math.log(8)
    log_q = torch.logsumexp(F.logsigmoid(-logits), dim=0) - math.log(8)
    return log_p - log_q


def evaluate(model, role, tag, checkpoint_sha, tta=False, previous_tag=None):
    folder = c.RUN / 'predictions' / role / tag
    path = folder.with_suffix('.csv')
    receipt_path = folder.with_suffix('.json')
    if receipt_path.exists():
        receipt = c.load(receipt_path)
        c.require(receipt['checkpoint_sha256'] == checkpoint_sha and receipt['TTA'] == tta, 'prediction identity changed')
        c.require(c.sha(path) == receipt['prediction_sha256'], 'prediction digest changed')
        return receipt['summary']
    model.eval()
    original_rng = c.rng_state()
    records = []
    started = time.perf_counter()
    rows = c.role(role)
    with torch.inference_mode():
        for condition in c.CONDITIONS:
            batches = loader(EvaluationImages(role, condition), batch_size=8, workers=0)
            position = 0
            for batch in batches:
                images = batch['images'].cuda(non_blocking=True).float().div_(255)
                logits = predict_batch(model, images, tta).cpu().numpy()
                for meta, logit in zip(batch['metadata'], logits):
                    reference = rows[position]
                    c.require(meta['image_id'] == reference['image_id'], 'evaluation ID order changed')
                    records.append({'image_id': reference['image_id'], 'label': int(reference['label']),
                                    'condition': condition, 'logit': float(logit),
                                    'probability': float(expit(logit)), 'prediction': int(logit >= 0),
                                    'historical_size': reference['historical_size']})
                    position += 1
            c.require(position == 600, 'evaluation sample count')
    c.restore_rng(original_rng)
    summary = summarize(records)
    if previous_tag is not None:
        previous_path = c.RUN / 'predictions' / role / (previous_tag + '.csv')
        if previous_path.exists():
            old = c.read_rows(previous_path)
            c.require([(r['image_id'], r['condition']) for r in old] == [(r['image_id'], r['condition']) for r in records], 'trajectory pairing')
            flips = {}
            for condition in c.CONDITIONS:
                pairs = [(a, b) for a, b in zip(old, records) if b['condition'] == condition]
                a = np.array([float(x['logit']) for x, y in pairs])
                b = np.array([y['logit'] for x, y in pairs])
                labels = np.array([y['label'] for x, y in pairs])
                old_pred, new_pred = a >= 0, b >= 0
                flips[condition] = {'flips': int((old_pred != new_pred).sum()),
                                    'up': int((~old_pred & new_pred).sum()), 'down': int((old_pred & ~new_pred).sum()),
                                    'corrected': int(((old_pred != labels) & (new_pred == labels)).sum()),
                                    'new_errors': int(((old_pred == labels) & (new_pred != labels)).sum()),
                                    'mean_logit_shift': float((b - a).mean()),
                                    'median_absolute_logit_change': float(np.median(np.abs(b - a)))}
            summary['adjacent_block_changes'] = flips
    c.table(path, records)
    c.save(receipt_path, {'checkpoint_sha256': checkpoint_sha, 'TTA': tta, 'conditions': list(c.CONDITIONS),
                         'prediction_sha256': c.sha(path), 'summary': summary,
                         'seconds': time.perf_counter() - started, 'time': c.now()})
    return summary


def predict_test(model, tag, checkpoint_sha, tta=False):
    c.require((c.STATE / 'decisions/final_before_test.json').exists(), 'test before freeze')
    path = c.STATE / 'delivery' / (tag + '_predictions.csv')
    receipt = path.with_suffix('.json')
    if receipt.exists():
        saved = c.load(receipt)
        c.require(saved['checkpoint_sha256'] == checkpoint_sha and saved['TTA'] == tta and c.sha(path) == saved['prediction_sha256'], 'test prediction mismatch')
        return c.read_rows(path)
    model.eval()
    records = []
    with torch.inference_mode():
        for batch in loader(TestImages(), batch_size=8, workers=0):
            images = batch['images'].cuda(non_blocking=True).float().div_(255)
            logits = predict_batch(model, images, tta).cpu().numpy()
            for meta, logit in zip(batch['metadata'], logits):
                records.append({'image_id': meta['image_id'], 'logit': float(logit),
                                'probability': float(expit(logit)), 'prediction': int(logit >= 0)})
    c.require(len(records) == 1000, 'test sample count')
    c.table(path, records)
    c.save(receipt, {'checkpoint_sha256': checkpoint_sha, 'TTA': tta,
                     'prediction_sha256': c.sha(path), 'time': c.now(), 'threshold': .5})
    return records

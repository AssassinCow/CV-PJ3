import gc
import time

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata, spearmanr
import torch

from complementary_residual_v23 import common as shared
from complementary_residual_v23.data import CachedImages, loader
from complementary_residual_v23.models import forward, load_run


LOADERS = {}


def predict(model, role, conditions):
    original_mode = model.training
    output = []
    model.eval()
    try:
        with shared.preserve_rng(), shared.previous.legacy.old.base.bridge.inference_settings(), torch.inference_mode():
            for condition in conditions:
                key = (role, condition)
                if key not in LOADERS:
                    LOADERS[key] = loader(CachedImages(role, condition), workers=0)
                started = time.perf_counter()
                for batch_index, batch in enumerate(LOADERS[key]):
                    images = torch.stack(batch['images']).cuda(non_blocking=True)
                    scores = forward(model, images).float().cpu().tolist()
                    shared.require(np.isfinite(scores).all(), 'Nonfinite V23 FP32 prediction')
                    output.extend({'image_id': identity, 'label': int(label), 'condition': condition,
                                   'logit': score, 'probability': float(expit(score)), 'prediction': int(score >= 0)}
                                  for identity, label, score in zip(batch['image_ids'], batch['labels'], scores))
                    if batch_index % 40 == 0:
                        shared.status('evaluation', role=role, condition=condition, inference_batch=batch_index + 1,
                                      total_batches=len(LOADERS[key]))
                shared.event('condition_evaluated', role=role, condition=condition,
                             seconds=time.perf_counter() - started, images=len(shared.role(role)))
    finally:
        model.train(original_mode)
    return output


def evaluate_saved(model, folder, block, role='select600', conditions=None):
    conditions = tuple(conditions or shared.ALL)
    destination = folder / 'predictions' / role / f'block{block:03d}.csv'
    rows = shared.numeric(shared.read_rows(destination)) if destination.exists() else []
    present = {row['condition'] for row in rows}
    missing = [condition for condition in conditions if condition not in present]
    if missing:
        rows.extend(predict(model, role, missing))
        shared.table(destination, rows)
    expected_ids = {row['image_id'] for row in shared.role(role)}
    for condition in conditions:
        selected = [row for row in rows if row['condition'] == condition]
        shared.require(len(selected) == len(expected_ids) and {row['image_id'] for row in selected} == expected_ids,
                       'V23 prediction identity mismatch')
    return shared.condition_metrics(rows) if role != 'test1000' else {}


def prediction_rows(name, block, role='select600'):
    return shared.numeric(shared.read_rows(shared.run_path(name) / 'predictions' / role / f'block{block:03d}.csv'))


def reference_predictions(seed, role='select600'):
    name = f'V22_M_OLD_s{seed}'
    target = shared.STATE / 'references' / name
    for block in (35, 40):
        cached = target / 'predictions' / role / f'block{block:03d}.csv'
        if cached.exists():
            continue
        original = shared.run_path(name) / 'predictions' / role / f'block{block:03d}.csv'
        rows = shared.numeric(shared.read_rows(original)) if original.exists() else []
        conditions = {row['condition'] for row in rows}
        if not set(shared.ALL) <= conditions:
            model, config = load_run(name, block)
            rows.extend(predict(model, role, [condition for condition in shared.ALL if condition not in conditions]))
            del model
            gc.collect()
            torch.cuda.empty_cache()
        shared.table(cached, rows)
        shared.save(cached.with_suffix('.json'), {'source_checkpoint': str(shared.run_path(name) / f'checkpoints/raw/block{block:03d}.pt'),
                    'source_sha256': shared.digest(shared.run_path(name) / f'checkpoints/raw/block{block:03d}.pt'),
                    'role': role, 'block': block, 'read_only_historical_run': True})
    return name


def rows_for(name, block, role):
    if name.startswith('V22_'):
        path = shared.STATE / 'references' / name / 'predictions' / role / f'block{block:03d}.csv'
    else:
        path = shared.run_path(name) / 'predictions' / role / f'block{block:03d}.csv'
    return shared.numeric(shared.read_rows(path))


def summary_rows(rows, role):
    values = shared.condition_metrics(rows)
    summary = {'raw_BA': values['P0_RAW']['balanced_accuracy'], 'raw_AUC': values['P0_RAW']['auc'],
               'raw_real_recall': values['P0_RAW']['real_recall'],
               'core_BA': float(np.mean([values[condition]['balanced_accuracy'] for condition in shared.CORE])),
               'core_AUC': float(np.mean([values[condition]['auc'] for condition in shared.CORE])),
               'U_BA': float(np.mean([values[condition]['balanced_accuracy'] for condition in shared.UNSEEN])),
               'U_AUC': float(np.mean([values[condition]['auc'] for condition in shared.UNSEEN])),
               'R_mid_BA': values['V17_R_mid']['balanced_accuracy'], 'R_mid_AUC': values['V17_R_mid']['auc']}
    members = {row['image_id']: row for row in shared.role(role)}
    groups = {}
    for edge in (128, 256, 512, 1024):
        selected = [row for row in rows if row['condition'] == 'P0_RAW' and row['label'] == 1
                    and members[row['image_id']]['historical_size'] == f'{edge}x{edge}']
        shared.require(selected, 'Historical AI group missing: ' + str(edge))
        groups[str(edge)] = {'n': len(selected), 'recall': float(np.mean([row['prediction'] for row in selected]))}
    return {'summary': summary, 'conditions': values, 'groups': groups}


def paired_bootstrap(candidate, reference, role='select600'):
    path = shared.STATE / 'confirmation' / role / f'{candidate}_vs_{reference}.csv'
    if path.exists():
        return
    members = shared.role(role)
    identities = [row['image_id'] for row in members]
    labels = np.array([int(row['label']) for row in members])
    real = np.flatnonzero(labels == 0)
    generated = np.flatnonzero(labels == 1)
    random = np.random.default_rng(23017)
    sampled_ids = np.concatenate((random.choice(real, (2000, len(real))),
                                  random.choice(generated, (2000, len(generated)))), axis=1)
    replicas, points = {}, {}
    for block in (35, 40):
        replicas[block], points[block] = {}, {}
        for condition in shared.ALL:
            sampled_delta = {'BA': np.zeros(2000), 'AUC': np.zeros(2000)}
            point_delta = {'BA': 0., 'AUC': 0.}
            for name, sign in ((candidate, 1), (reference, -1)):
                lookup = {row['image_id']: row for row in rows_for(name, block, role) if row['condition'] == condition}
                shared.require(set(lookup) == set(identities), 'Bootstrap pairing mismatch')
                scores = np.array([lookup[identity]['logit'] for identity in identities])
                samples = scores[sampled_ids]
                ranks = rankdata(samples, axis=1, method='average')
                sampled_delta['BA'] += sign * ((samples >= 0) == labels[sampled_ids]).mean(1)
                sampled_delta['AUC'] += sign * ((ranks[:, len(real):].sum(1)
                    - len(generated) * (len(generated) + 1) / 2) / (len(real) * len(generated)))
                measured = shared.metrics(list(lookup.values()))
                point_delta['BA'] += sign * measured['balanced_accuracy']
                point_delta['AUC'] += sign * measured['auc']
            replicas[block][condition], points[block][condition] = sampled_delta, point_delta
    output = []
    aggregates = {condition: (condition,) for condition in shared.ALL}
    aggregates.update(P_core=shared.CORE, U=shared.UNSEEN)
    for endpoint, blocks in (('b40', (40,)), ('mean_b35_b40', (35, 40))):
        for condition, elements in aggregates.items():
            for metric in ('BA', 'AUC'):
                values = np.mean([replicas[block][element][metric] for block in blocks for element in elements], axis=0)
                point = float(np.mean([points[block][element][metric] for block in blocks for element in elements]))
                output.append({'endpoint': endpoint, 'condition': condition, 'metric': metric,
                               'delta_pp': 100 * point, 'lower95_pp': 100 * float(np.quantile(values, .025)),
                               'upper95_pp': 100 * float(np.quantile(values, .975)), 'replicates': 2000,
                               'independent_originals': len(identities), 'seed_variance_included': False,
                               'multiple_testing_adjusted': False})
    shared.table(path, output)


def stability(name):
    rows = [prediction_rows(name, block) for block in range(35, 41)]
    matrix = np.array([[row['logit'] for row in block if row['condition'] == 'P0_RAW'] for block in rows])
    flips = np.diff(matrix >= 0, axis=0) != 0
    return {'flip_events': int(flips.sum()), 'distinct_images': int(flips.any(0).sum()),
            'adjacent': [{'from': index + 35, 'to': index + 36, 'flips': int(flips[index].sum()),
                          'median_logit_drift': float(np.median(np.abs(matrix[index + 1] - matrix[index]))),
                          'spearman': float(spearmanr(matrix[index], matrix[index + 1]).statistic)} for index in range(5)]}

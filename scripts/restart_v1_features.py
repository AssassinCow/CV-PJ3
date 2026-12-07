import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import joblib

import restart_v1_core as core


common = core.common


def neighbor_prediction(images):
    totals = torch.zeros_like(images)
    squares = torch.zeros_like(images)
    counts = torch.zeros_like(images[:, :1])
    for direction in ('top', 'bottom', 'left', 'right'):
        if direction == 'top':
            target, source = (slice(1, None), slice(None)), (slice(None, -1), slice(None))
        elif direction == 'bottom':
            target, source = (slice(None, -1), slice(None)), (slice(1, None), slice(None))
        elif direction == 'left':
            target, source = (slice(None), slice(1, None)), (slice(None), slice(None, -1))
        else:
            target, source = (slice(None), slice(None, -1)), (slice(None), slice(1, None))
        values = images[:, :, source[0], source[1]]
        totals[:, :, target[0], target[1]] += values
        squares[:, :, target[0], target[1]] += values.square()
        counts[:, :, target[0], target[1]] += 1
    mean = totals / counts
    gradient = (squares / counts - mean.square()).clamp_min(0).mean(1).sqrt()
    return mean, gradient


def fit_fixed_predictor(folder):
    pixels = np.load(Path(folder) / 'images.npy', mmap_mode='r')
    gradient_samples = []
    with torch.inference_mode():
        for index in range(0, len(pixels), 16):
            images = torch.from_numpy(pixels[index:index + 16, 4].copy()).cuda().float() / 255
            _, gradient = neighbor_prediction(images)
            gradient_samples.append(gradient[:, 4::8, 4::8].flatten().cpu())
    edges = torch.cat(gradient_samples).quantile(torch.tensor([.25, .5, .75])).tolist()
    squared_error = torch.zeros(4, 3, device='cuda', dtype=torch.float64)
    counts = torch.zeros(4, device='cuda', dtype=torch.float64)
    with torch.inference_mode():
        for index in range(0, len(pixels), 4):
            images = torch.from_numpy(pixels[index:index + 4].copy()).flatten(0, 1).cuda().float() / 255
            mean, gradient = neighbor_prediction(images)
            bins = torch.bucketize(gradient, torch.tensor(edges, device='cuda'))
            error = (images - mean).square().permute(0, 2, 3, 1)
            for group in range(4):
                selected = bins == group
                squared_error[group] += error[selected].double().sum(0)
                counts[group] += selected.sum()
    common.require(bool((counts > 0).all()), 'Empty B0 gradient bin')
    sigma = (squared_error / counts[:, None]).sqrt().clamp(1 / 255, .5).cpu().tolist()
    result = {'gradient_edges': edges, 'sigma': sigma, 'fit_role': 'predictor_R only', 'pixel_counts': counts.cpu().tolist()}
    common.save_json(core.STATE / 'B0_fixed_predictor.json', result)
    return result


def prediction(model, images, fixed=None):
    if fixed is not None:
        mean, gradient = neighbor_prediction(images)
        indices = torch.bucketize(gradient, torch.tensor(fixed['gradient_edges'], device=images.device))
        sigma = torch.tensor(fixed['sigma'], device=images.device)[indices].permute(0, 3, 1, 2)
        return mean, sigma
    mean = torch.zeros_like(images)
    sigma = torch.zeros_like(images)
    for phase in range(4):
        phases = torch.full((len(images),), phase, device=images.device, dtype=torch.long)
        inputs, hidden = core.mask_inputs(images, phases)
        predicted_mean, predicted_sigma = model(inputs)
        mean = torch.where(hidden, predicted_mean, mean)
        sigma = torch.where(hidden, predicted_sigma, sigma)
    common.require(bool((sigma > 0).all()), 'Incomplete four-phase prediction')
    return mean, sigma


def patch_features(images, mean, sigma):
    residual = (images - mean) / sigma
    flat = residual.flatten(2)
    quantiles = flat.abs().quantile(torch.tensor([.9, .99], device=images.device), dim=2)
    values = [flat.abs().mean(2), flat.square().mean(2), quantiles[0], quantiles[1], sigma.log().flatten(2).mean(2)]
    luminance = .299 * residual[:, 0] + .587 * residual[:, 1] + .114 * residual[:, 2]
    correlations = []
    zero_counts = 0
    for distance in (1, 2, 8):
        for horizontal in (True, False):
            first = luminance[:, :, :-distance] if horizontal else luminance[:, :-distance, :]
            second = luminance[:, :, distance:] if horizontal else luminance[:, distance:, :]
            first = first.flatten(1)
            second = second.flatten(1)
            first = first - first.mean(1, keepdim=True)
            second = second - second.mean(1, keepdim=True)
            denominator = (first.square().sum(1) * second.square().sum(1)).sqrt()
            zero_counts += int((denominator == 0).sum())
            correlations.append(torch.where(denominator > 0, (first * second).sum(1) / denominator.clamp_min(1e-20), 0))
    values.append(torch.stack(correlations, dim=1))
    result = torch.cat(values, dim=1)
    common.require(result.shape == (len(images), 21) and bool(torch.isfinite(result).all()), 'Invalid prediction features')
    return result, zero_counts


def extract(model, folder, method, fixed=None):
    folder = Path(folder)
    output = core.STATE / 'features' / method / (folder.name + '.npz')
    if output.exists():
        with np.load(output) as saved:
            return saved['features'].copy(), saved['ids'].tolist()
    pixels = np.load(folder / 'images.npy', mmap_mode='r')
    rows = common.read_csv(folder / 'rows.csv')
    features, zero_counts = [], 0
    with torch.inference_mode():
        for index in range(0, len(rows), 4):
            images = torch.from_numpy(pixels[index:index + 4].copy()).flatten(0, 1).cuda().float() / 255
            mean, sigma = prediction(model, images, fixed)
            patch_values, zeros = patch_features(images, mean, sigma)
            shaped = patch_values.reshape(-1, core.PATCHES, 21)
            pooled = torch.cat((shaped.mean(1), shaped.std(1, correction=0)), dim=1)
            features.append(pooled.cpu().numpy())
            zero_counts += zeros
            if index % 256 == 0:
                print(json.dumps({'feature_method': method, 'cache': folder.name, 'processed': index, 'total': len(rows)}), flush=True)
    result = np.concatenate(features)
    common.require(result.shape == (len(rows), 42) and np.isfinite(result).all(), 'Invalid pooled features')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.writing.npz')
    identifiers = [row['image_id'] for row in rows]
    np.savez_compressed(temporary, features=result, ids=np.array(identifiers))
    temporary.replace(output)
    common.save_json(output.with_suffix('.json'), {'rows': len(rows), 'features': 42, 'zero_correlation_denominators': zero_counts,
                                                   'cache_receipt_hash': common.file_hash(folder / 'receipt.json'), 'file_sha256': common.file_hash(output)})
    return result, identifiers


def fit_classifier(features, identifiers, rows, method):
    common.require(identifiers == [row['image_id'] for row in rows], 'Classifier feature IDs mismatched')
    predictor_ids = set(common.load_json(core.STATE / 'protocol.json')['predictor_R'])
    common.require(not predictor_ids.intersection(identifiers), 'Predictor in-sample errors entered classifier')
    common.require(set(identifiers) == set(common.load_json(core.STATE / 'protocol.json')['classifier_C']), 'Unexpected classifier fit IDs')
    folder = core.STATE / 'classifiers'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{method}.joblib'
    if path.exists():
        return joblib.load(path)
    labels = np.array([int(row['label']) for row in rows])
    classifier = make_pipeline(StandardScaler(), LogisticRegression(C=1, class_weight='balanced', max_iter=5000, random_state=17))
    classifier.fit(features, labels)
    common.require(int(classifier[-1].n_iter_.max()) < 5000, 'Classifier failed to converge')
    temporary = path.with_suffix('.writing')
    joblib.dump(classifier, temporary)
    temporary.replace(path)
    common.save_json(folder / f'{method}.json', {'fit_ids': identifiers, 'count': len(rows), 'constant_dimensions': np.flatnonzero(np.std(features, axis=0) == 0).tolist(),
                                               'class_counts': {str(label): int((labels == label).sum()) for label in (0, 1)},
                                               'iterations': classifier[-1].n_iter_.tolist(), 'sha256': common.file_hash(path)})
    return classifier

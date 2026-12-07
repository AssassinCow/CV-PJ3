from collections import Counter, defaultdict
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
import torch
from torch.nn import functional
from torch.utils.data import DataLoader, Dataset

import exploration_v10_common as common
import training_pool_v7 as parent


ROOT, STATE = common.ROOT, common.STATE


class RawImages(Dataset):
    def __init__(self, rows):
        self.rows = rows
        records = common.load(parent.bridge.current.STATE / 'train_metadata.json')['records']
        self.indices = {row['image_id']: index for index, row in enumerate(records)}
        self.array = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if self.array is None:
            self.array = np.load(parent.bridge.current.CACHE, mmap_mode='r')
        pixels = np.array(self.array[self.indices[self.rows[index]['image_id']]], copy=True)
        return index, torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255)


def descriptor(images):
    positions = torch.arange(-24, 25, device=images.device, dtype=images.dtype)
    kernel = torch.exp(-positions.square() / 128)
    kernel /= kernel.sum()
    horizontal = kernel.reshape(1, 1, 1, 49).expand(3, 1, 1, 49)
    vertical = kernel.reshape(1, 1, 49, 1).expand(3, 1, 49, 1)
    blurred = functional.conv2d(functional.pad(images, (24, 24, 0, 0), mode='reflect'), horizontal, groups=3)
    blurred = functional.conv2d(functional.pad(blurred, (0, 0, 24, 24), mode='reflect'), vertical, groups=3)
    colors = functional.adaptive_avg_pool2d(blurred, (8, 8)).flatten(1)
    luminance = (blurred * images.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1, keepdim=True)
    gradient_x = functional.adaptive_avg_pool2d(luminance[:, :, :, 1:] - luminance[:, :, :, :-1], (4, 4)).flatten(1)
    gradient_y = functional.adaptive_avg_pool2d(luminance[:, :, 1:, :] - luminance[:, :, :-1, :], (4, 4)).flatten(1)
    return torch.cat([colors, gradient_x, gradient_y], 1)


def scaling(values):
    return {'mean': values.mean(0), 'std': np.maximum(values.std(0), 1e-6)}


def scaled(values, state):
    result = (values - state['mean']) / state['std']
    result = result.copy()
    result[:, :192] /= np.sqrt(192)
    result[:, 192:] /= np.sqrt(32)
    return result


def grouped(rows, values):
    owners = defaultdict(list)
    for index, row in enumerate(rows):
        owners[row['group_id']].append(index)
    keys = sorted(owners)
    return keys, owners, np.stack([values[owners[key]].mean(0) for key in keys])


def prepare():
    complete = STATE / 'groups/verification.json'
    if complete.exists():
        value = common.load(complete)
        common.require(value['source_sha256'] == common.digest(Path(__file__)), 'Frozen grouping implementation changed')
        common.require(common.digest(STATE / 'groups/assignments.csv') == value['assignments_sha256'], 'Group membership changed')
        return value
    training, development = common.roles()
    rows = training + development
    parent.bridge.current.setup()
    folder = STATE / 'groups'
    folder.mkdir(parents=True, exist_ok=True)
    raw_path = folder / 'raw_descriptors.npy'
    if not raw_path.exists():
        values = np.empty((len(rows), 224), dtype=np.float64)
        batches = DataLoader(RawImages(rows), batch_size=32, num_workers=1, persistent_workers=True, pin_memory=True,
                             generator=torch.Generator().manual_seed(10017))
        with parent.bridge.inference_settings(), torch.inference_mode():
            for indices, images in batches:
                values[indices.numpy()] = descriptor(images.cuda(non_blocking=True)).cpu().double().numpy()
                if int(indices[-1]) % 512 == 511:
                    common.status('group_descriptors', completed=int(indices[-1]) + 1, total=len(rows))
        np.save(raw_path, values)
        del batches
        torch.cuda.empty_cache()
    else:
        values = np.load(raw_path)
    common.require(values.shape == (8000, 224) and np.isfinite(values).all(), 'Descriptor identity or numeric failure')
    normal = scaling(values[:6800])
    transformed = scaled(values, normal)
    assignments, centers, counts = {}, [], []
    group_labels = {}
    for row in rows:
        common.require(row['group_id'] not in group_labels or group_labels[row['group_id']] == row['label'], 'Near-duplicate group has conflicting labels')
        group_labels[row['group_id']] = row['label']
    for label in (0, 1):
        selected = [index for index, row in enumerate(training) if int(row['label']) == label]
        class_rows = [training[index] for index in selected]
        keys, owners, group_values = grouped(class_rows, transformed[selected])
        fitted = KMeans(n_clusters=4, random_state=17, n_init=20, max_iter=300, tol=1e-4).fit(group_values)
        centers.append(fitted.cluster_centers_)
        for key, cluster in zip(keys, fitted.labels_):
            for index in owners[key]:
                assignments[class_rows[index]['image_id']] = int(cluster)
        counts.append(np.bincount([assignments[row['image_id']] for row in class_rows], minlength=4))
        selected_dev = [index for index, row in enumerate(development) if int(row['label']) == label]
        dev_rows = [development[index] for index in selected_dev]
        dev_keys, dev_owners, dev_values = grouped(dev_rows, transformed[6800 + np.asarray(selected_dev)])
        for key, cluster in zip(dev_keys, fitted.predict(dev_values)):
            for index in dev_owners[key]:
                assignments[dev_rows[index]['image_id']] = int(cluster)
    centers, counts = np.stack(centers), np.stack(counts)
    sham = {}
    for label in (0, 1):
        class_rows = [row for row in training if int(row['label']) == label]
        first = sorted(class_rows, key=lambda row: hashlib.sha256(f'17|{row["image_id"]}|V10-sham-source'.encode()).digest())
        second = sorted(class_rows, key=lambda row: hashlib.sha256(f'17|{row["image_id"]}|V10-sham-target'.encode()).digest())
        for source, destination in zip(first, second):
            sham[destination['image_id']] = assignments[source['image_id']]
        common.require(Counter(sham[row['image_id']] for row in class_rows) == Counter(assignments[row['image_id']] for row in class_rows), 'Sham group counts differ')
    records = [{**{key: row[key] for key in ('image_id', 'label', 'split', 'group_id')},
                'proxy_group': assignments[row['image_id']], 'sham_group': sham.get(row['image_id'], -1)} for row in rows]
    common.table(folder / 'assignments.csv', records)
    np.savez(folder / 'normalization_and_centroids.npz', **normal, centers=centers, counts=counts)
    probe_fit, probe_holdout = [], []
    for label in (0, 1):
        selected = [index for index, row in enumerate(training) if int(row['label']) == label]
        grouped_indices = defaultdict(list)
        for index in selected:
            grouped_indices[training[index]['group_id']].append(index)
        ordered = sorted(grouped_indices, key=lambda key: hashlib.sha256(f'17|{key}|V10-probe'.encode()).digest())
        split = int(.8 * len(ordered))
        probe_fit.extend(index for key in ordered[:split] for index in grouped_indices[key])
        probe_holdout.extend(index for key in ordered[split:] for index in grouped_indices[key])
    probe_normal = scaling(values[probe_fit])
    labels = np.asarray([int(row['label']) for row in training])
    classifier = LogisticRegression(C=1, class_weight='balanced', random_state=17, max_iter=1000)
    classifier.fit(scaled(values[probe_fit], probe_normal), labels[probe_fit])
    probability = classifier.predict_proba(scaled(values[probe_holdout], probe_normal))[:, 1]
    predicted = probability >= .5
    observed = labels[probe_holdout]
    common.save(folder / 'low_frequency_probe.json', {'fit_images': len(probe_fit), 'holdout_images': len(probe_holdout),
                'accuracy': accuracy_score(observed, predicted), 'auc': roc_auc_score(observed, probability),
                'real_recall': float((~predicted[observed == 0]).mean()), 'AI_recall': float(predicted[observed == 1].mean()),
                'normalization_fitted_on_probe_fit_only': True, 'test_used': False,
                'interpretation': 'Coarse appearance-label association, not evidence that a detector relies on it or an independent benchmark'})
    common.table(folder / 'probe_membership.csv', [{'image_id': training[index]['image_id'], 'role': role}
                 for role, selected in (('probe_fit', probe_fit), ('probe_holdout', probe_holdout)) for index in selected])
    preview_manifest = []
    dataset = RawImages(training)
    for label in (0, 1):
        for cluster in range(4):
            selected = sorted([index for index, row in enumerate(training) if int(row['label']) == label and assignments[row['image_id']] == cluster],
                              key=lambda index: hashlib.sha256(f'17|{training[index]["image_id"]}|V10-preview'.encode()).digest())[:8]
            canvas = Image.new('RGB', (800, 440), 'white')
            drawing = ImageDraw.Draw(canvas)
            for offset, index in enumerate(selected):
                pixels = dataset[index][1].mul(255).round().byte().permute(1, 2, 0).numpy()
                image = Image.fromarray(pixels).resize((192, 192), Image.Resampling.LANCZOS)
                left, top = (offset % 4) * 200 + 4, (offset // 4) * 220 + 4
                canvas.paste(image, (left, top))
                drawing.text((left, top + 193), training[index]['image_id'], fill='black')
                preview_manifest.append({'label': label, 'proxy_group': cluster, 'image_id': training[index]['image_id']})
            path = folder / f'previews/class{label}_group{cluster}.jpg'
            path.parent.mkdir(parents=True, exist_ok=True)
            canvas.save(path, quality=80, optimize=True)
            common.require(path.stat().st_size <= 280000, 'Preview exceeds request budget')
    common.table(folder / 'preview_IDs.csv', preview_manifest)
    prerequisite = bool((counts >= 64).all())
    result = {'passed': True, 'G_prerequisite_passed': prerequisite, 'training_images': 6800, 'development_images': 1200,
              'counts_by_label': counts.tolist(), 'source_sha256': common.digest(Path(__file__)),
              'manifest_sha256': common.digest(common.MANIFEST), 'raw_descriptors_sha256': common.digest(raw_path),
              'assignments_sha256': common.digest(folder / 'assignments.csv'),
              'normalization_sha256': common.digest(folder / 'normalization_and_centroids.npz'),
              'test_images_used': 0, 'true_semantic_or_generator_labels': False,
              'Gaussian_kernel_size': 49, 'Gaussian_sigma': 8, 'Gaussian_border': 'reflect'}
    common.save(complete, result)
    common.event('group_preparation_completed', G_prerequisite=prerequisite, counts=counts.tolist())
    return result


if __name__ == '__main__':
    prepare()

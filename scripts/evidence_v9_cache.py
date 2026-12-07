import argparse
import gc
import hashlib
import io
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional
from torch.utils.data import DataLoader, Dataset

import evidence_v9_common as common
import mechanism_v8 as base
from architecture_methods_models_v1 import Ferret, MaskMedianValues


ROOT, STATE = common.ROOT, common.STATE
ANCHORS = ('raw', 'JPEG75', 'JPEG85', 'resize075_restore')
BOUNDARIES = ('JPEG70', 'JPEG80', 'resize0625_JPEG80_restore', 'JPEG80_resize0625_restore')
EXPERTS = {
    'GJ': 'runs/NX3R1_GJ_nprGN32_native512_J0_micro8_s17/checkpoints/epoch034.pt',
    'FR': 'runs/AM1R1_FR_ferretnet_S_median3_native512_J0_s17/checkpoints/epoch018.pt',
    'B0': 'runs/P68_B0_s17/checkpoints/raw/epoch040.pt',
}


def processing(image, condition):
    if condition == 'raw':
        return image
    if condition.startswith('JPEG') and condition[4:].isdigit():
        with io.BytesIO() as buffer:
            image.save(buffer, format='JPEG', quality=int(condition[4:]), subsampling=2, optimize=False, progressive=False)
            buffer.seek(0)
            with Image.open(buffer) as decoded:
                return decoded.convert('RGB')
    if condition == 'resize075_restore':
        return image.resize((384, 384), Image.Resampling.BILINEAR).resize((512, 512), Image.Resampling.BILINEAR)
    return base.shared.processing(image, condition)


def operations(anchor, probe):
    chain = ([] if anchor == 'raw' else [anchor]) + ([] if probe == 'raw' else [probe])
    return {'chain': chain, 'JPEG_encodings': sum('JPEG' in item for item in chain),
            'interpolations': sum(2 if 'resize' in item else 0 for item in chain),
            'Pillow_subsampling': 2, 'optimize': False, 'progressive': False,
            'geometry': [512, 512], 'crop': None}


class Views(Dataset):
    def __init__(self, rows, anchors, probes=True):
        self.rows, self.anchors, self.probes = rows, anchors, probes
        self.indices = {row['image_id']: index for index, row in enumerate(common.load(base.bridge.current.STATE / 'train_metadata.json')['records'])}
        self.array = None

    def __len__(self):
        return len(self.rows) * len(self.anchors)

    def __getitem__(self, index):
        original, condition = divmod(index, len(self.anchors))
        row = self.rows[original]
        if row.get('label', '-1') == '-1':
            path = (common.DATA / row['image_path']).resolve()
            common.require(path.is_relative_to((common.DATA / 'dataset/test').resolve()), 'Test path outside role')
            with Image.open(path) as source:
                image = source.convert('RGB')
        else:
            if self.array is None:
                self.array = np.load(base.bridge.current.CACHE, mmap_mode='r')
            image = Image.fromarray(np.array(self.array[self.indices[row['image_id']]], copy=True))
        common.require(image.size == (512, 512), 'Cache geometry differs')
        anchor = processing(image, self.anchors[condition])
        images = [anchor]
        if self.probes:
            images.extend(processing(anchor, probe) for probe in ('JPEG85', 'resize075_restore'))
        return index, torch.stack([torch.from_numpy(np.array(item, copy=True)).permute(2, 0, 1) for item in images])


def descriptors(images):
    luminance = (images * images.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1, keepdim=True)
    positions = torch.arange(-6, 7, device=images.device, dtype=images.dtype)
    kernel = torch.exp(-positions.square() / 8)
    kernel /= kernel.sum()
    blurred = functional.conv2d(functional.pad(luminance, (6, 6, 0, 0), mode='reflect'), kernel[None, None, None, :])
    blurred = functional.conv2d(functional.pad(blurred, (0, 0, 6, 6), mode='reflect'), kernel[None, None, :, None])
    coarse = functional.avg_pool2d(blurred, 8)
    horizontal = coarse[:, :, :, 1:] - coarse[:, :, :, :-1]
    vertical = coarse[:, :, 1:, :] - coarse[:, :, :-1, :]
    energy = functional.pad(horizontal.square(), (0, 1)) + functional.pad(vertical.square(), (0, 0, 0, 1))
    flat = coarse.flatten(1)
    content = torch.stack([flat.mean(1), flat.std(1, correction=0), horizontal.abs().flatten(1).mean(1),
                           vertical.abs().flatten(1).mean(1), energy.flatten(1).mean(1),
                           functional.avg_pool2d(energy, 16).flatten(1).std(1, correction=0),
                           torch.quantile(flat, .25, dim=1), torch.quantile(flat, .75, dim=1)], dim=1)
    normalized = base.normalized(images)
    npr = base.shared.PhaseNPR.residual(normalized) * (2 / 3)
    median = normalized - MaskMedianValues()(normalized)
    details = []
    for residual in (npr, median):
        values = residual.flatten(2)
        gray = (residual * residual.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1)
        correlations = []
        for first, second in ((gray[:, :, 1:], gray[:, :, :-1]), (gray[:, 1:, :], gray[:, :-1, :])):
            left, right = first.flatten(1), second.flatten(1)
            left = left - left.mean(1, keepdim=True)
            right = right - right.mean(1, keepdim=True)
            correlations.append((left * right).mean(1) / (left.square().mean(1) * right.square().mean(1)).sqrt().clamp_min(1e-12))
        details.append(torch.cat([values.mean(2), torch.log(values.std(2, correction=0) + 1e-6), torch.stack(correlations, 1)], 1))
    result = torch.cat([content, *details], 1)
    common.require(result.shape[1] == 24 and bool(torch.isfinite(result).all()), 'Invalid content/detail descriptors')
    return result


def expert(name):
    model = Ferret() if name == 'FR' else base.shared.PhaseNPR()
    saved = torch.load(ROOT / EXPERTS[name], map_location='cpu', weights_only=False)
    model.load_state_dict(saved['model'], strict=True)
    return model.cuda().eval().requires_grad_(False)


def rows_for(role):
    if role == 'test':
        return [{**row, 'label': '-1'} for row in common.read_rows(base.bridge.current.STATE / 'test_manifest.csv')]
    if role == 'gate_fit':
        return common.role_rows('audit')
    if role == 'fit_real':
        return [row for row in common.role_rows('train') if row['label'] == '0']
    if role == 'boundary':
        return base.subset(common.role_rows('dev'), 128)
    return common.role_rows(role)


def cache_role(role, resume=True):
    started = time.monotonic()
    folder = STATE / 'cache' / role
    complete = folder / 'verification.json'
    if complete.exists():
        value = common.load(complete)
        common.require(all(common.digest(folder / name) == expected for name, expected in value['files_sha256'].items()), 'Completed cache file changed')
        return
    rows = rows_for(role)
    anchors = BOUNDARIES if role == 'boundary' else (('raw',) if role == 'test' else ANCHORS)
    feature_only = role == 'fit_real'
    models = {} if feature_only else {name: expert(name) for name in (('GJ', 'FR', 'B0') if role in ('dev', 'test', 'boundary') else ('GJ', 'FR'))}
    source_hashes = {name: common.digest(ROOT / EXPERTS[name]) for name in models}
    identity = {'role': role, 'rows': rows, 'anchors': list(anchors), 'probes': ['raw', 'JPEG85', 'resize075_restore'],
                'experts_sha256': source_hashes, 'source_sha256': common.digest(Path(__file__)),
                'original_manifest_sha256': common.digest(common.OLD_MANIFEST), 'inference': 'FP32_eval_no_BN_updates',
                'feature_order': ['content8', 'NPR_detail8', 'median_detail8'], 'expert_logit_order': ['N_anchor', 'F_anchor', 'N_JPEG85', 'F_JPEG85', 'N_resize075', 'F_resize075']}
    common.freeze(folder / 'identity.json', identity)
    dataset = Views(rows, anchors, probes=not feature_only)
    batches = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=1, persistent_workers=True, prefetch_factor=2,
                         pin_memory=True, generator=torch.Generator().manual_seed(10017))
    arrays = {}
    shapes = {'features': (len(dataset), 24)}
    if not feature_only:
        shapes['source_logits'] = (len(dataset), 6)
        if 'B0' in models:
            shapes['target_logits'] = (len(dataset), 6)
    for name, shape in shapes.items():
        file = folder / f'{name}.npy'
        arrays[name] = np.lib.format.open_memmap(file, mode='r+' if resume and file.exists() else 'w+', dtype=np.float32, shape=shape)
    progress_file = folder / 'progress.json'
    done = int(common.load(progress_file)['completed_rows']) if resume and progress_file.exists() else 0
    before = {name: base.bridge.legacy.state_hash(model) for name, model in models.items()}
    with base.bridge.inference_settings(), torch.inference_mode():
        for indices, pixels in batches:
            if int(indices[-1]) < done:
                continue
            common.require(int(indices[0]) == done, 'Cache recovery offset differs')
            images = pixels.cuda(non_blocking=True).float() / 255
            arrays['features'][indices.numpy()] = descriptors(images[:, 0]).cpu().numpy()
            if models:
                flattened = images.flatten(0, 1)
                normalized = base.normalized(flattened)
                logits = {name: torch.cat([model(chunk).flatten() for chunk in normalized.split(4)]).reshape(len(indices), 3).cpu().numpy()
                          for name, model in models.items()}
                arrays['source_logits'][indices.numpy()] = np.stack([logits['GJ'], logits['FR']], -1).reshape(len(indices), 6)
                if 'B0' in models:
                    arrays['target_logits'][indices.numpy()] = np.stack([logits['B0'], logits['FR']], -1).reshape(len(indices), 6)
            done = int(indices[-1]) + 1
            if done % 64 == 0 or done == len(dataset):
                for value in arrays.values():
                    value.flush()
                common.save(progress_file, {'completed_rows': done, 'total_rows': len(dataset), 'at': common.timestamp()})
                common.status('feature_cache', role=role, completed_rows=done, total_rows=len(dataset))
    for name, model in models.items():
        common.require(base.bridge.legacy.state_hash(model) == before[name], 'Frozen expert changed during caching')
    common.require(done == len(dataset) and all(np.isfinite(value).all() for value in arrays.values()), 'Incomplete or nonfinite cache')
    files = {f'{name}.npy': common.digest(folder / f'{name}.npy') for name in arrays}
    replay = []
    if role in ('dev', 'test'):
        from competition_candidate_b0_fr18 import INPUTS
        from evidence_v9_existing import location
        for name, array_name, column, path in (
                ('GJ', 'source_logits', 0, ROOT / INPUTS[f'GJ_{role}']),
                ('FR', 'source_logits', 1, location('FR18', role)),
                ('B0', 'target_logits', 0, location('B0', role))):
            expected = {item['image_id']: float(item['logit']) for item in common.read_rows(path)}
            observed = arrays[array_name].reshape(len(rows), len(anchors), 6)[:, 0, column]
            maximum = max(abs(float(value) - expected[item['image_id']]) for item, value in zip(rows, observed))
            disagreements = sum(int(value >= 0) != int(expected[item['image_id']] >= 0) for item, value in zip(rows, observed))
            common.require(maximum <= 1e-4 and disagreements == 0, 'Full raw cache expert replay failed')
            replay.append({'expert': name, 'max_logit_error': maximum, 'decision_differences': disagreements})
    common.save(complete, {'passed': True, 'rows': len(rows), 'anchors': len(anchors), 'files_sha256': files,
                'expert_state_unchanged': True, 'labels_used_for_features': False, 'test_used_for_normalization': False,
                'elapsed_seconds_this_attempt': time.monotonic() - started,
                'source_expert_forward_passes_per_anchor': 0 if feature_only else 6,
                'extra_B0_forward_passes_per_anchor_for_transfer': 3 if 'B0' in models else 0,
                'full_raw_expert_replay': replay})
    common.event('feature_cache_completed', role=role, images=len(rows), anchors=len(anchors))
    del arrays, models, batches
    gc.collect()
    torch.cuda.empty_cache()


def replay_preflight():
    base.bridge.current.setup()
    results = []
    for role in ('dev', 'test'):
        rows = rows_for(role)[:8]
        batches = DataLoader(Views(rows, ('raw',), probes=False), batch_size=4, num_workers=0)
        for name in ('GJ', 'FR', 'B0'):
            model = expert(name)
            from evidence_v9_existing import location
            if name == 'GJ':
                from competition_candidate_b0_fr18 import INPUTS
                path = ROOT / INPUTS[f'GJ_{role}']
            else:
                path = location('FR18' if name == 'FR' else 'B0', role)
            expected = {row['image_id']: float(row['logit']) for row in common.read_rows(path)}
            observed = []
            with base.bridge.inference_settings(), torch.inference_mode():
                for indices, images in batches:
                    observed.extend(model(base.normalized(images[:, 0].cuda().float() / 255)).flatten().cpu().tolist())
            maximum = max(abs(value - expected[row['image_id']]) for row, value in zip(rows, observed))
            common.require(maximum <= 1e-4, 'Original expert FP32 replay failed')
            results.append({'role': role, 'expert': name, 'images': 8, 'max_logit_error': maximum})
            del model
    common.save(STATE / 'cache/preflight.json', {'passed': True, 'checks': results, 'test_BN_updated': False})
    common.event('expert_replay_preflight_passed', comparisons=len(results))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--roles', nargs='+', default=['gate_fit', 'dev', 'test', 'fit_real', 'boundary'])
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    base.bridge.current.setup()
    common.audit_roles()
    if not (STATE / 'cache/preflight.json').exists():
        replay_preflight()
    if not args.preflight_only:
        stop, worker = common.start_monitor()
        try:
            for role in args.roles:
                cache_role(role)
        finally:
            stop.set()
            worker.join(timeout=2)


if __name__ == '__main__':
    main()

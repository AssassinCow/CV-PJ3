import argparse
import gc

import numpy as np
import torch
from torch import nn
from torch.nn import functional
from torch.utils.data import DataLoader

import evidence_v9_common as common
import mechanism_v8 as base
from evidence_v9_cache import ANCHORS, Views
from evidence_v9_existing import location, fuse
from evidence_v9_models import local_reference_detector
from competition_candidate_b0_fr18 import metrics


ROOT, STATE = common.ROOT, common.STATE


def model_for(name, kind='raw', block=None):
    if name == 'LMR':
        model = local_reference_detector()
        path = ROOT / f'runs/R9_LMR68_s17/checkpoints/{kind}/epoch{block:03d}.pt'
    elif name == 'M1':
        model = base.pool.model_for('M1')
        path = location('M1', 'checkpoint')
    elif name in ('FR18', 'FR10', 'FRB26'):
        from architecture_methods_models_v1 import Ferret
        model = base.model_for('FRB68') if name == 'FRB26' else Ferret()
        path = location(name, 'checkpoint')
    else:
        model = base.shared.PhaseNPR()
        path = location(name, 'checkpoint')
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=False)['model'], strict=True)
    return model.cuda().eval().requires_grad_(False), path


def median_reference(images, center, padding):
    outputs = []
    for selected in images.split(2):
        padded = functional.pad(selected - padding, (1, 1, 1, 1)) + padding
        patches = functional.unfold(padded, kernel_size=3).reshape(len(selected), 3, 9, -1)
        patches[:, :, 4] = center.reshape(1, 3, 1)
        outputs.append(patches.median(dim=2).values.reshape_as(selected))
    return torch.cat(outputs)


def backend(model, residual, name):
    if name in ('B0', 'B0_EMA', 'B0_28'):
        features = model.maxpool(model.relu(model.bn1(model.conv1(residual * (2 / 3)))))
        return model.fc1(model.avgpool(model.layer2(model.layer1(features))).flatten(1)).flatten()
    if name == 'M1':
        return model.fc1(model.avgpool(model.features(residual)).flatten(1)).flatten()
    features = model.feature(model.cbr2(model.cbr1(residual)))
    return model.logit(model.avg_pool(features).flatten(1)).flatten()


def metric_rows(rows):
    return base.shared.independent_metrics(rows)


def panels():
    complete = STATE / 'existing/processing_verification.json'
    if complete.exists():
        return
    selected = base.subset(common.role_rows('dev'), 128)
    inputs = {}
    for name in ('B0', 'B0_EMA', 'B0_28', 'M1', 'FR18', 'FR10', 'FRB26'):
        file = STATE / f'existing/processing/{name}.csv'
        if file.exists():
            inputs[name] = base.shared.numeric(common.read_rows(file))
            continue
        model, path = model_for(name)
        batches = DataLoader(Views(selected, ANCHORS, probes=False), batch_size=4, num_workers=1, persistent_workers=True)
        rows = []
        with base.bridge.inference_settings(), torch.inference_mode():
            for indices, pixels in batches:
                logits = model(base.normalized(pixels[:, 0].cuda().float() / 255)).flatten().cpu()
                for index, value in zip(indices.tolist(), logits.tolist()):
                    image_index, condition = divmod(index, len(ANCHORS))
                    rows.append({'image_id': selected[image_index]['image_id'], 'label': int(selected[image_index]['label']),
                                 'condition': ANCHORS[condition], 'logit': value,
                                 'probability': float(torch.tensor(value, dtype=torch.float64).sigmoid()), 'prediction': int(value >= 0)})
        inputs[name] = rows
        common.table(file, rows)
        del model, batches
        gc.collect()
        torch.cuda.empty_cache()
    summary = []
    pairs = {'S784': ('B0', 'FR18'), 'P1': ('B0_EMA', 'FR18'), 'P2': ('B0', 'M1'),
             'P3': ('B0', 'FR10'), 'P4': ('B0', 'FRB26'), 'P5': ('B0_28',)}
    for identity, experts in pairs.items():
        all_rows = []
        for condition in ANCHORS:
            groups = [{row['image_id']: row for row in inputs[name] if row['condition'] == condition} for name in experts]
            values = fuse(*groups) if len(groups) == 2 else list(groups[0].values())
            values = [{**row, 'condition': condition} for row in values]
            all_rows.extend(values)
            summary.append({'candidate': identity, 'condition': condition, **metric_rows(values)})
        common.table(STATE / f'existing/{identity}/processing_predictions.csv', all_rows)
    common.table(STATE / 'existing/processing_summary.csv', summary)
    common.save(complete, {'passed': True, 'images_per_condition': 256, 'conditions': list(ANCHORS), 'matching_geometry': 'native512',
                'prediction_sha256': {name: common.digest(STATE / f'existing/processing/{name}.csv') for name in inputs}})
    common.event('existing_processing_panel_completed', candidates=5)


def photometric(name, kind='raw', block=None):
    folder = STATE / 'diagnostics' / (name if name != 'LMR' else f'LMR_{kind}_{block:03d}')
    if (folder / 'photometric_verification.json').exists():
        return
    model, path = model_for(name, kind, block)
    checkpoint_hash = common.digest(path)
    all_summary = []
    for role in ('train', 'dev'):
        selected = base.subset(common.role_rows(role), 128)
        batches = DataLoader(Views(selected, ('raw',), probes=False), batch_size=4, num_workers=1, persistent_workers=True)
        results = []
        with base.bridge.inference_settings(), torch.inference_mode():
            for indices, pixels in batches:
                images = pixels[:, 0].cuda().float() / 255
                original = base.normalized(images)
                if name == 'B0':
                    residual = base.shared.PhaseNPR.residual(original)
                elif name == 'M1':
                    residual = original - model.median(original)
                else:
                    residual = original - model.lpd(original)
                first = backend(model, residual, name)
                for brightness in (0., .05, .1):
                    transformed = base.normalized(.9 * images + brightness)
                    mean = images.new_tensor([.485, .456, .406]).reshape(1, 3, 1, 1)
                    std = images.new_tensor([.229, .224, .225]).reshape(1, 3, 1, 1)
                    offset = ((.9 * mean + brightness) - mean) / std
                    modes = ('fixed',) if name in ('B0', 'LMR') else ('fixed', 'center_compensated', 'center_and_padding_compensated')
                    for mode in modes:
                        if name == 'B0':
                            new_residual = base.shared.PhaseNPR.residual(transformed)
                        elif name == 'LMR':
                            new_residual = transformed - model.lpd(transformed)
                        else:
                            center = torch.zeros_like(offset) if mode == 'fixed' else offset
                            padding = offset if mode == 'center_and_padding_compensated' else torch.zeros_like(offset)
                            new_residual = transformed - median_reference(transformed, center, padding)
                        interior = float((new_residual[:, :, 1:-1, 1:-1] - .9 * residual[:, :, 1:-1, 1:-1]).abs().max())
                        full = float((new_residual - .9 * residual).abs().max())
                        if mode != 'fixed' or name in ('B0', 'LMR'):
                            common.require(interior < 1e-5, 'Analytic compensation interior identity failed')
                        if mode == 'center_and_padding_compensated' or name == 'B0':
                            common.require(full < 1e-5, 'Analytic padding compensation identity failed')
                        after = backend(model, new_residual, name).cpu().tolist()
                        for index, original_logit, value in zip(indices.tolist(), first.cpu().tolist(), after):
                            item = selected[index]
                            results.append({'image_id': item['image_id'], 'label': int(item['label']), 'brightness': brightness,
                                            'mode': mode, 'logit': value, 'original_logit': original_logit,
                                            'logit_change': value - original_logit, 'prediction': int(value >= 0),
                                            'probability': float(torch.tensor(value, dtype=torch.float64).sigmoid()),
                                            'interior_identity_max_error_batch': interior, 'full_identity_max_error_batch': full})
        common.table(folder / f'photometric_{role}.csv', results)
        for brightness in (0., .05, .1):
            for mode in dict.fromkeys(row['mode'] for row in results):
                values = [row for row in results if row['brightness'] == brightness and row['mode'] == mode]
                means = [np.mean([row['logit_change'] for row in values if row['label'] == label]) for label in (0, 1)]
                all_summary.append({'model': name, 'role': role, 'block': block, 'brightness': brightness, 'mode': mode,
                                    'common_drift': float((means[0] + means[1]) / 2), 'separation_change': float(means[1] - means[0]), **metric_rows(values)})
        del batches
    common.table(folder / 'photometric_summary.csv', all_summary)
    common.save(folder / 'photometric_verification.json', {'passed': True, 'checkpoint_sha256': checkpoint_hash,
                'test_images_used': False, 'interpolation_or_clipping': False, 'fit_images': 256, 'dev_images': 256})
    del model
    gc.collect()
    torch.cuda.empty_cache()


def phase():
    folder = STATE / 'diagnostics/phase'
    if (folder / 'verification.json').exists():
        return
    model, path = model_for('B0')
    summaries = []
    for role in ('train', 'dev'):
        selected = base.subset(common.role_rows(role), 128)
        batches = DataLoader(Views(selected, ('raw',), probes=False), batch_size=4, num_workers=1, persistent_workers=True)
        results = []
        with base.bridge.inference_settings(), torch.inference_mode():
            for indices, pixels in batches:
                source = base.normalized(pixels[:, 0].cuda().float() / 255)
                common_region = source[:, :, 2:510, 2:510]
                coordinates = torch.arange(2, 510, device=source.device)
                logits, residuals = [], []
                for row_phase, column_phase in ((0, 0), (0, 1), (1, 0), (1, 1)):
                    row_indices = row_phase + 2 * torch.div(coordinates - row_phase, 2, rounding_mode='floor')
                    column_indices = column_phase + 2 * torch.div(coordinates - column_phase, 2, rounding_mode='floor')
                    common.require(int(row_indices.min()) >= 0 and int(row_indices.max()) < 512, 'Phase reference out of image')
                    residual = common_region - source[:, :, row_indices[:, None], column_indices[None, :]]
                    residuals.append(residual)
                    logits.append(backend(model, residual, 'B0').cpu().tolist())
                for phase_index, values in enumerate(logits):
                    delta = (residuals[phase_index] - residuals[0]).abs().flatten(1).mean(1).cpu().tolist()
                    for offset, index in enumerate(indices.tolist()):
                        item, value = selected[index], values[offset]
                        results.append({'image_id': item['image_id'], 'label': int(item['label']), 'phase': phase_index,
                                        'logit': value, 'probability': float(torch.tensor(value, dtype=torch.float64).sigmoid()),
                                        'prediction': int(value >= 0), 'logit_change_vs_phase0': value - logits[0][offset],
                                        'residual_L1_change_vs_phase0': delta[offset], 'output_height': 508, 'output_width': 508})
        common.table(folder / f'{role}.csv', results)
        for phase_index in range(4):
            values = [row for row in results if row['phase'] == phase_index]
            summaries.append({'role': role, 'phase': phase_index, **metric_rows(values)})
        del batches
    common.table(folder / 'summary.csv', summaries)
    common.save(folder / 'verification.json', {'passed': True, 'checkpoint_sha256': common.digest(path), 'same_region_all_phases': [2, 510, 2, 510],
                'test_used': False, 'interpolation': 0, 'padding': 0, 'official_submission_generated': False})
    del model
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stages', nargs='+', default=['panels', 'photometric', 'phase', 'LMR'])
    args = parser.parse_args()
    base.bridge.current.setup()
    stop, worker = common.start_monitor()
    try:
        for stage in args.stages:
            common.status('diagnostics', stage=stage)
            if stage == 'panels':
                panels()
            elif stage == 'photometric':
                for name in ('B0', 'M1', 'FR18', 'FRB26'):
                    photometric(name)
            elif stage == 'phase':
                phase()
            elif stage == 'LMR':
                for block in (20, 34, 40):
                    photometric('LMR', block=block)
    finally:
        stop.set()
        worker.join(timeout=2)


if __name__ == '__main__':
    main()

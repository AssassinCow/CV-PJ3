from collections import Counter
import gc
import hashlib
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import numpy as np
from PIL import Image
import torch

from normalization_v20 import common as shared
from normalization_v20.analysis import checkpoint_path, prediction_path, predictions, reference
from normalization_v20.calibration import CACHE, RESIDUALS, manifest
from normalization_v20.data import TrainingImages, normalized
from src.data import to_tensor


def audit():
    shared.verify()
    completion = shared.load(shared.STATE / 'completion.json')
    shared.require(completion['completed_and_delivered'], 'V20 queue has not finished')
    ownership = []
    for path in (shared.STATE / 'roles').glob('*.csv'):
        if path.stem == 'test1000':
            continue
        original = shared.old.STATE / 'roles' / path.name
        shared.require(shared.digest(path) == shared.digest(original), 'Role changed after V19: ' + path.name)
        ownership.append({'role': path.stem, 'sha256': shared.digest(path), 'images': len(shared.read_rows(path))})
    checkpoint_audits = []
    for attempt in shared.load(shared.STATE / 'budget.json')['attempts']:
        name = attempt['name']
        folder = shared.run_path(name)
        history = shared.load(folder / 'history.json')
        shared.require(len(history) == 40, 'Incomplete V20 history')
        shared.require(len(list((folder / 'checkpoints/raw').glob('block*.pt'))) == 40, 'Ordinary checkpoint inventory')
        shared.require(not (folder / 'checkpoints/ema').exists(), 'Unexpected new EMA directory')
        for row in history:
            path = checkpoint_path(name, row['block'])
            shared.require(shared.digest(path) == row['checkpoint_sha256'], 'Checkpoint hash differs from block history')
            saved = torch.load(path, map_location='cpu', weights_only=False)
            shared.require(saved['kind'] == 'raw' and saved['global_step'] == row['block'] * 175, 'Checkpoint identity mismatch')
            shared.require(all(bool(torch.isfinite(value).all()) for value in saved['model'].values() if value.is_floating_point()), 'Nonfinite checkpoint')
        checkpoint_audits.append({'name': name, 'ordinary_checkpoints': 40, 'hashes_and_steps_passed': True, 'finite_parameters_and_buffers': True})
    calibrated = []
    for path in sorted((shared.STATE / 'derived').glob('*/block*.pt')):
        saved = torch.load(path, map_location='cpu', weights_only=False)
        origin = shared.ROOT / saved['source_checkpoint']
        shared.require(shared.digest(origin) == saved['source_sha256'], 'Calibration parent changed')
        original = torch.load(origin, map_location='cpu', weights_only=False)
        changed = [name for name in saved['model'] if not torch.equal(saved['model'][name], original['model'][name])]
        shared.require(all(name.endswith(('running_mean', 'running_var', 'num_batches_tracked')) for name in changed), 'Calibration changed parameters')
        shared.require(len(saved['calibration']['observations']) == 12, 'Missing calibration layer')
        calibrated.append({'name': path.parent.name, 'block': saved['block'], 'source_sha256': saved['source_sha256'],
                           'checkpoint_sha256': shared.digest(path), 'changed_buffer_tensors': len(changed),
                           'parameter_tensors_identical': True, 'seconds': saved['calibration']['seconds']})
    records = manifest()
    encoded = np.load(CACHE / 'encoded_uint8.npy', mmap_mode='r')
    pixel_hashes = {row['image_id']: row['encoded_pixel_sha256'] for row in shared.read_rows(CACHE / 'pixel_hashes.csv')}
    for row in records:
        shared.require(hashlib.sha256(encoded[row['index']].tobytes()).hexdigest() == pixel_hashes[row['image_id']], 'Encoded cache readback digest mismatch')
    quotas = []
    for role in ('fit6800', 'fit_F1024', 'fit_F128'):
        identities = {row['image_id'] for row in shared.role(role)}
        for label in (0, 1):
            subset = [row for row in records if row['image_id'] in identities and row['label'] == label]
            for field in ('chain', 'quality', 'kernel'):
                quotas.extend({'role': role, 'label': label, 'field': field, 'value': value, 'count': count,
                               'class_images': len(subset), 'fraction': count / len(subset)}
                              for value, count in Counter(row[field] for row in subset).items())
    shared.table(CACHE / 'actual_fold_quotas.csv', quotas)
    residuals = np.load(RESIDUALS, mmap_mode='r')
    config = shared.configuration('GN_F0_s17')
    dataset = TrainingImages(shared.role('fit6800'), config)
    from architecture_methods_models_v1 import MaskMedianValues
    operator = MaskMedianValues().cuda().eval()
    errors = []
    selected = sorted(records, key=lambda row: hashlib.sha256(('V20-cache-replay|' + row['image_id']).encode()).hexdigest())[:16]
    with torch.inference_mode():
        for row in selected:
            native = dataset._image(row['index'])
            if row['flipped']:
                native = native.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            images = [native, Image.fromarray(np.array(encoded[row['index']], copy=True))]
            for view, image in enumerate(images):
                values = normalized(to_tensor(image)[None].cuda())
                online = (values - operator(values)).cpu().numpy()[0]
                error = float(np.abs(online - residuals[row['index'], view]).max())
                shared.require(error == 0., 'FP32 cached residual differs from online operator')
                errors.append({'image_id': row['image_id'], 'view': view, 'maximum_absolute_error': error})
    shared.table(shared.STATE / 'synthesis/calibration_resource_audit.csv', calibrated)
    shared.save(shared.STATE / 'checks/final_independent_audit.json', {
        'passed': True, 'at': shared.timestamp(), 'roles': ownership, 'checkpoints': checkpoint_audits,
        'calibrations': calibrated, 'encoded_cache_readback_images': len(records),
        'FP32_online_residual_checks': errors, 'script_sha256': shared.digest(Path(__file__)),
        'new_optimizer_updates': 0, 'new_test_predictions': 0})
    del operator, dataset, residuals, encoded
    gc.collect()
    torch.cuda.empty_cache()


def subgroup_tables():
    records = []
    members = {row['image_id']: row for row in shared.role('select600')}
    for attempt in shared.load(shared.STATE / 'budget.json')['attempts']:
        name = attempt['name']
        for block in (15, 35, 40):
            for branch in ('native', 'encoded') if name.startswith('AE_') else ('native',):
                source = shared.run_path(name) / ('select/' + branch) / ('block%03d.csv' % block)
                values = shared.numeric(shared.read_rows(source))
                for size in ('128x128', '256x256', '512x512', '1024x1024'):
                    selected = [row for row in values if row['label'] == 1 and members[row['image_id']]['historical_size'] == size]
                    records.append({'name': name, 'block': block, 'branch': branch, 'historical_size': size,
                                    'AI_images': len(selected), 'AI_recall': np.mean([row['prediction'] for row in selected]) if selected else None})
    shared.table(shared.STATE / 'synthesis/historical_size_AI_recall.csv', records)


def final_tables():
    comparisons = shared.read_rows(shared.STATE / 'synthesis/three_route_comparison.csv')
    distributions = shared.read_rows(shared.STATE / 'synthesis/test_distribution_by_branch.csv')
    lookup = {(row['name'], int(row['block']), row['branch']): row for row in distributions}
    for row in comparisons:
        block = int(row['block'])
        if row.get('missing') != 'True':
            row.update(original_exposures=block * 5600, optimizer_updates=block * 175,
                       view_exposures=block * 5600 * (2 if row['name'].startswith(('AE_', 'P00_')) else 1),
                       training_parameter_count=int(row['parameters']), deployed_parameter_count=126289)
        key = (row['name'], int(row['block']), row['branch'])
        if key in lookup:
            row.update(test_predicted_AI=lookup[key]['predicted_AI'], test_predicted_Real=lookup[key]['predicted_Real'])
    shared.table(shared.STATE / 'synthesis/three_route_comparison_with_test.csv', comparisons)
    shared.save(shared.STATE / 'synthesis/table_audit_notes.json', {
        'source_table_preserved': 'synthesis/three_route_comparison.csv',
        'audited_table': 'synthesis/three_route_comparison_with_test.csv',
        'cost_correction': 'Checkpoint block35 uses 6125 updates and 196000 originals; block40 uses 7000 and 224000. Paired view cost is twice originals.',
        'AuxBN_parameters': '128305 training parameters; 126289 when keeping only the fixed encoded inference branch',
        'test_join_keys': ['name', 'block', 'branch'], 'unmeasured_test_cells': 'empty',
        'candidate_selection_unchanged': True})
    raw_curves = []
    for attempt in shared.load(shared.STATE / 'budget.json')['attempts']:
        for row in shared.load(shared.run_path(attempt['name']) / 'history.json'):
            for branch, metrics in row['branches'].items():
                raw_curves.append({'name': attempt['name'], 'block': row['block'], 'branch': branch,
                                   'train_BCE': row['train_BCE'], 'train_accuracy': row['train_accuracy'],
                                   'select_BCE': metrics['bce'], 'select_accuracy': metrics['accuracy'],
                                   'select_real_recall': metrics['real_recall'], 'select_AI_recall': metrics['AI_recall'],
                                   'select_AUC': metrics['auc'], 'learning_rate': row['learning_rate'],
                                   'data_wait_seconds': row['data_wait_seconds'], 'seconds': row['seconds']})
    shared.table(shared.STATE / 'synthesis/unsmoothed_training_validation_curves.csv', raw_curves)
    rows = []
    for fold, role in (('F0', 'select600'), ('F1024', 'holdout_F1024_600'), ('F128', 'holdout_F128_600')):
        names = ['FS_' + fold, 'FS_' + fold + '_R_M']
        if fold == 'F0':
            names += ['GN_F0_s17', 'AE_F0']
        elif fold == 'F128':
            names += ['GN_F128_s17', 'AE_F128_s17']
        else:
            names += ['GN_F1024_s17', 'AE_F1024']
        for name in names:
            if name.startswith('AE_'):
                branch = 'encoded'
            else:
                branch = 'native'
            if '_R_M' in name and fold == 'F1024':
                continue
            earlier = predictions(name, 39, role, ('A_raw',), branch)
            later = predictions(name, 40, role, ('A_raw',), branch)
            left = {row['image_id']: row for row in earlier}
            shared.require(set(left) == {row['image_id'] for row in later}, 'Sensitivity ID mismatch')
            metrics0, metrics1 = shared.metrics(earlier), shared.metrics(later)
            rows.append({'name': name, 'fold': fold, 'branch': branch, 'from_block': 39, 'to_block': 40,
                         'from_BA': metrics0['balanced_accuracy'], 'to_BA': metrics1['balanced_accuracy'],
                         'from_AUC': metrics0['auc'], 'to_AUC': metrics1['auc'],
                         'real_to_AI': sum(left[row['image_id']]['prediction'] == 0 and row['prediction'] == 1 for row in later),
                         'AI_to_real': sum(left[row['image_id']]['prediction'] == 1 and row['prediction'] == 0 for row in later),
                         'corrected': sum(left[row['image_id']]['prediction'] != row['label'] and row['prediction'] == row['label'] for row in later),
                         'damaged': sum(left[row['image_id']]['prediction'] == row['label'] and row['prediction'] != row['label'] for row in later)})
    shared.table(shared.STATE / 'synthesis/block039_040_sensitivity.csv', rows)


def figures():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot
    values = shared.read_rows(shared.STATE / 'synthesis/three_route_comparison.csv')
    figure, axes = pyplot.subplots(1, 3, figsize=(14, 4), layout='constrained')
    for axis, fold in zip(axes, ('F0', 'F1024', 'F128')):
        subset = [row for row in values if row['fold'] == fold and int(row['block']) == 40 and row.get('U_AUC') not in (None, '')]
        labels = [row['name'].replace('_' + fold, '').replace('_s17', '') for row in subset]
        axis.plot([float(row['U_AUC']) for row in subset], range(len(subset)), 'o', color='#0072B2', label='U AUC')
        axis.plot([float(row['U_BA']) for row in subset], range(len(subset)), 's', color='#D55E00', label='U BA')
        axis.set(yticks=range(len(subset)), yticklabels=labels, xlim=(.4, 1.), title=fold + '; fixed block40', xlabel='Metric (same scale)')
        axis.grid(alpha=.2)
        axis.legend(fontsize=8)
    figure.savefig(shared.STATE / 'figures/three_route_fixed40.png', dpi=160)
    figure.savefig(shared.STATE / 'figures/three_route_fixed40.pdf')
    pyplot.close(figure)
    for attempt in shared.load(shared.STATE / 'budget.json')['attempts']:
        name = attempt['name']
        history = shared.load(shared.run_path(name) / 'history.json')
        blocks = [row['block'] for row in history]
        figure, axes = pyplot.subplots(1, 3, figsize=(13, 4), layout='constrained')
        axes[0].plot(blocks, [row['train_BCE'] for row in history], '--', color='black', label='Augmented train BCE')
        axes[1].plot(blocks, [row['train_accuracy'] for row in history], '--', color='black', label='Augmented train accuracy')
        for branch, color, style, marker in (('native', '#0072B2', '-', 'o'), ('encoded', '#D55E00', ':', 's')):
            if branch not in history[-1]['branches']:
                continue
            axes[0].plot(blocks, [row['branches'][branch]['bce'] for row in history], style, color=color, label='Select600 ' + branch + ' BCE')
            axes[1].plot(blocks, [row['branches'][branch]['accuracy'] for row in history], style, color=color, label='Select600 ' + branch)
            selected = [row for row in history if row['processing']]
            axes[2].plot([row['block'] for row in selected], [np.mean([row['processing'][branch][condition]['auc'] for condition in shared.UNSEEN]) for row in selected],
                         linestyle='none', marker=marker, color=color, label='Select600 U AUC ' + branch)
        for axis in axes:
            axis.set_xlabel('175-update block')
            axis.legend(fontsize=7)
            axis.grid(alpha=.2)
        figure.suptitle(name + '; unsmoothed; Select600 is not proxy holdout')
        figure.savefig(shared.STATE / 'figures' / (name + '_all_branches.png'), dpi=160)
        figure.savefig(shared.STATE / 'figures' / (name + '_all_branches.pdf'))
        pyplot.close(figure)
    shared.save(shared.STATE / 'figures/provenance.json', {'publisher_requirements': 'not specified; provisional general figures',
                'source_tables': ['synthesis/three_route_comparison.csv', 'synthesis/unsmoothed_training_validation_curves.csv', 'synthesis/test_distribution_by_branch.csv'],
                'smoothing': False, 'proxy_folds_already_explored': True, 'single_seed': True,
                'test_counts_not_accuracy': True, 'missing_cells_not_filled': True})


def main():
    shared.setup(17)
    audit()
    subgroup_tables()
    final_tables()
    figures()
    shared.save(shared.STATE / 'delivery/finalized.json', {'completed': True, 'at': shared.timestamp(),
                'independent_audit_passed': True, 'script_sha256': shared.digest(Path(__file__))})
    shared.event('final_delivery_audit_complete')


if __name__ == '__main__':
    main()

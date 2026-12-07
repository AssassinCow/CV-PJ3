import gc
import hashlib
import json
import math

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
import torch

from domain_v15 import common as shared
from domain_v15.diagnostics import cached, membership
from domain_v15.models import model_for
from domain_v15.runner import scales_for
from pyramid_v14.review import aligned, bootstrap_mean_auc, fuse


def checkpoint_model(variant, block):
    path = shared.run_path(variant) / f'checkpoints/raw/block{block:03d}.pt'
    saved = torch.load(path, map_location='cpu', weights_only=False)
    scales = shared.load(shared.run_path(variant) / 'band_scales.json')['scales'] if shared.recipe(variant) == 'E2' else None
    model = model_for(variant, scales).cuda().eval().requires_grad_(False)
    model.load_state_dict(saved['model'], strict=True)
    return model, path


def reference_prediction(name, block, members, condition):
    if name == 'S784':
        return fuse(reference_prediction('B0', 40, members, condition), reference_prediction('FR18', 18, members, condition))
    if name == 'FR18':
        return cached(name, members, condition)
    folder = shared.STATE / 'comparisons' / name / f'block{block:03d}' / membership(members)
    path = folder / (condition + '.csv')
    if path.exists():
        receipt = shared.load(path.with_suffix('.json'))
        shared.require(receipt['prediction_sha256'] == shared.digest(path), 'Comparison cache changed')
        return shared.numeric(shared.read_rows(path))
    if name in ('B0', 'D0'):
        if condition == 'A_raw':
            archive = shared.ROOT / (f'runs/P68_B0_s17/dev/raw/epoch{block:03d}.csv' if name == 'B0' else f'runs/V12_D0_s17/dev/raw/epoch{block:03d}.csv')
            if archive.exists():
                mapping = {row['image_id']: row for row in shared.numeric(shared.read_rows(archive))}
                if all(row['image_id'] in mapping for row in members):
                    values = [{**mapping[row['image_id']], 'condition': condition} for row in members]
                    checkpoint = shared.ROOT / (f'runs/P68_B0_s17/checkpoints/raw/epoch{block:03d}.pt' if name == 'B0' else f'runs/V12_D0_s17/checkpoints/raw/epoch{block:03d}.pt')
                    shared.table(path, values)
                    shared.save(path.with_suffix('.json'), {'checkpoint_sha256': shared.digest(checkpoint), 'prediction_sha256': shared.digest(path), 'reused': True})
                    return values
        from training_pool_v7 import Baseline
        model = Baseline().cuda().eval().requires_grad_(False)
        checkpoint = shared.ROOT / (f'runs/P68_B0_s17/checkpoints/raw/epoch{block:03d}.pt' if name == 'B0' else f'runs/V12_D0_s17/checkpoints/raw/epoch{block:03d}.pt')
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=False)['model'], strict=True)
    else:
        model, checkpoint = checkpoint_model(name, block)
    shared.status('reference_evaluation', asset=name, block=block, condition=condition, images=len(members))
    values = shared.predict(model, shared.loader(shared.EvaluationImages(members, condition)))
    shared.table(path, values)
    shared.save(path.with_suffix('.json'), {'checkpoint_sha256': shared.digest(checkpoint), 'prediction_sha256': shared.digest(path), 'reused': False})
    del model
    gc.collect(); torch.cuda.empty_cache()
    return values


def candidates(variant):
    path = shared.STATE / 'delivery' / variant / 'selection_freeze.json'
    if path.exists():
        return shared.load(path)['candidates']
    history = shared.load(shared.run_path(variant) / 'history.json')
    shared.require(len(history) == 40, 'Cannot select incomplete trajectory')
    native = min(history, key=lambda row: (row['selection']['bce'], row['block']))
    definitions = [('native_BCE_best', native),
                   ('early5to20', min(history[4:20], key=lambda row: (row['selection']['bce'], row['block']))),
                   ('matched35', history[34])]
    accuracy = max(history, key=lambda row: (row['selection']['accuracy'], -row['selection']['bce'], -row['block']))
    if accuracy['selection']['accuracy'] > native['selection']['accuracy']:
        definitions.append(('native_accuracy_best', accuracy))
    eligible = [row for row in history if row['processing'] and row['selection']['balanced_accuracy'] >= .90 and row['selection']['auc'] >= .95]
    if eligible:
        robust = max(eligible, key=lambda row: (np.mean([row['processing'][condition]['auc'] for condition in shared.PRESSURE]),
                     min(row['processing'][condition]['balanced_accuracy'] for condition in shared.PRESSURE),
                     -row['selection']['bce'], -row['block']))
        definitions.append(('processing_AUC_best', robust))
    selected = {}
    for role, record in definitions:
        item = selected.setdefault(record['block'], {'block': record['block'], 'kind': 'raw', 'roles': [],
                    'selection': record['selection'], 'checkpoint_sha256': record['checkpoint_sha256']})
        item['roles'].append(role)
    shared.require(len(selected) <= 5, 'Candidate role count exceeded')
    shared.freeze(path, {'variant': variant, 'candidates': list(selected.values()), 'at': shared.timestamp(),
                  'selection_role': 'select600', 'test_cal_target_used_for_selection': False,
                  'threshold': .5, 'EMA': False, 'processing_best_missing': not bool(eligible)})
    return list(selected.values())


def curves(variant):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot
    history = shared.load(shared.run_path(variant) / 'history.json')
    destination = shared.STATE / 'figures'
    destination.mkdir(exist_ok=True)
    with pyplot.rc_context({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42}):
        figure, axes = pyplot.subplots(1, 3, figsize=(12, 3.5), layout='constrained')
        blocks = [row['block'] for row in history]
        axes[0].plot(blocks, [row['train_BCE'] for row in history], ':', color='gray', label='Augmented train hard BCE')
        axes[1].plot(blocks, [row['train_accuracy'] for row in history], ':', color='gray', label='Augmented train')
        for axis, key in zip(axes, ('bce', 'accuracy', 'auc')):
            axis.plot(blocks, [row['selection'][key] for row in history], color='#0072B2', label='Raw selection600')
            axis.set_xlabel('175-update block'); axis.set_title(key); axis.legend()
        figure.suptitle('V15 ' + variant + '; ordinary weights; unsmoothed; training inputs differ')
        figure.savefig(destination / (variant + '.png'), dpi=120)
        figure.savefig(destination / (variant + '.pdf'))
        pyplot.close(figure)


def submission(path, rows):
    template = shared.read_rows(shared.base.bridge.current.DATA / 'sample_submission.csv')
    mapping = {row['image_id']: row for row in rows}
    shared.require(len(rows) == 1000 and set(mapping) == {row['image_id'] for row in template}, 'Official submission identities')
    shared.table(path, [{'image_id': row['image_id'], 'label': int(mapping[row['image_id']]['probability'] >= .5)} for row in template])
    return {'submission': str(path.relative_to(shared.ROOT)), 'sha256': shared.digest(path),
            'predicted_AI': sum(int(row['probability'] >= .5) for row in rows), 'competition_accuracy': None}


def review(variant):
    destination = shared.STATE / 'delivery' / variant
    proof = destination / 'verification.json'
    if proof.exists():
        shared.require(shared.load(proof)['passed'], 'Invalid review receipt')
        return
    items = candidates(variant)
    frozen_blocks = {item['block'] for item in items}
    replays, submissions = [], []
    fit = shared.role(shared.fit_role(variant))
    fit_panel = sum([sorted([row for row in fit if row['label'] == label],
                           key=lambda row: hashlib.sha256(('V15-fit-diagnostic|' + row['image_id']).encode()).hexdigest())[:128]
                    for label in ('0', '1')], [])
    for block in sorted(frozen_blocks | {40}):
        shared.status('candidate_replay', variant=variant, block=block)
        model, checkpoint = checkpoint_model(variant, block)
        original_hash = shared.base.bridge.legacy.state_hash(model)
        folder = destination / f'raw_block{block:03d}'
        expected = shared.numeric(shared.read_rows(shared.run_path(variant) / f'select/raw/block{block:03d}.csv'))
        repeated = shared.predict(model, shared.loader(shared.EvaluationImages(shared.role('select600'), 'A_raw')))
        maximum = max(abs(left['logit'] - right['logit']) for left, right in zip(expected, repeated))
        shared.require(maximum == 0, 'Independent FP32 replay differs')
        shared.table(folder / 'selection_replay.csv', repeated)
        replays.append({'block': block, 'maximum_logit_error': maximum})
        if block in frozen_blocks:
            native = shared.predict(model, shared.loader(shared.EvaluationImages(shared.role('dev1200'), 'A_raw')))
            shared.table(folder / 'dev1200.csv', native)
            shared.table(folder / 'dev_groups.csv', shared.group_metrics(native))
            summaries = []
            for condition in shared.DAILY + shared.BOUNDARIES:
                shared.status('frozen_conditions', variant=variant, block=block, condition=condition)
                values = shared.predict(model, shared.loader(shared.EvaluationImages(shared.role('select_panel256'), condition)))
                shared.table(folder / 'conditions' / (condition + '.csv'), values)
                summaries.append({'condition': condition, **shared.metrics(values)})
            shared.table(folder / 'processing_summary.csv', summaries)
            diagnostic = shared.predict(model, shared.loader(shared.EvaluationImages(fit_panel, 'A_raw')))
            shared.table(folder / 'fit_diagnostic.csv', diagnostic)
            shared.table(folder / 'fit_groups.csv', shared.group_metrics(diagnostic))
        shared.require(original_hash == shared.base.bridge.legacy.state_hash(model), 'Inference modified state')
        del model
        gc.collect(); torch.cuda.empty_cache()
    if submissions:
        shared.table(destination / 'submissions.csv', submissions)
    curves(variant)
    shared.save(proof, {'passed': True, 'variant': variant, 'replays': replays, 'submission_files': len(submissions),
                'test_after_freeze': True, 'transfer_models_test_inferred': False, 'EMA': False})
    refresh_catalog()
    shared.event('review_complete', variant=variant, submissions=len(submissions))


def deliver(variant):
    shared.require(not variant.startswith('T_'), 'Transfer diagnostic does not export test submissions')
    destination = shared.STATE / 'delivery' / variant
    if (destination / 'test_verification.json').exists():
        return
    shared.require(shared.load(destination / 'verification.json')['passed'], 'Offline replay must pass first')
    submissions = []
    for item in candidates(variant):
        block = item['block']
        folder = destination / f'raw_block{block:03d}'
        model, checkpoint = checkpoint_model(variant, block)
        shared.status('frozen_test_inference', variant=variant, block=block)
        tests = shared.predict(model, shared.loader(shared.TestImages()))
        shared.table(folder / 'test_predictions.csv', tests)
        if shared.recipe(variant).startswith('E'):
            partner = shared.numeric(shared.read_rows(shared.ROOT / 'research/competition_feedback_20261129/B0_40_FR18_equal_probability/test_predictions.csv'))
            combined, system = fuse(tests, partner, 1 / 3), 'S784_third'
        else:
            from evidence_v9_existing import location
            partner = shared.numeric(shared.read_rows(location('FR18', 'test')))
            combined, system = fuse(tests, partner), 'FR18_equal'
        for name, values in [('single', tests), (system, combined)]:
            proof = submission(folder / f'submission_V15_{variant}_raw_block{block:03d}_{name}_s17.csv', values)
            submissions.append({'variant': variant, 'kind': 'raw', 'block': block, 'system': name, **proof})
        del model
        gc.collect(); torch.cuda.empty_cache()
    shared.table(destination / 'submissions.csv', submissions)
    shared.save(destination / 'test_verification.json', {'passed': True, 'variant': variant, 'submissions': len(submissions),
                'test_after_all_training_choices_frozen': True, 'threshold': .5, 'EMA': False})
    refresh_catalog()
    shared.event('test_delivery_complete', variant=variant, submission_files=len(submissions))


def refresh_catalog():
    rows = []
    for path in sorted((shared.STATE / 'delivery').glob('*/submissions.csv')):
        rows.extend(shared.read_rows(path))
    if rows:
        shared.table(shared.STATE / 'submission_catalog.csv', rows)


def calibrate(variant, block):
    folder = shared.STATE / 'calibration' / variant / f'block{block:03d}'
    if (folder / 'result.json').exists():
        return
    if variant == 'B0':
        from training_pool_v7 import Baseline
        model = Baseline().cuda().eval().requires_grad_(False)
        path = shared.ROOT / f'runs/P68_B0_s17/checkpoints/raw/epoch{block:03d}.pt'
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=False)['model'])
    else:
        model, path = checkpoint_model(variant, block)
    fitted, checked = [], []
    for role, output in [('cal_fit300', fitted), ('cal_check300', checked)]:
        for condition in ('A_raw',) + shared.PRESSURE:
            shared.status('calibration_diagnostic', variant=variant, block=block, role=role, condition=condition)
            values = shared.predict(model, shared.loader(shared.EvaluationImages(shared.role(role), condition)))
            shared.table(folder / role / (condition + '.csv'), values)
            output.extend(values)
    logits = np.array([row['logit'] for row in fitted])
    labels = np.array([row['label'] for row in fitted])
    weights = np.array([.5 if row['condition'] == 'A_raw' else 1 / 6 for row in fitted]) / 300
    optimized = minimize_scalar(lambda bias: float(np.sum(weights * (np.logaddexp(0, logits + bias) - labels * (logits + bias)))),
                                bounds=(-20, 20), method='bounded')
    bias = float(optimized.x)
    results = []
    for condition in ('A_raw',) + shared.PRESSURE:
        values = [row for row in checked if row['condition'] == condition]
        changed = [{**row, 'logit': row['logit'] + bias, 'probability': float(expit(row['logit'] + bias)),
                    'prediction': int(row['logit'] + bias >= 0)} for row in values]
        before, after = shared.metrics(values), shared.metrics(changed)
        shared.require(before['auc'] == after['auc'], 'Bias calibration changed AUC')
        results.extend([{'condition': condition, 'mode': mode, **metrics} for mode, metrics in [('original', before), ('bias_calibrated', after)]])
    shared.table(folder / 'check_results.csv', results)
    shared.save(folder / 'result.json', {'completed': True, 'variant': variant, 'block': block, 'bias': bias,
                'checkpoint_sha256': shared.digest(path), 'fit_images': 300, 'check_images': 300,
                'calibration_changes_effective_boundary': True, 'deployed_to_test': False,
                'roles_are_historically_reused_development': True, 'optimizer_success': bool(optimized.success)})
    del model
    gc.collect(); torch.cuda.empty_cache()


def transfer_report(variant, parent):
    destination = shared.STATE / 'transfer' / variant
    if (destination / 'result.json').exists():
        return
    blocks = sorted({35, 40} | {row['block'] for row in candidates(variant)})
    fit_ids = {row['image_id'] for row in shared.role(shared.fit_role(variant))}
    target = shared.role('target627')
    shared.require(not fit_ids & {row['image_id'] for row in target}, 'Target leakage')
    results = []
    for block in blocks:
        model, path = checkpoint_model(variant, block)
        for condition in ('A_raw', 'A_pre420', 'A_mid420') + shared.BOUNDARIES[:4]:
            shared.status('transfer_evaluation', variant=variant, block=block, condition=condition)
            values = shared.predict(model, shared.loader(shared.EvaluationImages(target, condition)))
            shared.table(destination / f'raw_block{block:03d}' / (condition + '.csv'), values)
            metrics = shared.metrics(values)
            entry = {'variant': variant, 'block': block, 'condition': condition, **metrics}
            if parent and block in (35, 40):
                reference = reference_prediction(parent, block, target, condition)
                other = shared.metrics(aligned(values, reference))
                entry.update(parent=parent, **{key + '_difference': metrics[key] - other[key] for key in ('auc', 'balanced_accuracy', 'AI_recall', 'real_recall', 'AI_recall_at_FPR10')})
            results.append(entry)
        del model
        gc.collect(); torch.cuda.empty_cache()
    shared.table(destination / 'comparison.csv', results)
    shared.save(destination / 'result.json', {'completed': True, 'variant': variant, 'parent': parent, 'target_images': 627,
                'fit_role': shared.fit_role(variant), 'test_used': False, 'target_used_for_selection': False})

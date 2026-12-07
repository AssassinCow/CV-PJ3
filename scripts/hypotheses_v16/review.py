import gc
import hashlib

import numpy as np
import torch

from domain_v15 import review as previous
from hypotheses_v16 import common as shared
from hypotheses_v16.models import model_for
from pyramid_v14.review import aligned, bootstrap_mean_auc, fuse


def checkpoint_model(variant, block):
    path = shared.run_path(variant) / f'checkpoints/raw/block{block:03d}.pt'
    state = torch.load(path, map_location='cpu', weights_only=False)
    shared.require(state['kind'] == 'raw' and state['config']['EMA'] is False, 'Unexpected weight type')
    model = model_for(variant).cuda().eval().requires_grad_(False)
    model.load_state_dict(state['model'], strict=True)
    return model, path


def reference_prediction(name, block, members, condition):
    if name in ('B1', 'T_B1', 'B0', 'D0', 'S784', 'FR18'):
        return previous.reference_prediction(name, block, members, condition)
    membership = hashlib.sha256('|'.join(row['image_id'] for row in members).encode()).hexdigest()[:20]
    path = shared.STATE / f'comparisons/{name}/block{block:03d}/{membership}/{condition}.csv'
    checkpoint = shared.run_path(name) / f'checkpoints/raw/block{block:03d}.pt'
    if path.exists():
        receipt = shared.load(path.with_suffix('.json'))
        shared.require(receipt['prediction_sha256'] == shared.digest(path) and receipt['checkpoint_sha256'] == shared.digest(checkpoint), 'V16 cache identity mismatch')
        return shared.numeric(shared.read_rows(path))
    native = shared.run_path(name) / f'select/raw/block{block:03d}.csv'
    mapping = {row['image_id']: row for row in shared.numeric(shared.read_rows(native))} if native.exists() and condition == 'A_raw' else {}
    if all(row['image_id'] in mapping for row in members):
        values = [mapping[row['image_id']] for row in members]
    else:
        model, checkpoint = checkpoint_model(name, block)
        shared.status('reference_evaluation', variant=name, block=block, condition=condition, images=len(members))
        values = shared.predict(model, shared.loader(shared.EvaluationImages(members, condition)))
        del model
        gc.collect(); torch.cuda.empty_cache()
    shared.require([row['image_id'] for row in values] == [row['image_id'] for row in members], 'Reference order mismatch')
    shared.table(path, values)
    shared.save(path.with_suffix('.json'), {'checkpoint_sha256': shared.digest(checkpoint), 'prediction_sha256': shared.digest(path)})
    return values


NAMESPACE = {**previous.__dict__, 'shared': shared, 'checkpoint_model': checkpoint_model, 'reference_prediction': reference_prediction}
for NAME in ('candidates', 'curves', 'submission', 'refresh_catalog', 'review', 'calibrate', 'transfer_report'):
    NAMESPACE[NAME] = shared.bind(getattr(previous, NAME), NAMESPACE)
candidates, review, submission, refresh_catalog, transfer_report = [NAMESPACE[name] for name in ('candidates', 'review', 'submission', 'refresh_catalog', 'transfer_report')]


def compare(candidate, parent):
    path = shared.STATE / f'decisions/{candidate}_vs_{parent}.json'
    if path.exists():
        return shared.load(path)
    findings = []
    for block in (35, 40):
        native = reference_prediction(candidate, block, shared.role('select600'), 'A_raw')
        before = reference_prediction(parent, block, shared.role('select600'), 'A_raw')
        first, second = shared.metrics(native), shared.metrics(before)
        values, references = [], []
        for condition in shared.PRESSURE:
            values.append(reference_prediction(candidate, block, shared.role('select_panel256'), condition))
            references.append(reference_prediction(parent, block, shared.role('select_panel256'), condition))
        partner_name = 'B0' if candidate.startswith('F_') else 'FR18'
        partner_block = 40 if partner_name == 'B0' else 18
        partner = reference_prediction(partner_name, partner_block, shared.role('select600'), 'A_raw')
        combined = fuse(native, partner)
        system_parent = fuse(before, partner)
        pressure_change = []
        historical_change = []
        historical = reference_prediction('S784', 40, shared.role('select600'), 'A_raw')
        for condition, candidate_values, parent_values in zip(shared.PRESSURE, values, references):
            partner = reference_prediction(partner_name, partner_block, shared.role('select_panel256'), condition)
            pressure_change.append(shared.metrics(fuse(candidate_values, partner))['balanced_accuracy'] - shared.metrics(fuse(parent_values, partner))['balanced_accuracy'])
            historical_pressure = reference_prediction('S784', 40, shared.role('select_panel256'), condition)
            historical_change.append(shared.metrics(fuse(candidate_values, partner))['balanced_accuracy'] - shared.metrics(historical_pressure)['balanced_accuracy'])
        metadata = {row['image_id']: row for row in shared.role('select600')}
        difficult = []
        for label, group in ((0, 'short_gt600'), (1, '1024x1024')):
            chosen = [row for row in combined if row['label'] == label and shared.base.old.historical_group(metadata[row['image_id']]) == group]
            control = [row for row in system_parent if row['label'] == label and shared.base.old.historical_group(metadata[row['image_id']]) == group]
            difficult.append({'label': label, 'group': group, 'images': len(chosen),
                              'recall_change': shared.metrics(chosen)['accuracy'] - shared.metrics(control)['accuracy'] if chosen else None})
        findings.append({'block': block, 'native_BA_change': first['balanced_accuracy'] - second['balanced_accuracy'],
                         'native_worst_recall_change': min(first['real_recall'], first['AI_recall']) - min(second['real_recall'], second['AI_recall']),
                         'processing_AUC_change': float(np.mean([shared.metrics(left)['auc'] - shared.metrics(right)['auc'] for left, right in zip(values, references)])),
                         'processing_AUC_bootstrap': bootstrap_mean_auc(values, references),
                         'system_native_BA_change': shared.metrics(combined)['balanced_accuracy'] - shared.metrics(system_parent)['balanced_accuracy'],
                         'system_vs_S784_native_BA_change': shared.metrics(combined)['balanced_accuracy'] - shared.metrics(historical)['balanced_accuracy'],
                         'system_vs_S784_processing_BA_change': float(np.mean(historical_change)),
                         'system_processing_BA_change': float(np.mean(pressure_change)), 'system_difficult_groups': difficult})
    mean = lambda key: float(np.mean([row[key] for row in findings]))
    mechanism = all(row['processing_AUC_change'] > 0 for row in findings) and mean('processing_AUC_change') >= .01 and mean('native_BA_change') >= -.01 and mean('native_worst_recall_change') >= -.02
    regression = any(all(row['system_difficult_groups'][index]['images'] >= 20 and row['system_difficult_groups'][index]['recall_change'] < 0 for row in findings) for index in (0, 1))
    system = all(row['system_processing_BA_change'] > 0 for row in findings) and mean('system_processing_BA_change') >= .01 and mean('system_native_BA_change') >= -.005 and not regression
    result = {'candidate': candidate, 'parent': parent, 'continue': bool(mechanism or system), 'mechanism_supported': bool(mechanism),
              'system_supported': bool(system), 'states': findings, 'processing_mean_AUC_change': mean('processing_AUC_change'),
              'native_mean_BA_change': mean('native_BA_change'), 'system_mean_processing_BA_change': mean('system_processing_BA_change'),
              'test_cal_target_used': False, 'engineering_gate_not_significance': True, 'at': shared.timestamp()}
    shared.freeze(path, result)
    shared.event('comparison_complete', candidate=candidate, parent=parent, mechanism=bool(mechanism), system=bool(system))
    return result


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
        figure.suptitle('V16 ' + variant + '; ordinary weights; unsmoothed; training inputs differ')
        figure.savefig(destination / (variant + '.png'), dpi=120)
        figure.savefig(destination / (variant + '.pdf'))
        pyplot.close(figure)


NAMESPACE['curves'] = curves


def geometry(variant, block, target=False):
    if not shared.recipe(variant).startswith('G'):
        return
    destination = shared.STATE / f'geometry/{variant}/block{block:03d}'
    if (destination / 'receipt.json').exists():
        return
    fit = shared.role(shared.fit_role(variant))
    fixed = sum([sorted([row for row in fit if row['label'] == label], key=lambda row: hashlib.sha256(('V16-geometry|' + row['image_id']).encode()).hexdigest())[:128] for label in ('0', '1')], [])
    groups = [('fit256', fixed), ('dev1200', shared.role('dev1200'))]
    if target:
        groups.append(('target627', shared.role('target627')))
    model, checkpoint = checkpoint_model(variant, block)
    for name, members in groups:
        if name == 'target627':
            shared.require(not {row['image_id'] for row in fit} & {row['image_id'] for row in members}, 'Geometry target leakage')
        rows, summary = [], []
        for condition in ('A_raw',) + shared.PRESSURE:
            shared.status('geometry_diagnostic', variant=variant, block=block, role=name, condition=condition)
            features = []
            with shared.base.bridge.inference_settings(), torch.inference_mode():
                for batch in shared.loader(shared.EvaluationImages(members, condition)):
                    inputs = shared.base.normalized(torch.stack(batch['images']).cuda())
                    embedding = model.embedding(inputs).float()
                    vectors = torch.nn.functional.normalize(embedding, dim=1, eps=1e-6)
                    center = torch.nn.functional.normalize(model.real_center.float(), dim=0, eps=1e-6)
                    scores = (vectors @ center).cpu().tolist()
                    features.extend((int(label), vector) for label, vector in zip(batch['labels'], vectors.cpu()))
                    rows.extend({'image_id': identity, 'label': int(label), 'condition': condition, 'similarity': score,
                                 'logit': 8 * (.3 - score), 'probability': float(__import__('scipy').special.expit(8 * (.3 - score))),
                                 'prediction': int(score <= .3)} for identity, label, score in zip(batch['image_ids'], batch['labels'], scores))
            current = [row for row in rows if row['condition'] == condition]
            for label in (0, 1):
                selected = [row for row in current if row['label'] == label]
                vectors = torch.stack([vector for identity, vector in features if identity == label])
                summary.append({'condition': condition, 'label': label, 'images': len(selected),
                                'similarity_mean': float(np.mean([row['similarity'] for row in selected])),
                                'mean_direction_norm': float(vectors.mean(0).norm()),
                                'probability_saturation_fraction': float(np.mean([row['probability'] < .001 or row['probability'] > .999 for row in selected])),
                                'recall': float(np.mean([row['prediction'] == label for row in selected]))})
        shared.table(destination / (name + '.csv'), rows)
        shared.table(destination / (name + '_summary.csv'), summary)
    shared.save(destination / 'receipt.json', {'completed': True, 'checkpoint_sha256': shared.digest(checkpoint), 'target_used_for_selection': False})
    del model
    gc.collect(); torch.cuda.empty_cache()


def deliver(variant):
    destination = shared.STATE / 'delivery' / variant
    if (destination / 'test_verification.json').exists():
        return
    shared.require(shared.load(destination / 'verification.json')['passed'], 'Development replay missing')
    from evidence_v9_existing import location
    partner_name = 'B0' if variant.startswith('F_') else 'FR18'
    partner = shared.numeric(shared.read_rows(location(partner_name, 'test')))
    submissions = []
    for item in candidates(variant):
        block = item['block']
        model, checkpoint = checkpoint_model(variant, block)
        shared.require(shared.digest(checkpoint) == item['checkpoint_sha256'], 'Candidate checkpoint changed')
        shared.status('frozen_test_inference', variant=variant, block=block)
        rows = shared.predict(model, shared.loader(shared.TestImages()))
        folder = destination / f'raw_block{block:03d}'
        shared.table(folder / 'test_predictions.csv', rows)
        for name, values in [('single', rows), (partner_name + '_equal', fuse(rows, partner))]:
            proof = submission(folder / f'submission_V16_{variant}_raw_block{block:03d}_{name}_s17.csv', values)
            submissions.append({'variant': variant, 'block': block, 'kind': 'raw', 'system': name, **proof})
        del model
        gc.collect(); torch.cuda.empty_cache()
    shared.table(destination / 'submissions.csv', submissions)
    shared.save(destination / 'test_verification.json', {'passed': True, 'test_after_all_training_choices_frozen': True, 'EMA': False})
    refresh_catalog()
    shared.event('test_delivery_complete', variant=variant, files=len(submissions))

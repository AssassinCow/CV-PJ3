import math

import numpy as np

from domain_v15 import common as shared
from domain_v15.review import reference_prediction
from pyramid_v14.review import aligned, bootstrap_mean_auc, fuse


def compare(candidate, parent, exploration=False):
    path = shared.STATE / 'decisions' / (candidate + '_vs_' + parent + '.json')
    if path.exists():
        return shared.load(path)
    selected, panel = shared.role('select600'), shared.role('select_panel256')
    diagnostics = []
    for block in (35, 40):
        shared.status('matched_comparison', candidate=candidate, parent=parent, block=block)
        left = reference_prediction(candidate, block, selected, 'A_raw')
        right = reference_prediction(parent, block, selected, 'A_raw')
        first, second = shared.metrics(left), shared.metrics(aligned(left, right))
        before, after = [], []
        for condition in shared.PRESSURE:
            before.append(reference_prediction(candidate, block, panel, condition))
            after.append(reference_prediction(parent, block, panel, condition))
        auc_gain = float(np.mean([shared.metrics(one)['auc'] - shared.metrics(aligned(one, two))['auc'] for one, two in zip(before, after)]))
        interval = bootstrap_mean_auc(before, after)
        row = {'block': block, 'processing_AUC_change': auc_gain,
               'native_BA_change': first['balanced_accuracy'] - second['balanced_accuracy'],
               'native_worst_class_recall_change': min(first['real_recall'], first['AI_recall']) - min(second['real_recall'], second['AI_recall']),
               'image_paired_bootstrap': interval}
        if exploration:
            partner = reference_prediction('S784', 40, selected, 'A_raw')
            combined = fuse(left, partner, 1 / 3)
            row['system_native_BA_change'] = shared.metrics(combined)['balanced_accuracy'] - shared.metrics(partner)['balanced_accuracy']
            changes = []
            for condition, values in zip(shared.PRESSURE, before):
                partner = reference_prediction('S784', 40, panel, condition)
                changes.append(shared.metrics(fuse(values, partner, 1 / 3))['balanced_accuracy'] - shared.metrics(partner)['balanced_accuracy'])
            row['system_processing_BA_change'] = float(np.mean(changes))
            metadata = {member['image_id']: member for member in selected}
            partner = reference_prediction('S784', 40, selected, 'A_raw')
            group_changes = []
            for label, group in ((0, 'short_gt600'), (1, '1024x1024')):
                chosen = [value for value in combined if value['label'] == label and shared.base.old.historical_group(metadata[value['image_id']]) == group]
                reference = [value for value in partner if value['label'] == label and shared.base.old.historical_group(metadata[value['image_id']]) == group]
                group_changes.append({'label': label, 'group': group, 'images': len(chosen),
                                      'recall_change': shared.metrics(chosen)['accuracy'] - shared.metrics(reference)['accuracy'] if chosen else 0.})
            row['system_difficult_groups'] = group_changes
        diagnostics.append(row)
    auc_mean = float(np.mean([row['processing_AUC_change'] for row in diagnostics]))
    raw_mean = float(np.mean([row['native_BA_change'] for row in diagnostics]))
    recall_mean = float(np.mean([row['native_worst_class_recall_change'] for row in diagnostics]))
    mechanism = all(row['processing_AUC_change'] > 0 for row in diagnostics) and auc_mean >= .01 and raw_mean >= -.01 and recall_mean >= -.02
    system = False
    if exploration:
        big_group_regression = any(all(row['system_difficult_groups'][index]['recall_change'] < 0 for row in diagnostics)
                                   and min(row['system_difficult_groups'][index]['images'] for row in diagnostics) >= 20 for index in (0, 1))
        system = (all(row['system_processing_BA_change'] > 0 for row in diagnostics)
                  and np.mean([row['system_processing_BA_change'] for row in diagnostics]) >= .01
                  and np.mean([row['system_native_BA_change'] for row in diagnostics]) >= -.005 and not big_group_regression)
    result = {'candidate': candidate, 'parent': parent, 'mechanism_supported': bool(mechanism), 'system_supported': bool(system),
              'continue': bool(mechanism or system), 'processing_mean_AUC_change': auc_mean, 'native_mean_BA_change': raw_mean,
              'native_worst_class_mean_recall_change': recall_mean, 'states': diagnostics,
              'engineering_resource_gate_not_significance': True, 'test_cal_target_used': False,
              'single_seed_correlated_states': True}
    shared.freeze(path, result)
    shared.event('comparison_complete', candidate=candidate, parent=parent, mechanism=bool(mechanism), system=bool(system))
    return result


def choose_processing():
    path = shared.STATE / 'decisions/processing_parent.json'
    if path.exists():
        return shared.load(path)['selected']
    first = compare('B1', 'B0')
    second = compare('B2', 'B1')
    selected = 'B1' if first['continue'] else 'B0'
    if first['continue'] and second['continue'] and second['native_mean_BA_change'] >= 0:
        selected = 'B2'
    elif not first['continue']:
        direct = compare('B2', 'B0')
        if direct['continue'] and second['processing_mean_AUC_change'] >= 0 and second['native_mean_BA_change'] >= 0:
            selected = 'B2'
    shared.freeze(path, {'selected': selected, 'at': shared.timestamp(), 'test_cal_target_used': False,
                  'B3_is_mechanism_control_not_automatic_parent': True,
                  'rule': 'B0_default;B1_if_registered_gate;B2_if_gate_and_no_native_regression_to_B1_or_direct_B0_gate'})
    return selected


def smoothing_gate(parent):
    path = shared.STATE / 'decisions/C1_start.json'
    if path.exists():
        return shared.load(path)['start']
    if parent == 'B0':
        records = []
        for block in range(31, 41):
            native = reference_prediction('B0', block, shared.role('select600'), 'A_raw')
            record = {'block': block, 'native': shared.metrics(native), 'processing': []}
            if block in (35, 40):
                record['processing'] = [shared.metrics(reference_prediction('B0', block, shared.role('select_panel256'), condition)) for condition in shared.PRESSURE]
            records.append(record)
        confidence = None
    else:
        history = shared.load(shared.run_path(parent) / 'history.json')
        records = [{'block': row['block'], 'native': row['selection'], 'processing': [row['processing'][condition] for condition in shared.PRESSURE] if row['processing'] else []}
                   for row in history[30:]]
        from domain_v15.review import candidates
        item = next(row for row in candidates(parent) if 'native_BCE_best' in row['roles'])
        values = shared.numeric(shared.read_rows(shared.STATE / f"delivery/{parent}/raw_block{item['block']:03d}/fit_diagnostic.csv"))
        correct_probability = [row['probability'] if row['label'] else 1 - row['probability'] for row in values]
        confidence = float(np.median(correct_probability))
    first = [row['native'] for row in records if row['block'] <= 35]
    last = [row['native'] for row in records if row['block'] >= 36]
    bce_rise = float(np.mean([row['bce'] for row in last]) - np.mean([row['bce'] for row in first]))
    recall_drop = float(np.mean([min(row['real_recall'], row['AI_recall']) for row in first]) - np.mean([min(row['real_recall'], row['AI_recall']) for row in last]))
    pressure = [row for row in records if row['block'] in (35, 40)]
    if len(pressure) == 2:
        pressure_bce_rise = float(np.mean([row['bce'] for row in pressure[1]['processing']]) - np.mean([row['bce'] for row in pressure[0]['processing']]))
        pressure_recall_drop = float(np.mean([min(row['real_recall'], row['AI_recall']) for row in pressure[0]['processing']]) - np.mean([min(row['real_recall'], row['AI_recall']) for row in pressure[1]['processing']]))
    else:
        pressure_bce_rise, pressure_recall_drop = 0., 0.
    if confidence is None:
        from domain_v15.models import load_historical
        model, unused = load_historical('B0')
        fit = shared.role('fit6800')
        import hashlib
        members = sum([sorted([row for row in fit if row['label'] == label], key=lambda row: hashlib.sha256(('V15-fit-diagnostic|' + row['image_id']).encode()).hexdigest())[:128] for label in ('0', '1')], [])
        values = shared.predict(model, shared.loader(shared.EvaluationImages(members, 'A_raw')))
        shared.table(shared.STATE / 'stage_C/B0_fit_diagnostic.csv', values)
        confidence = float(np.median([row['probability'] if row['label'] else 1 - row['probability'] for row in values]))
        del model
        import gc
        import torch
        gc.collect(); torch.cuda.empty_cache()
    start = confidence > .99 and (bce_rise >= .02 or recall_drop >= .02 or pressure_bce_rise >= .02 or pressure_recall_drop >= .02)
    shared.freeze(path, {'start': bool(start), 'parent': parent, 'fit_correct_probability_median': confidence,
                  'native_last5_minus_previous5_BCE': bce_rise, 'native_worst_recall_drop': recall_drop,
                  'pressure_block40_minus35_BCE': pressure_bce_rise, 'pressure_worst_recall_drop': pressure_recall_drop,
                  'test_cal_target_used': False})
    return bool(start)

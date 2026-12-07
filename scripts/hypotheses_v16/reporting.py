from collections import defaultdict

import numpy as np

from hypotheses_v16 import common as shared


def changes(first, second):
    mapping = {row['image_id']: row for row in second}
    shared.require(len(mapping) == len(second) == len(first) and set(mapping) == {row['image_id'] for row in first}, 'Distribution comparison identity mismatch')
    return {'Real_to_AI': sum(row['prediction'] == 1 and mapping[row['image_id']]['prediction'] == 0 for row in first),
            'AI_to_Real': sum(row['prediction'] == 0 and mapping[row['image_id']]['prediction'] == 1 for row in first)}


def independent_audit():
    from processing_bridge_v2_review import independent_metrics
    from evidence_v9_existing import location
    metadata = {row['image_id']: row for row in shared.role('fit6800') + shared.role('dev1200')}
    proofs = []
    paths = list((shared.STATE / 'delivery').glob('*/raw_block*/dev1200.csv'))
    paths += list((shared.STATE / 'transfer').glob('*/raw_block*/*.csv'))
    for path in paths:
        rows = shared.numeric(shared.read_rows(path))
        shared.require(len({row['image_id'] for row in rows}) == len(rows), 'Duplicate evaluation identities')
        shared.require(all(row['label'] == int(metadata[row['image_id']]['label']) for row in rows), 'Saved label differs from source')
        independent, original = independent_metrics(rows), shared.metrics(rows)
        for key, value in independent.items():
            name = 'AI_recall' if key == 'fake_recall' else key
            shared.require(abs(value - original[name]) < 1e-12, 'Independent CSV metric differs: ' + name)
        proofs.append({'path': str(path.relative_to(shared.ROOT)), 'images': len(rows), 'passed': True})
    for selection in sorted((shared.STATE / 'delivery').glob('*/selection_freeze.json')):
        variant = selection.parent.name
        if variant.startswith('T_'):
            continue
        partner_name = 'B0' if variant.startswith('F_') else 'FR18'
        partner = {row['image_id']: row for row in shared.numeric(shared.read_rows(location(partner_name, 'test')))}
        for item in shared.load(selection)['candidates']:
            folder = selection.parent / f"raw_block{item['block']:03d}"
            prediction = {row['image_id']: row for row in shared.numeric(shared.read_rows(folder / 'test_predictions.csv'))}
            for mode in ('single', partner_name + '_equal'):
                path = folder / f"submission_V16_{variant}_raw_block{item['block']:03d}_{mode}_s17.csv"
                rows = shared.read_rows(path)
                for row in rows:
                    probability = prediction[row['image_id']]['probability']
                    if mode != 'single':
                        probability = (probability + partner[row['image_id']]['probability']) / 2
                    shared.require(int(row['label']) == int(probability >= .5), 'Independent submission threshold/fusion mismatch')
                proofs.append({'path': str(path.relative_to(shared.ROOT)), 'images': len(rows), 'passed': True})
    shared.save(shared.STATE / 'independent_CSV_audit.json', {'passed': True, 'proofs': proofs,
                'reference_implementation': 'Standard-library stable BCE, tied ranks, threshold and fixed probability mean'})


def synthesize():
    independent_audit()
    destination = shared.STATE / 'synthesis'
    metadata = {row['image_id']: row for row in shared.role('fit6800') + shared.role('dev1200')}
    annotations_path = shared.ROOT / 'research/debias_v5/content/annotations.csv'
    annotations = {row['image_id']: row['category'] for row in shared.read_rows(annotations_path)}
    preflight = shared.load(shared.STATE / 'checks/training_preflight.json')
    parameters = {row['variant']: row for row in preflight['findings'] if row['passed']}
    costs, fixed, effects, themes, distributions, transitions, target = [], [], [], [], [], [], []
    from hypotheses_v16.review import candidates
    historical = shared.numeric(shared.read_rows(shared.ROOT / 'research/competition_feedback_20261129/B0_40_FR18_equal_probability/test_predictions.csv'))
    for folder in sorted((shared.ROOT / 'runs').glob('V16_*_s17')):
        if not (folder / 'result.json').exists():
            continue
        variant = folder.name[4:-4]
        history = shared.load(folder / 'history.json')
        config = shared.load(folder / 'config.json')
        resources = parameters[shared.recipe(variant)]
        costs.append({'variant': variant, 'parameters': resources['parameters'], 'microbatch': config['microbatch'],
                      'updates': history[-1]['global_step'], 'original_exposures': history[-1]['global_step'] * 32,
                      'block_train_and_development_seconds': sum(row['seconds'] for row in history),
                      'peak_cuda_bytes': max(row['peak_cuda_bytes'] for row in history),
                      'evaluation_outside_blocks_not_included': True, 'EMA': False})
        for row in history:
            if row['block'] in (35, 40):
                fixed.append({'variant': variant, 'block': row['block'], **row['selection'],
                              'processing_mean_AUC': float(np.mean([row['processing'][condition]['auc'] for condition in shared.PRESSURE]))})
        native = next(item for item in candidates(variant) if 'native_BCE_best' in item['roles'])
        for item in candidates(variant):
            native_path = shared.STATE / f"delivery/{variant}/raw_block{item['block']:03d}/dev1200.csv"
            values = shared.numeric(shared.read_rows(native_path))
            groups = defaultdict(list)
            for row in values:
                category = annotations.get(metadata[row['image_id']].get('old_image_id', ''), 'not_previously_annotated')
                groups[category, row['label']].append(row)
            for (category, label), members in sorted(groups.items()):
                themes.append({'variant': variant, 'block': item['block'], 'category': category, 'label': label,
                               'images': len(members), 'class_recall': sum(row['prediction'] == label for row in members) / len(members),
                               'annotation_scope': 'Historical annotations transferred via existing image match; descriptive only'})
            path = native_path.with_name('test_predictions.csv')
            if not path.exists():
                continue
            test = shared.numeric(shared.read_rows(path))
            probabilities = np.array([row['probability'] for row in test])
            distributions.append({'variant': variant, 'block': item['block'], 'roles': ','.join(item['roles']),
                                  'predicted_AI': sum(row['prediction'] for row in test), 'images': len(test),
                                  **{f'probability_q{quantile:02d}': float(np.quantile(probabilities, quantile / 100)) for quantile in (5, 25, 50, 75, 95)},
                                  'near_boundary_045_055': int(((probabilities >= .45) & (probabilities <= .55)).sum()),
                                  'competition_accuracy': None, 'test_used_for_selection': False})
            for name, reference in [('S784', historical), ('same_model_native_BCE', shared.numeric(shared.read_rows(
                    shared.STATE / f"delivery/{variant}/raw_block{native['block']:03d}/test_predictions.csv")))]:
                transitions.append({'variant': variant, 'block': item['block'], 'reference': name, **changes(test, reference)})
        transfer = shared.STATE / f'transfer/{variant}/comparison.csv'
        if transfer.exists():
            target.extend(shared.read_rows(transfer))
    for path in sorted((shared.STATE / 'decisions').glob('*_vs_*.json')):
        result = shared.load(path)
        effects.append({'candidate': result['candidate'], 'parent': result['parent'],
                        'verdict': '保留并隔离复核' if result['continue'] else '本轮舍弃扩展',
                        'mechanism_supported': result['mechanism_supported'], 'system_supported': result['system_supported'],
                        'native_mean_BA_change': result['native_mean_BA_change'],
                        'processing_mean_AUC_change': result['processing_mean_AUC_change'],
                        'system_mean_processing_BA_change': result['system_mean_processing_BA_change'],
                        'both_bootstrap_intervals_above_zero': all(row['processing_AUC_bootstrap']['lower95'] > 0 for row in result['states']),
                        'engineering_gate_not_confirmatory_inference': True})
    for filename, rows in [('resource_costs', costs), ('fixed35_40', fixed), ('parameter_effect_map', effects),
                           ('historical_theme_groups', themes), ('frozen_test_distributions', distributions),
                           ('frozen_test_bidirectional_changes', transitions), ('isolated_target_comparisons', target)]:
        if rows:
            shared.table(destination / (filename + '.csv'), rows)
    shared.save(destination / 'evidence_boundaries.json', {'single_seed': 17, 'select_cal_target_are_development': True,
                'annotation_sha256': shared.digest(annotations_path), 'test_labels_available': False,
                'new_competition_accuracy': None, 'best_confirmed_competition_accuracy': .784,
                'distributions_not_selection_criteria': True, 'negative_results_are_implementation_specific': True})
    lines = ['# V16分阶段结论', '', '本轮均为seed17普通权重；比赛最好仍为已测S784=0.784。新文件未自动提交。', '',
             '|候选/参照|本轮决定|原图BA差值|处理AUC差值|系统处理BA差值|', '|---|---|---:|---:|---:|']
    lines += [f"|{row['candidate']}/{row['parent']}|{row['verdict']}|{row['native_mean_BA_change']:+.2%}|{row['processing_mean_AUC_change']:+.2%}|{row['system_mean_processing_BA_change']:+.2%}|" for row in effects]
    lines += ['', '上述决定依据预先登记的工程继续线。相关检查点和单种子不构成独立重复，区间跨零的比较仍属证据不足。', '',
              'fixed35_40.csv记录匹配训练进度，selected_candidates.csv记录同规则选点；两种比较分开解释。',
              'resource_costs.csv含训练及块内开发耗时，不含块外候选回放、留出和测试推理。相同更新数不表示计算量相同。',
              '历史主题标注经已有图像对应迁移，仅作描述；未知类别保留，单类子组只报告样本数及该类召回。',
              '测试分布与双向改判仅在角色冻结后计算，不用于寻找阈值、融合权重或相邻轮次。',
              'target627仅评价fit5946轨迹；其训练成员全部排除目标ID。随机开发指标、留出代理和真实比赛成绩不能互相替代。']
    shared.write_text(destination / '阶段结论.md', '\n'.join(lines) + '\n')

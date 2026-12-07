import argparse
from collections import Counter
import gc
import math
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata, spearmanr
import torch

import transfer_v12_common as common
from transfer_v12_models import model_for


ROOT, STATE = common.ROOT, common.STATE
shared, bridge = common.shared, common.bridge


def chosen_predictions(variant, kind, block, role='dev'):
    return common.numeric(common.read_rows(common.RUNS[variant] / f'{role}/{kind}/epoch{block:03d}.csv'))


def auc(labels, logits):
    positive = labels == 1
    count = int(positive.sum())
    return float((rankdata(logits)[positive].sum() - count * (count + 1) / 2) / (count * (len(labels) - count)))


def recall_at_fpr(labels, logits, limit=.1):
    order = np.argsort(-logits, kind='stable')
    selected = labels[order]
    endpoints = np.r_[np.flatnonzero(np.diff(logits[order]) != 0), len(labels) - 1]
    false_positive = np.r_[0, np.cumsum(selected == 0)[endpoints]] / np.sum(labels == 0)
    true_positive = np.r_[0, np.cumsum(selected == 1)[endpoints]] / np.sum(labels == 1)
    return float(true_positive[false_positive <= limit + 1e-12].max())


def array_metrics(labels, logits):
    decisions = logits >= 0
    return {'auc': auc(labels, logits), 'balanced_accuracy': float(np.mean([np.mean(decisions[labels == label] == label) for label in (0, 1)])),
            'AI_recall_at_FPR10': recall_at_fpr(labels, logits), 'bce': float(np.mean(np.logaddexp(0, logits) - labels * logits))}


def paired_bootstrap(first, second, iterations=2000):
    common.require([row['image_id'] for row in first] == [row['image_id'] for row in second], 'Paired evaluation IDs differ')
    labels = np.array([row['label'] for row in first])
    common.require(np.array_equal(labels, [row['label'] for row in second]), 'Paired labels differ')
    primary, reference = [np.array([row['logit'] for row in rows]) for rows in (first, second)]
    classes = [np.flatnonzero(labels == label) for label in (0, 1)]
    random = np.random.default_rng(17)
    observed = {key: value - array_metrics(labels, reference)[key] for key, value in array_metrics(labels, primary).items()}
    differences = {key: [] for key in observed}
    for unused in range(iterations):
        indices = np.concatenate([random.choice(members, len(members), replace=True) for members in classes])
        one, two = array_metrics(labels[indices], primary[indices]), array_metrics(labels[indices], reference[indices])
        for key in differences:
            differences[key].append(one[key] - two[key])
    return {key: {'difference': observed[key], 'lower95': float(np.quantile(values, .025)),
                  'upper95': float(np.quantile(values, .975))} for key, values in differences.items()}


def source_gap_bootstrap(select, target, iterations=2000):
    random = np.random.default_rng(17)
    arrays = []
    for rows in (select, target):
        labels = np.array([row['label'] for row in rows])
        logits = np.array([row['logit'] for row in rows])
        arrays.append((labels, logits, [np.flatnonzero(labels == label) for label in (0, 1)]))
    differences = []
    for unused in range(iterations):
        values = []
        for labels, logits, classes in arrays:
            indices = np.concatenate([random.choice(members, len(members), replace=True) for members in classes])
            values.append(auc(labels[indices], logits[indices]))
        differences.append(values[1] - values[0])
    return {'target_minus_select_auc': common.metrics(target)['auc'] - common.metrics(select)['auc'],
            'lower95': float(np.quantile(differences, .025)), 'upper95': float(np.quantile(differences, .975)),
            'unpaired_class_stratified': True, 'iterations': iterations}


def calibration(calibration_rows, evaluation_rows):
    fit_labels = np.array([row['label'] for row in calibration_rows])
    fit_logits = np.array([row['logit'] for row in calibration_rows])
    source_ids = {row['image_id'] for row in calibration_rows}
    common.require(not source_ids.intersection(row['image_id'] for row in evaluation_rows), 'Calibration/evaluation ID overlap')
    results = []
    for method in ('none', 'bias_only', 'positive_affine'):
        def objective(parameters):
            scale = np.exp(parameters[0]) if method == 'positive_affine' else 1.
            offset = parameters[-1]
            logits = scale * fit_logits + offset
            return float(np.mean(np.logaddexp(0, logits) - fit_labels * logits))
        if method == 'none':
            scale, offset, converged = 1., 0., True
        else:
            fitted = minimize(objective, np.zeros(2 if method == 'positive_affine' else 1), method='L-BFGS-B',
                              bounds=[(-4, 4), (-30, 30)] if method == 'positive_affine' else [(-30, 30)])
            scale = float(np.exp(fitted.x[0])) if method == 'positive_affine' else 1.
            offset, converged = float(fitted.x[-1]), bool(fitted.success)
        changed = [{**row, 'logit': scale * row['logit'] + offset} for row in evaluation_rows]
        results.append({'method': method, 'scale': scale, 'offset': offset, 'fit_converged': converged,
                        'fit_images': len(calibration_rows), 'test_application': False, **common.metrics(changed)})
    real_logits = np.array([row['logit'] for row in calibration_rows if row['label'] == 0])
    threshold = float(np.sort(real_logits)[::-1][math.floor(.1 * len(real_logits))])
    labels = np.array([row['label'] for row in evaluation_rows])
    decisions = np.array([row['logit'] for row in evaluation_rows]) > threshold
    results.append({'method': 'cal_real_FPR10_threshold', 'fit_images': len(calibration_rows), 'test_application': False,
                    'threshold_logit_strict_greater': threshold, 'actual_real_FPR': float(decisions[labels == 0].mean()),
                    'AI_recall': float(decisions[labels == 1].mean())})
    return results


def candidates(variant):
    history = bridge.read_metrics(common.RUNS[variant] / 'metrics.jsonl')
    common.require(len(history) == 40 and history[-1]['global_step'] == 7000, 'Incomplete V12 trajectory')
    roles = [('raw_select_BCE_best', 'raw', min(history, key=lambda row: (row['weights']['raw']['select']['bce'], row['block']))),
             ('EMA_select_BCE_best', 'ema', min(history[5:], key=lambda row: (row['weights']['ema']['select']['bce'], row['block']))),
             ('early_fixed20', 'raw', history[19]), ('matched_fixed35', 'raw', history[34])]
    selected = {}
    for role, kind, record in roles:
        item = selected.setdefault((kind, record['block']), {'variant': variant, 'kind': kind, 'block': record['block'],
                                                            'roles': [], 'scores': record['weights'][kind]})
        item['roles'].append(role)
    result = {'candidates': list(selected.values()), 'selection_used_target_or_cal600': False, 'test_counts_used_for_selection': False,
              'threshold': .5, 'competition_accuracy': None, 'exploratory_historical_development_pool': True}
    common.freeze(STATE / f'delivery/{variant}/selection_freeze.json', result)
    return result['candidates']


def replay(variant, kind, block, include_target=False):
    folder = common.RUNS[variant]
    path = folder / f'checkpoints/{kind}/epoch{block:03d}.pt'
    verification = common.load(folder / f'verification/{kind}/epoch{block:03d}.json')
    common.require(common.digest(path) == verification['checkpoint_sha256'], 'Replay checkpoint identity changed')
    state = torch.load(path, map_location='cpu', weights_only=False)
    model = model_for(variant).cuda().eval().requires_grad_(False)
    model.load_state_dict(state['model'], strict=True)
    initial_hash = bridge.legacy.state_hash(model)
    sources = [('dev', shared.loader(common.EvaluationImages(common.role('dev1200')), batch_size=8)),
               ('test', shared.loader(common.parent.experiment.TestImages(common.read_rows(bridge.current.STATE / 'test_manifest.csv')), batch_size=8))]
    if include_target and not variant.endswith('68'):
        sources.append(('target', shared.loader(common.EvaluationImages(common.role('target627')), batch_size=8)))
    checks, predictions = [], {}
    for role, batches in sources:
        rows = common.predict(model, batches)
        expected = chosen_predictions(variant, kind, block, role)
        common.require([row['image_id'] for row in rows] == [row['image_id'] for row in expected], 'Replay ID order mismatch')
        maximum = max(abs(first['logit'] - second['logit']) for first, second in zip(rows, expected))
        common.require(maximum <= 1e-4 and all(first['prediction'] == second['prediction'] for first, second in zip(rows, expected)), 'Replay predictions differ')
        checks.append({'role': role, 'images': len(rows), 'maximum_logit_error': maximum})
        predictions[role] = rows
        common.table(STATE / f'delivery/{variant}/{kind}_block{block:03d}/{role}_independent_replay.csv', rows)
    common.require(initial_hash == bridge.legacy.state_hash(model), 'Frozen replay changed model state')
    common.save(STATE / f'delivery/{variant}/{kind}_block{block:03d}/replay_verification.json',
                {'passed': True, 'checkpoint_sha256': verification['checkpoint_sha256'], 'checks': checks, 'weights_unchanged': True})
    del model, state, sources
    gc.collect()
    torch.cuda.empty_cache()
    return predictions


def curves(variant):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot
    history = bridge.read_metrics(common.RUNS[variant] / 'metrics.jsonl')
    distribution = common.read_rows(common.RUNS[variant] / 'test_epoch_distribution.csv')
    with pyplot.rc_context({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42}):
        figure, axes = pyplot.subplots(2, 3, figsize=(13, 7), layout='constrained')
        updates = [row['global_step'] / 1000 for row in history]
        axes[0, 0].plot(updates, [row['train_bce'] for row in history], ':', color='gray', label='Train augmented')
        axes[0, 1].plot(updates, [row['train_accuracy'] for row in history], ':', color='gray', label='Train augmented')
        for kind, color, style in (('raw', '#0072B2', '-'), ('ema', '#D55E00', '--')):
            states = [row for row in distribution if row['kind'] == kind]
            axes[0, 0].plot(updates, [row['weights'][kind]['select']['bce'] for row in history], color=color, linestyle=style, label=kind + ' select600')
            axes[0, 1].plot(updates, [row['weights'][kind]['dev']['accuracy'] for row in history], color=color, linestyle=style, label=kind + ' dev1200')
            target_updates = [row['global_step'] / 1000 for row in history if row['weights'][kind]['target']]
            axes[0, 2].plot(target_updates, [row['weights'][kind]['target']['auc'] for row in history if row['weights'][kind]['target']],
                            color=color, linestyle=style, marker='o', markersize=3, label=kind + ' target627')
            for axis, field in zip(axes[1], ('predicted_AI', 'adjacent_flips', 'adjacent_mean_logit_change')):
                axis.plot(updates, [float(row[field]) if row.get(field) not in ('', None) else np.nan for row in states], color=color, linestyle=style, label=kind)
        for axis, title in zip(axes.flat, ('Train / select BCE', 'Train / dev accuracy', 'Target AUC at scheduled blocks',
                                           'Test predicted AI /1000', 'Test adjacent decision changes', 'Test mean logit drift')):
            axis.set(title=title, xlabel='Optimizer updates (thousands)')
            axis.grid(axis='y', alpha=.15)
            if axis.get_legend_handles_labels()[0]:
                axis.legend(fontsize=7)
        axes[1, 0].set_ylim(0, 1000)
        figure.suptitle(f'V12 {variant}: seed17, unsmoothed; test counts are not accuracy')
        folder = STATE / 'figures'
        folder.mkdir(parents=True, exist_ok=True)
        figure.savefig(folder / f'{variant}.png', dpi=125, facecolor='white')
        figure.savefig(folder / f'{variant}.pdf', facecolor='white')
        pyplot.close(figure)
    common.save(folder / f'{variant}_provenance.json', {'source_sha256': common.digest(common.RUNS[variant] / 'metrics.jsonl'),
                'test_source_sha256': common.digest(common.RUNS[variant] / 'test_epoch_distribution.csv'), 'smoothing': None,
                'target_measurements_only_at_registered_blocks': True, 'training_and_evaluation_inputs_differ': True})


def branch_diagnosis(variant, kind, block):
    if variant in ('C0', 'D0'):
        return None
    path = common.RUNS[variant] / f'checkpoints/{kind}/epoch{block:03d}.pt'
    state = torch.load(path, map_location='cpu', weights_only=False)
    model = model_for(variant).cuda().eval().requires_grad_(False)
    model.load_state_dict(state['model'])
    model.capture = True
    panel = sum([common.ordered([row for row in common.role('dev1200') if row['label'] == label], 'v12_branch_diagnosis')[:128] for label in ('0', '1')], [])
    batches = shared.loader(common.EvaluationImages(panel), batch_size=8)
    records, features = [], []
    with bridge.inference_settings(), torch.inference_mode():
        for batch in batches:
            images = batch['images'].cuda(non_blocking=True)
            total = common.forward(model, images).cpu()
            base = model.last_components['base'].flatten()
            correction = model.last_components['correction'].flatten()
            features.extend(model.last_components['supplement_features'].tolist())
            for index, identity in enumerate(batch['image_ids']):
                records.append({'image_id': identity, 'label': int(batch['labels'][index]), 'logit': float(total[index]),
                                'base_logit': float(base[index]), 'correction': float(correction[index])})
        feature_array = torch.tensor(features, device='cuda')
        labels = np.array([row['label'] for row in records])
        order = np.arange(len(records))
        for label in (0, 1):
            indices = np.flatnonzero(labels == label)
            order[indices] = np.roll(indices, 1)
        shuffled_correction = model.supplement_classifier(feature_array[order]).flatten().cpu().tolist()
    output, summary = [], []
    for intervention in ('native', 'off', 'within_class_shuffle'):
        rows = [{**row, 'logit': row['logit'] if intervention == 'native' else row['base_logit'] if intervention == 'off' else row['base_logit'] + shuffled_correction[index]}
                for index, row in enumerate(records)]
        changes = sum((row['logit'] >= 0) != (records[index]['logit'] >= 0) for index, row in enumerate(rows))
        summary.append({'intervention': intervention, 'decision_changes_vs_native': changes, **common.metrics(rows)})
        output.extend({**row, 'intervention': intervention} for row in rows)
    folder = STATE / f'delivery/{variant}/branch_diagnosis'
    common.table(folder / 'per_image.csv', output)
    common.table(folder / 'summary.csv', summary)
    receipt = {'passed': True, 'kind': kind, 'block': block, 'images': len(records), 'checkpoint_sha256': common.digest(path),
               'mean_abs_correction': float(np.mean([abs(row['correction']) for row in records])),
               'off_decision_changes': summary[1]['decision_changes_vs_native'], 'shuffle_decision_changes': summary[2]['decision_changes_vs_native'],
               'fixed_weight_intervention_not_retraining': True, 'test_labels_used': False}
    common.save(folder / 'verification.json', receipt)
    del model, state, batches
    gc.collect()
    torch.cuda.empty_cache()
    return receipt


def variant_review(variant):
    receipt = STATE / f'delivery/{variant}/verification.json'
    if receipt.exists():
        return common.load(receipt)
    folder = common.RUNS[variant]
    history = bridge.read_metrics(folder / 'metrics.jsonl')
    chosen = candidates(variant)
    all_metrics, historical = [], []
    mapping = {row['image_id']: row for row in common.role('dev1200')}
    select_ids = {row['image_id'] for row in common.role('select600')}
    for block in range(1, 41):
        record = history[block - 1]
        for kind in ('raw', 'ema'):
            proof = common.load(folder / f'verification/{kind}/epoch{block:03d}.json')
            common.require(common.digest(folder / f'checkpoints/{kind}/epoch{block:03d}.pt') == proof['checkpoint_sha256'], 'Saved checkpoint hash mismatch')
            native, tests = chosen_predictions(variant, kind, block), chosen_predictions(variant, kind, block, 'test')
            for role_name in ('dev', 'test'):
                common.require(common.digest(folder / f'{role_name}/{kind}/epoch{block:03d}.csv') == proof[f'{role_name}_predictions_sha256'], 'Saved CSV hash mismatch')
            common.require(len(native) == 1200 and len(tests) == 1000 and all(row['label'] == -1 for row in tests), 'Role size/labels invalid')
            for rows, role_name in ((native, 'dev'), ([row for row in native if row['image_id'] in select_ids], 'select')):
                metrics = common.metrics(rows)
                independent = shared.independent_metrics(rows)
                common.require(abs(metrics['bce'] - independent['bce']) < 1e-10 and abs(metrics['auc'] - independent['auc']) < 1e-10, 'Independent metric calculation differs')
                common.require(abs(metrics['bce'] - record['weights'][kind][role_name]['bce']) < 1e-10, 'Saved history metric mismatch')
                all_metrics.append({'variant': variant, 'kind': kind, 'block': block, 'role': role_name, **metrics})
            for size in ('128x128', '256x256', '512x512', '1024x1024', 'unmatched'):
                selected = [row for row in native if row['label'] == 1 and mapping[row['image_id']]['historical_size'] == size]
                if selected:
                    historical.append({'variant': variant, 'kind': kind, 'block': block, 'historical_AI_size': size, **common.metrics(selected)})
            if not variant.endswith('68') and block in common.TARGET_BLOCKS:
                all_metrics.append({'variant': variant, 'kind': kind, 'block': block, 'role': 'target', **common.metrics(chosen_predictions(variant, kind, block, 'target'))})
    common.table(STATE / f'independent/{variant}/metrics.csv', all_metrics)
    common.table(STATE / f'independent/{variant}/historical_AI_groups.csv', historical)
    replay_states = {(item['kind'], item['block']) for item in chosen} | {('raw', 40), ('ema', 40), ('ema', 35)}
    for kind, block in sorted(replay_states):
        replay(variant, kind, block, include_target=block in common.TARGET_BLOCKS)
    raw = next(item for item in chosen if item['kind'] == 'raw' and 'raw_select_BCE_best' in item['roles'])
    branch = branch_diagnosis(variant, raw['kind'], raw['block'])
    curves(variant)
    if variant.endswith('68'):
        template = common.read_rows(common.parent.experiment.runtime.DATA / 'sample_submission.csv')
        submissions = []
        for item in chosen:
            tests = chosen_predictions(variant, item['kind'], item['block'], 'test')
            shared.check_test(tests, template)
            path = STATE / f'delivery/{variant}/{item["kind"]}_block{item["block"]:03d}/submission_V12_{variant}_{item["kind"]}_block{item["block"]:03d}_s17.csv'
            common.table(path, [{'image_id': row['image_id'], 'label': row['prediction']} for row in tests])
            actual = common.read_rows(path)
            common.require(list(actual[0]) == ['image_id', 'label'] and len(actual) == 1000 and [row['image_id'] for row in actual] == [row['image_id'] for row in template], 'Invalid official CSV')
            submissions.append({**item, 'submission': str(path.relative_to(ROOT)), 'sha256': common.digest(path), 'predicted_AI': sum(row['prediction'] for row in tests)})
        common.save(STATE / f'delivery/{variant}/submissions.json', {'candidates': submissions, 'automatic_upload': False})
    result = {'passed': True, 'variant': variant, 'verified_states': 80, 'candidate_states': chosen,
              'replayed_states': [{'kind': kind, 'block': block} for kind, block in sorted(replay_states)], 'branch_diagnosis': branch,
              'test_labels_used': False, 'target_in_training': variant.endswith('68'), 'competition_accuracy': None}
    common.save(receipt, result)
    common.event('variant_review_completed', variant=variant, verified_states=80)
    return result


def pair_comparison(candidate, reference, stage):
    select_ids = {row['image_id'] for row in common.role('select600')}
    cal_ids = {row['image_id'] for row in common.role('cal600')}
    results, calibrations = [], []
    for kind in ('raw', 'ema'):
        for block in (20, 35, 40):
            first, second = [chosen_predictions(name, kind, block, 'target') for name in (candidate, reference)]
            statistics = paired_bootstrap(first, second)
            candidate_dev = chosen_predictions(candidate, kind, block)
            reference_dev = chosen_predictions(reference, kind, block)
            selected = [row for row in reference_dev if row['image_id'] in select_ids]
            source_gap = source_gap_bootstrap(selected, second)
            first_values, second_values = [np.array([row['logit'] for row in rows]) for rows in (first, second)]
            labels = np.array([row['label'] for row in first])
            class_drift = [float((first_values - second_values)[labels == label].mean()) for label in (0, 1)]
            result = {'candidate': candidate, 'reference': reference, 'kind': kind, 'block': block,
                      'candidate_target': common.metrics(first), 'reference_target': common.metrics(second),
                      'candidate_select': common.metrics([row for row in candidate_dev if row['image_id'] in select_ids]),
                      'reference_select': common.metrics(selected), 'paired_bootstrap': statistics, 'reference_source_gap': source_gap,
                      'common_logit_drift': sum(class_drift) / 2, 'class_separation_change': class_drift[1] - class_drift[0],
                      'rank_spearman': float(spearmanr(first_values, second_values).statistic),
                      'corrected_reference_errors': int(((second_values >= 0) != labels)[(first_values >= 0) == labels].sum()),
                      'introduced_errors': int(((first_values >= 0) != labels)[(second_values >= 0) == labels].sum())}
            results.append(result)
            for variant, development, evaluated in ((candidate, candidate_dev, first), (reference, reference_dev, second)):
                calibrated = calibration([row for row in development if row['image_id'] in cal_ids], evaluated)
                calibrations.extend({'variant': variant, 'kind': kind, 'block': block, **item} for item in calibrated)
    common.save(STATE / f'stage_{stage}/comparison_{candidate}_vs_{reference}.json', {'rows': results, 'bootstrap_iterations': 2000,
                'unit': 'image_within_class_current_duplicate_groups_singleton', 'single_training_seed': 17})
    common.table(STATE / f'stage_{stage}/calibration_{candidate}_vs_{reference}.csv', calibrations)
    common.table(STATE / f'stage_{stage}/comparison_{candidate}_vs_{reference}.csv',
                 [{'candidate': candidate, 'reference': reference, 'kind': row['kind'], 'block': row['block'],
                   **{name + '_difference': value['difference'] for name, value in row['paired_bootstrap'].items()},
                   **{name + '_lower95': value['lower95'] for name, value in row['paired_bootstrap'].items()},
                   **{name + '_upper95': value['upper95'] for name, value in row['paired_bootstrap'].items()},
                   'reference_target_minus_select_auc': row['reference_source_gap']['target_minus_select_auc'],
                   'reference_source_gap_upper95': row['reference_source_gap']['upper95']} for row in results])
    return results


def stage_review(stage):
    if stage == 'C':
        result = {'stage': stage, 'continue': False, 'reason': 'All_conditionally_authorized_deployment_training_complete_manual_feedback_next'}
    elif stage == 'A':
        rows = pair_comparison('C0', 'D0', stage)
        late = [row for row in rows if row['block'] in (35, 40)]
        coverage_support = sum(row['paired_bootstrap']['auc']['difference'] > 0 and row['paired_bootstrap']['AI_recall_at_FPR10']['difference'] > 0 for row in late) >= 3
        source_loss = sum(row['reference_source_gap']['target_minus_select_auc'] < 0 and
                          row['reference_target']['AI_recall_at_FPR10'] < row['reference_select']['AI_recall_at_FPR10'] for row in late) >= 3
        source_uncertainty_support = any(row['reference_source_gap']['upper95'] < 0 for row in late)
        result = {'stage': stage, 'continue': source_loss and source_uncertainty_support, 'coverage_support_in_at_least3of4': coverage_support,
                  'ranking_loss_in_at_least3of4': source_loss, 'source_gap_interval_excludes_zero_in_at_least1': source_uncertainty_support,
                  'reason': 'Proxy_diagnostic_reveals_ranking_loss_test_new_information' if source_loss and source_uncertainty_support else 'No_supported_ranking_failure_stop_without_architecture_expansion'}
    else:
        control = pair_comparison('P0', 'N0', stage)
        baseline = pair_comparison('P0', 'D0', stage)
        late_control, late_baseline = [[row for row in rows if row['block'] in (35, 40)] for rows in (control, baseline)]
        consistent = all(sum(row['paired_bootstrap']['auc']['difference'] > 0 and row['paired_bootstrap']['AI_recall_at_FPR10']['difference'] > 0 for row in rows) >= 3 for rows in (late_control, late_baseline))
        uncertainty = all(any(row['paired_bootstrap']['auc']['lower95'] > 0 or row['paired_bootstrap']['AI_recall_at_FPR10']['lower95'] > 0 for row in rows) for rows in (late_control, late_baseline))
        original_pareto = any(all(row['candidate_select'][name] >= row['reference_select'][name] for name in ('real_recall', 'AI_recall'))
                              and row['candidate_select']['bce'] <= row['reference_select']['bce'] for row in late_control)
        branch = common.load(STATE / 'delivery/P0/branch_diagnosis/verification.json')
        active = branch['mean_abs_correction'] > 0 and (branch['off_decision_changes'] > 0 or branch['shuffle_decision_changes'] > 0)
        proceed = consistent and uncertainty and original_pareto and active
        result = {'stage': stage, 'continue': proceed, 'ranking_consistent_in3of4_against_both_controls': consistent,
                  'paired_intervals_support_at_least_one_state_against_both_controls': uncertainty,
                  'select600_nonregression_Pareto_at_least_one_state': original_pareto, 'branch_behavior_observed': active,
                  'reason': 'Matched_phase_information_supported_deploy_two6800_controls' if proceed else 'Insufficient_matched_new_information_support_stop_at_four_models'}
    common.save(STATE / f'stage_{stage}/decision.json', result)
    all_distribution, candidates_table = [], []
    for variant in common.VARIANTS:
        if (common.RUNS[variant] / 'result.json').exists():
            all_distribution.extend(common.read_rows(common.RUNS[variant] / 'test_epoch_distribution.csv'))
            selection = common.load(STATE / f'delivery/{variant}/selection_freeze.json')
            for item in selection['candidates']:
                candidates_table.append({'variant': variant, 'kind': item['kind'], 'block': item['block'], 'roles': ','.join(item['roles']),
                                         'select_bce': item['scores']['select']['bce'], 'dev_accuracy': item['scores']['dev']['accuracy'],
                                         'checkpoint': str((common.RUNS[variant] / f'checkpoints/{item["kind"]}/epoch{item["block"]:03d}.pt').relative_to(ROOT))})
    common.table(STATE / 'test_distribution_all_models.csv', all_distribution)
    common.table(STATE / 'selected_candidates.csv', candidates_table)
    lines = ['# V12阶段结果', '', f'阶段{stage}已复核；继续后续阶段：{result["continue"]}。', '',
             '原因：' + result['reason'], '', '最好已报比赛成绩仍0.784。所有新数据均为内部开发/代理域诊断，比赛成绩未知。', '',
             '|模型|权重|块|select BCE|dev Accuracy|角色|', '|---|---|---:|---:|---:|---|']
    for row in candidates_table:
        lines.append(f'|{row["variant"]}|{row["kind"]}|{row["block"]}|{row["select_bce"]:.5f}|{row["dev_accuracy"]:.2%}|{row["roles"]}|')
    lines.extend(['', '完整对照见stage_A或stage_B目录，分布见test_distribution_all_models.csv，曲线见figures/。',
                  '校准仅用于cal600→共同627诊断，不用于测试预测；阶段C不再把627当未见评价。',
                  '未自动提交、未搜索阈值/融合系数、未补种子，旧文件保留。'])
    (STATE / '阶段结果与候选.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    common.event('stage_review_completed', **result)
    return result


def register_decision_rules():
    common.freeze(STATE / 'decision_protocol.json', {'registered_at': common.timestamp(),
                  'before_stage_A_final_metrics': True, 'review_script_sha256': common.digest(Path(__file__)),
                  'stage_A': 'Late35/40rawEMA>=3of4targetAUCandFPR10recall_below_select;>=1bootstrapAUCgap95upper<0',
                  'coverage_not_required_if_both_models_fail': True,
                  'stage_B': '>=3of4AUCandFPR10gain_against_N0andD0;>=1paired95lower>0each;>=1selectPareto;activebranch',
                  'bootstrap_is_image_uncertainty_not_training_seed_significance': True,
                  'no_test_statistics_in_continuation': True, 'maximum_detector_trajectories': 6})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('register', 'variant', 'stage'))
    parser.add_argument('--variant', choices=common.VARIANTS)
    parser.add_argument('--stage', choices=('A', 'B', 'C'))
    args = parser.parse_args()
    if args.command == 'register':
        register_decision_rules()
    elif args.command == 'variant':
        variant_review(args.variant)
    else:
        stage_review(args.stage)


if __name__ == '__main__':
    main()

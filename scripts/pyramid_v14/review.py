from collections import Counter
import gc
import math

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
import torch

from architecture_methods_models_v1 import Ferret
from evidence_v9_existing import location
from pyramid_v14 import common as shared
from pyramid_v14.models import model_for


def aligned(rows, reference):
    mapping = {row['image_id']: row for row in reference}
    shared.require(set(mapping) == {row['image_id'] for row in rows}, 'Compared ID sets differ')
    result = [mapping[row['image_id']] for row in rows]
    shared.require(all(int(left['label']) == int(right['label']) for left, right in zip(rows, result)), 'Compared labels differ')
    return result


def fuse(rows, reference, fraction=.5):
    reference = aligned(rows, reference)
    output = []
    for left, right in zip(rows, reference):
        probability = fraction * float(left['probability']) + (1 - fraction) * float(right['probability'])
        limited = min(max(probability, 1e-15), 1 - 1e-15)
        output.append({**left, 'probability': probability, 'logit': math.log(limited / (1 - limited)), 'prediction': int(probability >= .5)})
    return output


def reference_rows(name, members, condition='raw'):
    folder = shared.STATE / 'reference' / name
    membership = __import__('hashlib').sha256('|'.join(row['image_id'] for row in members).encode()).hexdigest()[:16]
    path = folder / membership / (condition + '.csv')
    if path.exists():
        return shared.numeric(shared.read_rows(path))
    if name == 'S784':
        rows = fuse(reference_rows('B0', members, condition), reference_rows('FR18', members, condition))
        shared.table(path, rows)
        return rows
    source = location(name, 'dev')
    if condition == 'raw' and source.exists():
        cached = {row['image_id']: row for row in shared.numeric(shared.read_rows(source))}
        if all(row['image_id'] in cached for row in members):
            rows = [cached[row['image_id']] for row in members]
            shared.table(path, rows)
            return rows
    model = (Ferret() if name == 'FR18' else shared.old.parent.Baseline()).cuda().eval().requires_grad_(False)
    state = torch.load(location(name, 'checkpoint'), map_location='cpu', weights_only=False)
    model.load_state_dict(state['model'], strict=True)
    original = shared.bridge.legacy.state_hash(model)
    batches = shared.loader(shared.EvaluationImages(members, condition))
    output = []
    with shared.bridge.inference_settings(), torch.inference_mode():
        for batch_index, batch in enumerate(batches):
            logits = model(shared.normalized(torch.stack(batch['images']).cuda())).flatten().float().cpu().tolist()
            shared.require(all(math.isfinite(value) for value in logits), 'Nonfinite reference inference')
            for index, value in enumerate(logits):
                output.append({'image_id': batch['image_ids'][index], 'label': int(batch['labels'][index]), 'condition': condition,
                               'logit': value, 'probability': float(expit(value)), 'prediction': int(value >= 0)})
            if batch_index % 20 == 0:
                shared.status('reference_evaluation', reference=name, condition=condition, batch=batch_index + 1)
    shared.require(shared.bridge.legacy.state_hash(model) == original, 'Reference inference changed state')
    shared.table(path, output)
    shared.save(path.with_suffix('.json'), {'checkpoint_sha256': shared.digest(location(name, 'checkpoint')),
                'ID_count': len(members), 'condition': condition, 'new_training_updates': 0})
    del model, state, batches
    gc.collect(); torch.cuda.empty_cache()
    return output


def selected(variant):
    path = shared.STATE / f'delivery/{variant}/selection_freeze.json'
    if path.exists():
        return shared.load(path)['candidates']
    history = shared.load(shared.run_path(variant) / 'history.json')
    shared.require(len(history) == 40, 'Incomplete trajectory cannot be selected')
    definitions = [('raw_BCE_best', 'raw', min(history, key=lambda row: (row['weights']['raw']['selection']['bce'], row['block']))),
                   ('early5to20', 'raw', min(history[4:20], key=lambda row: (row['weights']['raw']['selection']['bce'], row['block']))),
                   ('matched35', 'raw', history[34])]
    if 'ema' in shared.weight_kinds():
        definitions.append(('EMA_BCE_best', 'ema', min(history[5:], key=lambda row: (row['weights']['ema']['selection']['bce'], row['block']))))
    candidates = {}
    for role, kind, record in definitions:
        item = candidates.setdefault((kind, record['block']), {'kind': kind, 'block': record['block'], 'roles': [],
                                     'selection_metrics': record['weights'][kind]['selection'],
                                     'checkpoint_sha256': record['weights'][kind]['checkpoint_sha256']})
        item['roles'].append(role)
    shared.freeze(path, {'variant': variant, 'candidates': list(candidates.values()), 'frozen_at': shared.timestamp(),
                         'selection_role': shared.select_role(variant), 'test_used_for_selection': False,
                         'calibration_or_target_used_for_selection': False, 'threshold': .5})
    return list(candidates.values())


def checkpoint_model(variant, kind, block):
    path = shared.run_path(variant) / f'checkpoints/{kind}/block{block:03d}.pt'
    payload = torch.load(path, map_location='cpu', weights_only=False)
    model = model_for(variant).cuda().eval().requires_grad_(False)
    model.load_state_dict(payload['model'], strict=True)
    return model


def submission(path, rows):
    template = shared.read_rows(shared.bridge.current.DATA / 'sample_submission.csv')
    mapping = {row['image_id']: row for row in rows}
    shared.require(set(mapping) == {row['image_id'] for row in template} and len(rows) == 1000, 'Official IDs differ')
    values = [{'image_id': row['image_id'], 'label': mapping[row['image_id']]['prediction']} for row in template]
    shared.table(path, values)
    return {'submission': str(path.relative_to(shared.ROOT)), 'sha256': shared.digest(path),
            'predicted_AI': sum(int(row['label']) for row in values), 'competition_accuracy': None}


def curves(variant):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot
    history = shared.load(shared.run_path(variant) / 'history.json')
    output = shared.STATE / 'figures'
    output.mkdir(exist_ok=True)
    with pyplot.rc_context({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42}):
        figure, axes = pyplot.subplots(1, 3, figsize=(12, 3.5), layout='constrained')
        blocks = [row['block'] for row in history]
        axes[0].plot(blocks, [row['train_BCE'] for row in history], ':', color='gray', label='Train augmented')
        axes[1].plot(blocks, [row['train_accuracy'] for row in history], ':', color='gray', label='Train augmented')
        for kind, color in [('raw', '#0072B2'), ('ema', '#D55E00')]:
            if kind not in shared.weight_kinds():
                continue
            for axis, key in zip(axes, ['bce', 'accuracy', 'auc']):
                axis.plot(blocks, [row['weights'][kind]['selection'][key] for row in history], color=color, label=kind)
        for axis, title in zip(axes, ['BCE', 'Accuracy', 'AUC']):
            axis.set_title(title); axis.set_xlabel('175-update block'); axis.legend()
        figure.suptitle('V14 ' + variant + '; unsmoothed selection curves; train inputs differ')
        figure.savefig(output / (variant + '.png'), dpi=120)
        figure.savefig(output / (variant + '.pdf'))
        pyplot.close(figure)


def review(variant):
    destination = shared.STATE / 'delivery' / variant
    proof = destination / 'verification.json'
    if proof.exists():
        shared.require(shared.load(proof)['passed'], 'Invalid review receipt')
        return
    items = selected(variant)
    candidates = {(item['kind'], item['block']) for item in items}
    replay_states = candidates | {(kind, 40) for kind in shared.weight_kinds()}
    mapping = {row['image_id']: row for row in shared.role('dev1200')}
    source_run = shared.run_path(variant)
    submissions, replay_checks = [], []
    for kind, block in sorted(replay_states):
        folder = destination / f'{kind}_block{block:03d}'
        shared.status('candidate_replay', variant=variant, kind=kind, block=block)
        model = checkpoint_model(variant, kind, block)
        original_hash = shared.bridge.legacy.state_hash(model)
        expected = shared.numeric(shared.read_rows(source_run / f'select/{kind}/block{block:03d}.csv'))
        repeated = shared.predict(model, shared.loader(shared.EvaluationImages(shared.role(shared.select_role(variant)))))
        maximum = max(abs(left['logit'] - right['logit']) for left, right in zip(expected, aligned(expected, repeated)))
        shared.require(maximum == 0, 'Independent selection replay differs')
        shared.table(folder / 'selection_replay.csv', repeated)
        replay_checks.append({'kind': kind, 'block': block, 'max_logit_error': maximum})
        if (kind, block) in candidates:
            native = repeated if shared.select_role(variant) == 'dev1200' else shared.predict(model, shared.loader(shared.EvaluationImages(shared.role('dev1200'))))
            shared.table(folder / 'dev1200.csv', native)
            shared.table(folder / 'dev_groups.csv', shared.group_metrics(native, mapping))
            processed = []
            panel = shared.role(shared.panel_role(variant))
            for condition in shared.CONDITIONS + shared.BOUNDARIES:
                shared.status('frozen_boundary_evaluation', variant=variant, kind=kind, block=block, condition=condition)
                rows = shared.predict(model, shared.loader(shared.EvaluationImages(panel, condition)))
                shared.table(folder / 'conditions' / (condition + '.csv'), rows)
                processed.append({'condition': condition, **shared.metrics(rows)})
            shared.table(folder / 'processing_summary.csv', processed)
            if shared.select_role(variant) != 'dev1200':
                cal_panel = shared.role('cal_panel256')
                cal_processed = []
                for condition in shared.CONDITIONS:
                    cal_processed.extend(shared.predict(model, shared.loader(shared.EvaluationImages(cal_panel, condition))))
                shared.table(folder / 'cal_processing.csv', cal_processed)
            fit_panel = shared.role('fit_panel' + shared.fit_role(variant)[3:])
            fit_rows = shared.predict(model, shared.loader(shared.EvaluationImages(fit_panel)))
            shared.table(folder / 'fit_diagnostic.csv', fit_rows)
            shared.table(folder / 'fit_groups.csv', shared.group_metrics(fit_rows, {row['image_id']: row for row in fit_panel}))
            if variant.startswith('T_'):
                target = shared.predict(model, shared.loader(shared.EvaluationImages(shared.role('target627'))))
                shared.table(folder / 'target.csv', target)
                cal_ids = {row['image_id'] for row in shared.role('cal600')}
                calibration = [row for row in native if row['image_id'] in cal_ids]
                labels = np.array([row['label'] for row in calibration])
                logits = np.array([row['logit'] for row in calibration])
                result = minimize_scalar(lambda bias: float(np.mean(np.logaddexp(0, logits + bias) - labels * (logits + bias))), bounds=(-20, 20), method='bounded')
                shifted = [{**row, 'logit': row['logit'] + float(result.x)} for row in target]
                shared.save(folder / 'target_calibration_diagnostic.json', {'target': shared.metrics(target), 'bias_only_target': shared.metrics(shifted),
                            'bias_from_cal600': float(result.x), 'test_calibration_applied': False})
            tests = shared.predict(model, shared.loader(shared.TestImages()))
            shared.table(folder / 'test_predictions.csv', tests)
            if shared.recipe(variant) == 'H1':
                partner = shared.numeric(shared.read_rows(location('FR18', 'test')))
                combined = fuse(tests, partner)
                name = 'FR18_equal'
            else:
                partner = shared.numeric(shared.read_rows(shared.ROOT / 'research/competition_feedback_20261129/B0_40_FR18_equal_probability/test_predictions.csv'))
                combined = fuse(tests, partner, 1 / 3)
                name = 'S784_third'
            for system, values in [('single', tests), (name, combined)]:
                entry = submission(folder / f'submission_V14_{variant}_{kind}_block{block:03d}_{system}_s17.csv', values)
                submissions.append({'variant': variant, 'kind': kind, 'block': block, 'system': system, **entry})
            if shared.recipe(variant) == 'G1':
                predictor_diagnostic(model, folder)
        shared.require(original_hash == shared.bridge.legacy.state_hash(model), 'Inference modified model')
        del model
        gc.collect(); torch.cuda.empty_cache()
    shared.table(destination / 'submissions.csv', submissions)
    curves(variant)
    shared.save(proof, {'passed': True, 'variant': variant, 'replay_checks': replay_checks,
                'submissions': len(submissions), 'test_used_after_freeze_only': True, 'new_training_updates': 0})
    refresh_catalog()
    shared.event('variant_delivery_completed', variant=variant, submissions=len(submissions))


def refresh_catalog():
    rows = []
    for path in sorted((shared.STATE / 'delivery').glob('*/submissions.csv')):
        rows.extend(shared.read_rows(path))
    if rows:
        shared.table(shared.STATE / 'submission_catalog.csv', rows)


def candidate_rows(variant, kind, block, condition='raw', selection=True):
    if variant in ('R1', 'D1'):
        pool = 'select' if condition == 'raw' else 'processing'
        old_role = 'dev' if pool == 'select' else 'processing'
        rows = shared.numeric(shared.read_rows(shared.ROOT / f'runs/V13_{variant}_s17/{old_role}/{kind}/epoch{block:03d}.csv'))
    else:
        pool = 'select' if condition == 'raw' else 'processing'
        rows = shared.numeric(shared.read_rows(shared.run_path(variant) / f'{pool}/{kind}/block{block:03d}.csv'))
    return [row for row in rows if row['condition'] == condition]


def bootstrap_mean_auc(first, second, iterations=2000):
    labels = np.array([row['label'] for row in first[0]])
    positive, negative = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    first_values = np.array([[row['logit'] for row in rows] for rows in first])
    second_values = np.array([[row['logit'] for row in aligned(left, right)] for left, right in zip(first, second)])
    from scipy.stats import rankdata
    def auc(values, identities):
        sampled_labels = labels[identities]
        sampled = values[:, identities]
        ranks = rankdata(sampled, axis=1)
        positive_count = len(positive)
        return ((ranks[:, sampled_labels == 1].sum(1) - positive_count * (positive_count + 1) / 2) / (positive_count * len(negative))).mean()
    random = np.random.default_rng(17)
    differences = []
    for unused in range(iterations):
        identities = np.concatenate((random.choice(negative, len(negative)), random.choice(positive, len(positive))))
        differences.append(auc(first_values, identities) - auc(second_values, identities))
    return {'lower95': float(np.quantile(differences, .025)), 'upper95': float(np.quantile(differences, .975)), 'iterations': iterations}


def gate(candidate, parent):
    path = shared.STATE / f'decisions/{candidate}_vs_{parent}.json'
    if path.exists():
        return shared.load(path)
    diagnostics, processed_gain, original_change, system_change, group_changes = [], [], [], [], []
    for kind in shared.weight_kinds():
        for block in (35, 40):
            shared.status('paired_comparison', candidate=candidate, reference=parent, kind=kind, block=block)
            left, right = candidate_rows(candidate, kind, block), candidate_rows(parent, kind, block)
            right = aligned(left, right)
            one, two = shared.metrics(left), shared.metrics(right)
            original_change.append(one['balanced_accuracy'] - two['balanced_accuracy'])
            first, second = [], []
            for condition in shared.CONDITIONS:
                first.append(candidate_rows(candidate, kind, block, condition))
                second.append(aligned(first[-1], candidate_rows(parent, kind, block, condition)))
            change = float(np.mean([shared.metrics(before)['auc'] - shared.metrics(after)['auc'] for before, after in zip(first, second)]))
            processed_gain.append(change)
            interval = bootstrap_mean_auc(first, second)
            selected = shared.role(shared.select_role(candidate))
            selection_map = {row['image_id']: row for row in selected}
            partner_name = 'FR18' if shared.recipe(candidate) == 'H1' else 'S784'
            fraction = .5 if partner_name == 'FR18' else 1 / 3
            partner = reference_rows(partner_name, selected)
            combined_left, combined_right = fuse(left, partner, fraction), fuse(right, partner, fraction)
            native_system_change = shared.metrics(combined_left)['balanced_accuracy'] - shared.metrics(combined_right)['balanced_accuracy']
            panel = shared.role(shared.panel_role(candidate))
            system_processing = []
            for condition, before, after in zip(shared.CONDITIONS, first, second):
                partner = reference_rows(partner_name, panel, condition)
                system_processing.append(shared.metrics(fuse(before, partner, fraction))['balanced_accuracy'] - shared.metrics(fuse(after, partner, fraction))['balanced_accuracy'])
            changes = []
            for label, group in [(1, '1024x1024'), (0, 'short_gt600')]:
                choose = lambda rows: [row for row in rows if row['label'] == label and shared.old.historical_group(selection_map[row['image_id']]) == group]
                before, after = choose(combined_left), choose(combined_right)
                changes.append(shared.metrics(before)['accuracy'] - shared.metrics(after)['accuracy'] if before else 0.)
            group_changes.append(changes)
            system_change.append((native_system_change, float(np.mean(system_processing))))
            diagnostics.append({'kind': kind, 'block': block, 'processing_average_AUC_change': change,
                                'native_BA_change': original_change[-1], 'processing_AUC_image_bootstrap': interval,
                                'system_native_BA_change': native_system_change, 'system_processing_BA_change': float(np.mean(system_processing)),
                                'system_difficult_AI_and_real_recall_changes': changes})
    required_positive = 2 if shared.weight_kinds() == ('raw',) else 3
    mechanism = sum(value > 0 for value in processed_gain) >= required_positive and np.mean(original_change) >= 0 and any(row['processing_AUC_image_bootstrap']['lower95'] > 0 for row in diagnostics)
    system = np.mean([row[0] for row in system_change]) >= 0 and sum(row[1] > 0 for row in system_change) >= required_positive and not any(all(row[index] < 0 for row in group_changes) for index in (0, 1))
    result = {'candidate': candidate, 'parent': parent, 'mechanism_supported': bool(mechanism), 'system_supported': bool(system),
              'continue': bool(mechanism or system), 'processing_mean_AUC_gain': float(np.mean(processed_gain)),
              'system_processing_mean_BA_gain': float(np.mean([row[1] for row in system_change])),
              'native_mean_BA_change': float(np.mean(original_change)), 'states': diagnostics,
              'test_or_calibration_used_for_gate': False, 'single_seed_correlated_states': True,
              'evaluated_weight_kinds': list(shared.weight_kinds()), 'required_positive_states': required_positive}
    shared.freeze(path, result)
    return result


def predictor_diagnostic(model, folder):
    members = shared.role('select_panel256')
    batches = shared.loader(shared.EvaluationImages(members))
    rows, details, predictions, metadata = [], [[] for unused in range(4)], [[] for unused in range(4)], []
    from pyramid_v14.models import pyramid
    with torch.inference_mode():
        for batch in batches:
            images = torch.stack(batch['images']).cuda()
            detail, coarse = pyramid(images)
            predicted = model.predictor(coarse)
            metadata.extend(zip(batch['image_ids'], batch['labels'].int().tolist()))
            for scale in range(4):
                details[scale].extend(detail[scale].cpu().unbind(0))
                predictions[scale].extend(predicted[scale].cpu().unbind(0))
            for index, identity in enumerate(batch['image_ids']):
                for scale, (actual, correction) in enumerate(zip(detail, predicted)):
                    residual = actual[index] - correction[index]
                    baseline = actual[index]
                    rows.append({'image_id': identity, 'label': int(batch['labels'][index]), 'scale': scale,
                                 'L1': float(residual.abs().mean()), 'zero_L1': float(baseline.abs().mean()),
                                 'MSE': float(residual.square().mean()), 'zero_MSE': float(baseline.square().mean())})
    shared.table(folder / 'predictor_diagnostic.csv', rows)
    groups = {label: sorted([index for index, item in enumerate(metadata) if item[1] == label], key=lambda index: metadata[index][0]) for label in (0, 1)}
    permuted = list(range(len(metadata)))
    for indices in groups.values():
        for index, replacement in zip(indices, indices[1:] + indices[:1]):
            permuted[index] = replacement
    interventions = []
    with torch.inference_mode():
        for mode in ('native', 'zero_g', 'within_class_shuffle_g'):
            changed = []
            for offset in range(0, len(metadata), 8):
                inputs = []
                for scale in range(4):
                    detail = torch.stack(details[scale][offset:offset + 8]).cuda()
                    replacement = predictions[scale][offset:offset + 8] if mode != 'within_class_shuffle_g' else [predictions[scale][permuted[index]] for index in range(offset, min(offset + 8, len(metadata)))]
                    correction = torch.zeros_like(detail) if mode == 'zero_g' else torch.stack(replacement).cuda()
                    inputs.append((detail - correction) / model.scales[scale])
                features = model.entries[0](inputs[0])
                for index, merge in enumerate(model.merges, 1):
                    features = merge(torch.cat((features, model.entries[index](inputs[index])), 1))
                logits = model.classifier(model.tail(features).mean((-2, -1))).flatten().cpu().tolist()
                for index, value in enumerate(logits, offset):
                    changed.append({'image_id': metadata[index][0], 'label': metadata[index][1], 'logit': value,
                                    'probability': float(expit(value)), 'prediction': int(value >= 0)})
            interventions.append({'mode': mode, **shared.metrics(changed)})
    shared.table(folder / 'predictor_interventions.csv', interventions)


def transfer_report(variant):
    parent = 'D1' if variant == 'T_H1' else shared.load(shared.STATE / 'transfer_choice.json')['parent_transfer']
    output = []
    for kind in shared.weight_kinds():
        for block in (35, 40):
            model = checkpoint_model(variant, kind, block)
            rows = shared.predict(model, shared.loader(shared.EvaluationImages(shared.role('target627'))))
            shared.table(shared.STATE / f'transfer/{variant}/{kind}_block{block:03d}.csv', rows)
            if parent == variant:
                reference = rows
            elif parent == 'D1':
                reference = shared.numeric(shared.read_rows(shared.ROOT / f'runs/V13_D1_s17/target/{kind}/epoch{block:03d}.csv'))
            else:
                reference = shared.numeric(shared.read_rows(shared.STATE / f'transfer/{parent}/{kind}_block{block:03d}.csv'))
            first, second = shared.metrics(rows), shared.metrics(aligned(rows, reference))
            output.append({'variant': variant, 'reference': parent, 'kind': kind, 'block': block,
                           **{key: first[key] for key in first}, **{key + '_difference': first[key] - second[key] for key in ['auc', 'balanced_accuracy', 'AI_recall_at_FPR10', 'real_recall', 'AI_recall']}})
            del model
            gc.collect(); torch.cuda.empty_cache()
    shared.table(shared.STATE / f'transfer/{variant}/comparison.csv', output)


def finish():
    shared.verify_contract()
    completed = [path.name for path in (shared.STATE / 'models').iterdir() if (path / 'result.json').exists()]
    submissions = shared.read_rows(shared.STATE / 'submission_catalog.csv')
    template = [row['image_id'] for row in shared.read_rows(shared.bridge.current.DATA / 'sample_submission.csv')]
    for row in submissions:
        path = shared.ROOT / row['submission']
        values = shared.read_rows(path)
        shared.require(shared.digest(path) == row['sha256'] and len(values) == 1000 and
                       [item['image_id'] for item in values] == template and set(item['label'] for item in values) <= {'0', '1'}, 'Final submission audit failed')
    result = {'completed': True, 'variants': completed, 'formal_classifier_updates': 7000 * len(completed),
              'predictor_updates': 2000 if (shared.STATE / 'predictor/final.pt').exists() else 0,
              'submission_files': len(submissions), 'all_sources_unchanged': True, 'known_best_score': .784,
              'new_competition_scores': None, 'deployment_status': 'Awaiting supported frozen recipe and manual feedback',
              'automatic_upload': False, 'at': shared.timestamp()}
    shared.save(shared.STATE / 'completion.json', result)
    summaries = []
    for variant in completed:
        for item in shared.load(shared.STATE / f'delivery/{variant}/selection_freeze.json')['candidates']:
            kind, block = item['kind'], item['block']
            native = shared.numeric(shared.read_rows(shared.STATE / f'delivery/{variant}/{kind}_block{block:03d}/dev1200.csv'))
            summary = {'variant': variant, 'kind': kind, 'block': block, 'roles': ','.join(item['roles']), **shared.metrics(native)}
            summaries.append(summary)
    shared.table(shared.STATE / 'selected_candidates.csv', summaries)
    lines = ['# V14离线实验完成', '', '比赛最好仍以已登记0.784为参照，新候选需人工反馈。', '',
             '|模型|权重/块|原dev1200 Accuracy|BCE|角色|', '|---|---|---:|---:|---|']
    lines += [f"|{row['variant']}|{row['kind']}/{row['block']}|{row['accuracy']:.2%}|{row['bce']:.5f}|{row['roles']}|" for row in summaries]
    lines += ['', '条件追加见decisions/和transfer_choice.json；未过继续规则不等于该技术普遍无效。',
              '', '完整ID、曲线、分组、固定块配对区间、提交哈希及训练侧诊断均保留；没有自动提交。']
    (shared.STATE / '完整结果与候选.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    shared.status('completed_offline_waiting_manual_feedback', **result)
    shared.event('offline_work_completed', completed=completed, submission_files=len(submissions))

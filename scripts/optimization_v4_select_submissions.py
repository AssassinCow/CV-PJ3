import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import torch

import optimization_v4 as experiment

STATE = experiment.STATE
OUTPUT = STATE / 'submission_selection_skill_review'
SKILL = Path('C:/Users/LZX/.codex/skills/pj3-checkpoint-selection-temp')
CHOICES = [
    ('E0', 'ema', 35, 'primary', 2, 'EMA原图BCE最佳，保留GJ强基线并检验参数平均。'),
    ('E0', 'ema', 30, 'backup', None, 'EMA处理BCE最佳且在降学习率前，代表不同选点假设。'),
    ('E1', 'raw', 39, 'primary', 3, '普通权重全程处理BCE最低，原图已处于有效平台，补齐此前遗漏。'),
    ('E1', 'raw', 35, 'backup', None, '普通权重原图BCE和Accuracy同时最佳，作为39轮的原图取舍对照。'),
    ('E1', 'ema', 36, 'backup', None, 'EMA原图Accuracy最佳，与最低BCE的40轮有不同判断，保留Accuracy假设。'),
    ('E1', 'ema', 24, 'backup', None, 'EMA处理BCE最佳且更早，保留提前停止及处理取舍对照。'),
    ('P1', 'raw', 34, 'primary', 4, '普通权重原图BCE及Accuracy最佳，不能仅因EMA更稳就忽略此点。'),
    ('P1', 'ema', 36, 'backup', None, 'EMA原图BCE及Accuracy最佳，保留参数平均的匹配对照。'),
    ('P1', 'ema', 33, 'backup', None, 'EMA处理BCE最佳，原图有所回退，作为处理优先的备选。'),
]


def identity(variant, kind, epoch):
    return f'{variant}_{kind}_epoch{epoch:03d}'


def read_records(variant):
    records = experiment.bridge.read_metrics(experiment.RUNS[variant] / 'metrics.jsonl')
    experiment.require([row['epoch'] for row in records] == list(range(1, 41)), 'Incomplete40epoch trajectory')
    return records


def load_candidate(variant, kind, epoch):
    target = experiment.RUNS[variant]
    source = target / f'checkpoints/{kind}/epoch{epoch:03d}.pt'
    receipt = experiment.bridge.load_json(target / f'verification/{kind}/epoch{epoch:03d}.json')
    saved = torch.load(source, map_location='cpu', weights_only=False)
    experiment.require(saved['kind'] == kind and saved['epoch'] == epoch and saved['global_step'] == epoch * 175,
                       'Checkpoint identity mismatch')
    experiment.require(experiment.file_sha256(source) == receipt['checkpoint_sha256'] and
                       experiment.bridge.digest(saved['model']) == receipt['model_state_sha256'], 'Checkpoint tensor/hash mismatch')
    experiment.require(all(bool(torch.isfinite(value).all()) for value in saved['model'].values()), 'Nonfinite model')
    record = read_records(variant)[epoch - 1]
    values = record['weights'][kind]
    dev = experiment.numeric(experiment.read_csv(target / f'dev/{kind}/epoch{epoch:03d}.csv'))
    diagnostics = experiment.numeric(experiment.read_csv(target / f'diagnostics/{kind}/epoch{epoch:03d}.csv'))
    recomputed = experiment.independent_metrics(dev)
    experiment.require(all(abs(recomputed[name] - values['dev'][name]) <= 1e-10 for name in recomputed), 'Native metrics mismatch')
    for condition in ('JPEG85', experiment.BOUNDARIES[1]):
        panel = [row for row in diagnostics if row['condition'] == condition]
        experiment.require(len(panel) == 256, 'Common diagnostic coverage mismatch')
        checked = experiment.independent_metrics(panel)
        experiment.require(all(abs(checked[name] - values['conditions'][condition][name]) <= 1e-10 for name in checked),
                           'Panel metrics mismatch')
    prediction_source = target / f'test/{kind}/epoch{epoch:03d}.csv'
    tests = experiment.numeric(experiment.read_csv(prediction_source))
    experiment.require(experiment.file_sha256(prediction_source) == receipt['test_predictions_sha256'], 'Test predictions changed')
    experiment.check_test(tests, experiment.read_csv(experiment.DATA / 'sample_submission.csv'))
    return {'id': identity(variant, kind, epoch), 'run_id': target.name, 'variant': variant, 'kind': kind, 'epoch': epoch,
            'global_step': epoch * 175, 'checkpoint': str(source.relative_to(ROOT)), 'checkpoint_sha256': receipt['checkpoint_sha256'],
            'model_state_sha256': receipt['model_state_sha256'], 'predictions_csv': str(prediction_source.relative_to(ROOT)),
            'predictions_sha256': receipt['test_predictions_sha256'], 'threshold': 0.5,
            'development': recomputed, 'conditions': values['conditions'], 'boundary_bce': values['boundary_bce'],
            'training_accuracy': record['train_accuracy'], 'training_bce': record['train_bce'],
            'original_replay_receipt': str((target / f'verification/{kind}/epoch{epoch:03d}.json').relative_to(ROOT)),
            'predicted_real': sum(row['prediction'] == 0 for row in tests), 'predicted_AI': sum(row['prediction'] == 1 for row in tests)}


def pool():
    entries = {}
    coverage = []
    for variant in ('E0', 'E1', 'P1'):
        records = read_records(variant)
        for kind in ('raw', 'ema'):
            roles = [
                ('native_BCE_minimum', lambda row: (row['weights'][kind]['dev']['bce'], row['epoch'])),
                ('native_Accuracy_maximum', lambda row: (-row['weights'][kind]['dev']['accuracy'], row['weights'][kind]['dev']['bce'], row['epoch'])),
                ('processing_BCE_minimum', lambda row: (row['weights'][kind]['boundary_bce'], row['weights'][kind]['dev']['bce'], row['epoch'])),
            ]
            for role, criterion in roles:
                chosen = min(records, key=criterion)
                key = (variant, kind, chosen['epoch'])
                entries.setdefault(key, []).append(role)
                coverage.append({'variant': variant, 'kind': kind, 'role': role, 'epoch': chosen['epoch'], 'id': identity(*key)})
        for epoch, role in ((20, 'predeclared_fixed20_control'), (25, 'earlier_learned_curve_representative')):
            key = (variant, 'raw' if epoch == 20 else 'ema', epoch)
            entries.setdefault(key, []).append(role)
            coverage.append({'variant': variant, 'kind': key[1], 'role': role, 'epoch': epoch, 'id': identity(*key)})
    original = experiment.read_csv(STATE / 'selected_candidates.csv')
    for row in original:
        key = (row['variant'], row['kind'], int(row['epoch']))
        entries.setdefault(key, []).extend('original_protocol_' + value for value in row['roles'].split(';'))
    for variant, kind, epoch, role, priority, reason in CHOICES:
        entries.setdefault((variant, kind, epoch), []).append('current_skill_' + role)
    return entries, coverage


def main():
    experiment.require(not (OUTPUT / 'selection_freeze.json').exists(), 'Selection batch already frozen; do not overwrite')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    entries, coverage = pool()
    all_candidates = []
    known = experiment.read_csv(ROOT / 'research/competition_feedback_20261127/reported_scores.csv')
    known_by_hash = {row['submission_sha256']: row for row in known}
    selected_lookup = {(variant, kind, epoch): (role, priority, reason) for variant, kind, epoch, role, priority, reason in CHOICES}
    native_files = []
    for (variant, kind, epoch), roles in entries.items():
        candidate = load_candidate(variant, kind, epoch)
        candidate['roles'] = list(dict.fromkeys(roles))
        original = next((row for row in experiment.read_csv(STATE / 'selected_candidates.csv') if row['variant'] == variant and
                         row['kind'] == kind and int(row['epoch']) == epoch), None)
        if original:
            submission = ROOT / original['submission']
            experiment.require(experiment.file_sha256(submission) == original['submission_sha256'], 'Original submission hash changed')
        else:
            submission = OUTPUT / 'submissions' / f'submission_{candidate["id"]}_s17.csv'
            tests = experiment.numeric(experiment.read_csv(ROOT / candidate['predictions_csv']))
            experiment.table(submission, [{'image_id': row['image_id'], 'label': row['prediction']} for row in tests])
            native_files.append(str(submission.relative_to(ROOT)))
        candidate['submission_csv'] = str(submission.relative_to(ROOT))
        candidate['submission_sha256'] = experiment.file_sha256(submission)
        historical = known_by_hash.get(candidate['submission_sha256'])
        candidate['known_competition_accuracy'] = float(historical['accuracy']) if historical else None
        candidate['known_duplicate'] = historical is not None
        candidate['submission_status'] = 'already_scored_same_output' if historical else 'no_new_score_in_local_records'
        decision = selected_lookup.get((variant, kind, epoch))
        candidate['selection'] = decision[0] if decision else 'not_in_current_submission_batch'
        candidate['priority'] = decision[1] if decision else None
        candidate['reason'] = decision[2] if decision else rejection_reason(variant, kind, epoch)
        all_candidates.append(candidate)
    module_spec = importlib.util.spec_from_file_location('pj3_checkpoint_audit', SKILL / 'scripts/audit_candidates.py')
    audit_module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(audit_module)
    audit_input = {'project_root': str(ROOT), 'goal': {'accuracy': '0.759', 'comparison': 'strictly_greater'},
                   'scoring': {'metric': 'accuracy', 'all_submission_rows_scored': True, 'count_information_allowed': True,
                               'ai_count': 500, 'prior_verified': False,
                               'evidence': 'Archived official metric says correct/1000; exact500/500 from constant submission remains conditional; counts do not choose candidates'},
                   'template_csv': 'data/versions/ai_detection_20261125/sample_submission.csv', 'candidates': all_candidates}
    experiment.save_json(OUTPUT / 'audit_input.json', audit_input)
    audit_result, protected = audit_module.audit(audit_input)
    experiment.require(all(row['status'] == 'eligible' for row in audit_result['candidates']), 'Candidate audit has invalid/missing evidence')
    experiment.save_json(OUTPUT / 'skill_audit.json', audit_result)
    audit_by_id = {row['id']: row for row in audit_result['candidates']}
    GJ_tests = experiment.numeric(experiment.read_csv(ROOT / 'research/next_round_v3_20261126/delivery/GJ/all_epochs/epoch034/test_predictions.csv'))
    GJ_dev = experiment.numeric(experiment.read_csv(experiment.INCUMBENT / 'dev/epoch034.csv'))
    selected = []
    for candidate in all_candidates:
        audited = audit_by_id[candidate['id']]
        candidate['count_upper_bound_conditional'] = audited['count_bounds']['maximum_accuracy']
        candidate['required_AI_precision_for_0_760_conditional'] = audited['count_bounds']['required_AI_precision']
        candidate['evidence_status'] = audited['status']
        if candidate['selection'] not in ('primary', 'backup'):
            continue
        tests = experiment.numeric(experiment.read_csv(ROOT / candidate['predictions_csv']))
        dev = experiment.numeric(experiment.read_csv(experiment.RUNS[candidate['variant']] / f'dev/{candidate["kind"]}/epoch{candidate["epoch"]:03d}.csv'))
        candidate['test_change_vs_GJ34'] = experiment.delta(GJ_tests, tests)
        candidate['dev_change_vs_GJ34'] = experiment.delta(GJ_dev, dev)
        candidate['dev_corrected_vs_GJ34'] = sum(first['prediction'] != first['label'] and second['prediction'] == second['label'] for first, second in zip(GJ_dev, dev))
        candidate['dev_broken_vs_GJ34'] = sum(first['prediction'] == first['label'] and second['prediction'] != second['label'] for first, second in zip(GJ_dev, dev))
        selected.append(candidate)
    fusion = review_fusion(known_by_hash, GJ_tests, GJ_dev)
    compare_rows = []
    for variant in ('E0', 'E1', 'P1'):
        chosen = [candidate for candidate in selected if candidate['variant'] == variant]
        primary = next(candidate for candidate in chosen if candidate['selection'] == 'primary')
        first_test = experiment.numeric(experiment.read_csv(ROOT / primary['predictions_csv']))
        first_dev = experiment.numeric(experiment.read_csv(experiment.RUNS[variant] / f'dev/{primary["kind"]}/epoch{primary["epoch"]:03d}.csv'))
        for candidate in chosen:
            tests = experiment.numeric(experiment.read_csv(ROOT / candidate['predictions_csv']))
            dev = experiment.numeric(experiment.read_csv(experiment.RUNS[variant] / f'dev/{candidate["kind"]}/epoch{candidate["epoch"]:03d}.csv'))
            compare_rows.append({'primary': primary['id'], 'candidate': candidate['id'], **experiment.delta(first_test, tests),
                                 'dev_flips': experiment.delta(first_dev, dev)['flips'],
                                 'dev_corrected': sum(first['prediction'] != first['label'] and second['prediction'] == second['label'] for first, second in zip(first_dev, dev)),
                                 'dev_broken': sum(first['prediction'] == first['label'] and second['prediction'] != second['label'] for first, second in zip(first_dev, dev))})
    experiment.table(OUTPUT / 'candidate_role_coverage.csv', coverage)
    experiment.table(OUTPUT / 'candidate_comparison.csv', compare_rows)
    experiment.table(OUTPUT / 'all_reviewed_candidates.csv', [flat(candidate) for candidate in all_candidates])
    experiment.table(OUTPUT / 'selected_weights.csv', [flat(candidate) for candidate in selected])
    freeze = {'at': experiment.bridge.timestamp(), 'skill': str(SKILL / 'SKILL.md'), 'objective': 'prioritize_unsubmitted_performance_candidates_and_cover_method_comparisons',
              'incumbent': {'id': 'GJ34', 'reported_accuracy': 0.759}, 'new_competition_feedback': None, 'remaining_quota': 'UNKNOWN',
              'selection_is_posthoc_skill_review': True, 'original_protocol_freezes_preserved': True,
              'selected_by_development_evidence_with_test_statistics_disclosed_as_risk': True,
              'test_count_bounds_are_conditional_only': True, 'new_training_or_inference': False, 'automatic_upload': False,
              'primary_order': ['F0_GJ34_FR18', identity('E0', 'ema', 35), identity('E1', 'raw', 39), identity('P1', 'raw', 34)],
              'selected_weights': selected, 'fixed_fusion': fusion, 'newly_exported_CSVs_from_existing_predictions': native_files}
    experiment.save_json(OUTPUT / 'selection_freeze.json', freeze)
    write_report(selected, fusion, all_candidates, compare_rows)
    experiment.save_json(OUTPUT / 'verification.json', {'passed': True, 'reviewed_candidate_models': len(all_candidates),
                         'selected_model_weights': len(selected), 'fusion_components': 2, 'threshold': 0.5,
                         'hashes_and_finite_model_tensors_verified': True, 'native_and_common_panel_metrics_independently_recomputed': True,
                         'test_ids_order_threshold_and_probability_audited_by_skill': True,
                         'duplicate_GJ34_identified': any(row['known_duplicate'] for row in all_candidates),
                         'new_training_updates': 0, 'new_image_inference': 0, 'automatic_upload': False})
    print(json.dumps({'passed': True, 'selected_model_weights': len(selected), 'reviewed': len(all_candidates),
                      'primary_order': freeze['primary_order'], 'new_training_or_inference': False}))


def rejection_reason(variant, kind, epoch):
    if (variant, kind, epoch) == ('E0', 'raw', 34):
        return '输出哈希与已测GJ34=0.759相同，保留参照，无需重复提交。'
    if (variant, kind, epoch) == ('E0', 'ema', 39):
        return '比EMA35原图多对1张，但原图和两边界BCE更差；7张开发判断不同，不自动追加相邻后期点。'
    if (variant, kind, epoch) == ('E1', 'ema', 40):
        return '原协议EMA原图BCE最佳保留；EMA36开发多对4张、两边界BCE更好，故本批优先36，不能保证其比赛更高。'
    if kind == 'raw' and epoch == 20:
        return '事前固定轮次参照保留，原图及处理判别明显未达后期候选水平，本批不优先消耗额度。'
    if kind == 'raw' and epoch == 33:
        return '普通处理最佳已审查；与原图最佳存在原图损失及类别召回取舍，优先本模型已入选的多角色候选。'
    if kind == 'ema' and epoch == 25:
        return '较早有效曲线点已覆盖，原图和处理损失不足以优先于本批代表，不因更早就追加提交。'
    return '原角色和评价保留；本批选择覆盖不同证据的少量候选，不机械用完全部权重。'


def replay_new_candidates():
    freeze = experiment.bridge.load_json(OUTPUT / 'selection_freeze.json')
    chosen = [row for row in freeze['selected_weights'] if row['variant'] == 'E1' and
              (row['kind'], row['epoch']) in (('raw', 39), ('ema', 36))]
    experiment.require(len(chosen) == 2, 'Expected two newly selected checkpoints')
    experiment.bridge.current.setup()
    development, unused_panel = experiment.bridge.panels()
    test_manifest = experiment.read_csv(experiment.bridge.current.STATE / 'test_manifest.csv')
    dev_loader = experiment.loader(experiment.LabeledEvaluation([(row, 'raw') for row in development[:8]]), batch_size=8)
    test_loader = experiment.loader(experiment.bridge.full.FullTest(test_manifest[:8]), batch_size=8)
    receipts = []
    for candidate in chosen:
        saved = torch.load(ROOT / candidate['checkpoint'], map_location='cpu', weights_only=False)
        model = experiment.PhaseNPR().cuda()
        model.load_state_dict(saved['model'], strict=True)
        checks = {}
        for role, batches, source in [('dev', dev_loader, experiment.RUNS['E1'] / f'dev/{candidate["kind"]}/epoch{candidate["epoch"]:03d}.csv'),
                                     ('test', test_loader, ROOT / candidate['predictions_csv'])]:
            expected = {row['image_id']: row for row in experiment.numeric(experiment.read_csv(source))}
            observed = experiment.predict(model, batches, forward_batch=4)
            difference = max(abs(row['logit'] - expected[row['image_id']]['logit']) for row in observed)
            experiment.require(difference <= 1e-4 and all(row['prediction'] == expected[row['image_id']]['prediction'] for row in observed),
                               'New candidate frozen-weight replay failed')
            checks[role] = {'rows': len(observed), 'maximum_logit_difference': difference, 'decisions_identical': True}
        receipts.append({'id': candidate['id'], 'checkpoint_sha256': candidate['checkpoint_sha256'], 'passed': True, 'checks': checks})
        del model, saved
        torch.cuda.empty_cache()
    experiment.save_json(OUTPUT / 'new_candidate_replay.json', {'passed': True, 'candidates': receipts,
                         'new_training_updates': 0, 'image_forward_count': 32, 'selection_or_CSVs_changed': False})
    verification = experiment.bridge.load_json(OUTPUT / 'verification.json')
    verification.update(new_image_inference=32, new_candidates_independent_FP32_replay_passed=True,
                        replay_receipt='new_candidate_replay.json')
    experiment.save_json(OUTPUT / 'verification.json', verification)
    path = OUTPUT / '提交权重选择说明.md'
    with path.open('a', encoding='utf-8') as handle:
        handle.write('\n新增的E1普通39、EMA36完成独立加载后的FP32回放，各8张开发图和8张测试图，共32张次。'
                     '保存的logit与判断一致性通过，未重新选择候选、改动CSV或开展训练。收据见new_candidate_replay.json。\n')
    print(json.dumps({'passed': True, 'new_candidate_replay_images': 32, 'selection_changed': False}))


def flat(candidate):
    values = candidate['development']
    return {'id': candidate['id'], 'variant': candidate['variant'], 'kind': candidate['kind'], 'epoch': candidate['epoch'],
            'selection': candidate['selection'], 'priority': candidate['priority'], 'roles': ';'.join(candidate['roles']),
            'dev_accuracy': values['accuracy'], 'dev_bce': values['bce'], 'dev_auc': values['auc'],
            'dev_real_recall': values['real_recall'], 'dev_AI_recall': values['fake_recall'], 'boundary_bce': candidate['boundary_bce'],
            'predicted_real': candidate['predicted_real'], 'predicted_AI': candidate['predicted_AI'],
            'count_upper_bound_conditional': candidate['count_upper_bound_conditional'],
            'known_competition_accuracy': candidate['known_competition_accuracy'], 'reason': candidate['reason'],
            'checkpoint': candidate['checkpoint'], 'checkpoint_sha256': candidate['checkpoint_sha256'],
            'model_state_sha256': candidate['model_state_sha256'], 'submission': candidate['submission_csv'],
            'submission_sha256': candidate['submission_sha256']}


def review_fusion(known_by_hash, incumbent_test, incumbent_dev):
    receipt = experiment.bridge.load_json(STATE / 'F0/verification.json')
    inputs = experiment.bridge.load_json(STATE / 'F0/input_identity_review.json')
    experiment.require(receipt['passed'] and inputs['passed'] and receipt['weights'] == [0.5, 0.5], 'Fusion identity not verified')
    submission = ROOT / receipt['submission']
    experiment.require(experiment.file_sha256(submission) == receipt['submission_sha256'], 'Fusion CSV changed')
    components = [experiment.INCUMBENT / 'checkpoints/epoch034.pt',
                  ROOT / 'runs/AM1R1_FR_ferretnet_S_median3_native512_J0_s17/checkpoints/epoch018.pt']
    models = []
    for source, expected in zip(components, inputs['inputs']):
        saved = torch.load(source, map_location='cpu', weights_only=False)
        experiment.require(experiment.bridge.digest(saved['model']) == expected['model_state_sha256'], 'Fusion component model changed')
        models.append({'checkpoint': str(source.relative_to(ROOT)), 'checkpoint_sha256': experiment.file_sha256(source),
                       'model_state_sha256': expected['model_state_sha256']})
    dev = experiment.numeric(experiment.read_csv(STATE / 'F0/development_predictions.csv'))
    tests = experiment.numeric(experiment.read_csv(STATE / 'F0/test_predictions.csv'))
    experiment.check_test(tests, experiment.read_csv(experiment.DATA / 'sample_submission.csv'))
    exported = experiment.read_csv(submission)
    experiment.require([int(row['label']) for row in exported] == [row['prediction'] for row in tests], 'Fusion submission predictions differ')
    common = experiment.read_csv(STATE / 'F0/comparison.csv')
    boundary = sum(float(row['bce']) for row in common if row['method'] == 'F0' and row['condition'] in experiment.BOUNDARIES) / 2
    return {'id': 'F0_GJ34_FR18', 'priority': 1, 'components': models, 'weights': [0.5, 0.5], 'aggregation': 'mean_probability',
            'development': experiment.independent_metrics(dev), 'boundary_bce': boundary,
            'predicted_real': sum(row['prediction'] == 0 for row in tests), 'predicted_AI': sum(row['prediction'] == 1 for row in tests),
            'test_changes_vs_GJ34': experiment.delta(incumbent_test, tests),
            'dev_corrected_vs_GJ34': sum(first['prediction'] != first['label'] and second['prediction'] == second['label'] for first, second in zip(incumbent_dev, dev)),
            'dev_broken_vs_GJ34': sum(first['prediction'] == first['label'] and second['prediction'] != second['label'] for first, second in zip(incumbent_dev, dev)),
            'submission': receipt['submission'], 'submission_sha256': receipt['submission_sha256'],
            'competition_accuracy': float(known_by_hash[receipt['submission_sha256']]['accuracy']) if receipt['submission_sha256'] in known_by_hash else None}


def write_report(selected, fusion, all_candidates, comparisons):
    lines = ['# 按选点skill复核的OPT4提交权重', '',
             '这是用户要求的事后探索性复核，原实验contract和原候选freeze均保留。本地新增成绩记录为空，已测最好仍为GJ34=0.759。',
             '本批复核全部40轮普通/EMA的原图BCE、Accuracy、处理BCE最优，包含较早有效点和固定20轮。依据曲线、共同开发条件及逐图变化决定候选，测试数量只作风险披露。', '',
             '## 提交顺序', '',
             '| 顺序 | 系统 | 原图开发Acc | 原图BCE | 两边界BCE | 测试真实/AI |', '|---:|---|---:|---:|---:|---|',
             f'| 1 | F0，GJ34+FR18，各0.5概率平均 | {fusion["development"]["accuracy"]:.2%} | {fusion["development"]["bce"]:.4f} | '
             f'{fusion["boundary_bce"]:.4f} | {fusion["predicted_real"]}/{fusion["predicted_AI"]} |']
    primary = sorted([candidate for candidate in selected if candidate['selection'] == 'primary'], key=lambda row: row['priority'])
    for row in primary:
        lines.append(f'| {row["priority"]} | {row["variant"]} {row["kind"]}第{row["epoch"]}轮 | {row["development"]["accuracy"]:.2%} | '
                     f'{row["development"]["bce"]:.4f} | {row["boundary_bce"]:.4f} | {row["predicted_real"]}/{row["predicted_AI"]} |')
    lines.extend(['', '若只有一次且目标是争取当前最好，优先F0；若要先验证单模型EMA的作用，优先E0 EMA35。有两次可分别测F0与E0 EMA35。',
                  'E1普通39与P1普通34覆盖增强和结构机制，优先级低于上述两份。本批备选不要求全部提交；当前实际剩余额度未知，不自动上传。', '',
                  '## 为什么调整此前全选EMA的建议', '',
                  '- EMA降低跨轮波动已在测试集证实，但不能据此认定固定某一轮的Accuracy必然更高。普通权重的原图与处理最佳必须一起审查。',
                  '- E1普通39轮是全程普通权重处理BCE最低点0.2356，之前仅冻结EMA处理最佳24轮，遗漏了这一候选。现在从已保存预测生成CSV，未重训或重新预测。',
                  '- E1普通39比35轮原图少对4张，原图BCE较高，但JPEG85和0.75缩放边界BCE、AUC均更好；原图是真召回下降、AI召回上升的取舍。',
                  '- E1 EMA36是全程EMA原图Accuracy最佳，比EMA40多对4张，处理BCE也更低；EMA40仍是原协议BCE最佳，原记录不改写。',
                  '- P1普通34比EMA36原图多对4张、BCE更低，两边界平均BCE相近。因此本批先测普通34，EMA36保留为稳定性对照。',
                  '- F0在原图和两个共同处理条件的BCE均改善，开发中纠正GJ34的一部分错误同时引入新错误；这是可检验的融合候选，测试收益未知。', '',
                  '## 每模型候选和文件', ''])
    for variant in ('E0', 'E1', 'P1'):
        lines.append(f'### {variant}')
        lines.append('')
        for candidate in [row for row in selected if row['variant'] == variant]:
            role = '首选' if candidate['selection'] == 'primary' else '备选'
            weight = (ROOT / candidate['checkpoint']).as_posix()
            submission = (ROOT / candidate['submission_csv']).as_posix()
            lines.append(f'- {role}，{candidate["kind"]}第{candidate["epoch"]}轮：[权重]({weight}) · [提交CSV]({submission}:1)。{candidate["reason"]}')
        lines.append('')
    lines.extend(['### F0融合系统', '',
                  f'- [固定融合提交CSV]({(ROOT / fusion["submission"]).as_posix()}:1)。该系统使用两份权重，没有单一融合权重文件。'])
    for component in fusion['components']:
        lines.append(f'- [组件权重]({(ROOT / component["checkpoint"]).as_posix()})，SHA256 `{component["checkpoint_sha256"]}`。')
    lines.extend(['', '## 本批不再追加的角色', '',
                  '- E0普通34与已测GJ34输出哈希完全相同，0.759属于同一CSV；无需重复提交。',
                  '- E0 EMA39原图比EMA35多对1张，但BCE0.0964、处理BCE0.2821均差于35轮；开发7张、测试22张不同，不据此继续扫后期相邻点。',
                  '- 普通20轮保留固定对照；相对于后期候选原图和处理判别较弱。本批不因预测更均衡而优先它。',
                  '- P1普通33是普通处理BCE最优0.2593，但原图BCE0.1234、准确率95.75%差于普通34。EMA33已覆盖处理优先假设。',
                  '- 四位置平均和四翻转TTA是新推理系统，已有诊断但无一致优势，本批保持单前向；不把它们混入主候选。', '',
                  '## 测试分布风险', '',
                  '本批不按照接近500/500排序。仅在全部1000张都计分且真假精确各500的假设下，',
                  'F0、E0 EMA35、E1普通39、P1普通34的最高可能Accuracy分别为0.872、0.801、0.883、0.827。',
                  '这些是上限，不是估计得分；先验与计分范围未升级为已核验事实，不能硬排除。',
                  '在同一假设下，要超过0.759，E0 EMA35的301个AI预测至少281个正确，AI precision要求约93.36%。稳定后的真实偏向仍是风险。',
                  '任何新候选都不能保证超过0.759；真实比赛反馈到来后单独记录，不回写成事前可靠选择器。', '',
                  '## 核验与复现', '',
                  '全部入池权重的epoch/global_step、参数有限性、模型张量哈希、配置、保存预测及原图/共同处理指标重新核验。',
                  'skill脚本核对官方1000个ID和顺序、阈值0.5、概率与logit、CSV与预测一致性，并计算条件上限。',
                  'selected_weights.csv给每个入选权重和提交路径及哈希；all_reviewed_candidates.csv包括未选原因；candidate_role_coverage.csv保留全部角色。',
                  '选择阶段的新CSV直接来自已有预测，初次选择未执行图像推理；后续必要回放另记收据。没有训练、权重修改、阈值搜索或自动上传。旧原图/处理最佳及全部逐轮权重保留。'])
    (OUTPUT / '提交权重选择说明.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import torch

import optimization_v4 as experiment
import optimization_v4_select_submissions as previous

OUTPUT = experiment.STATE / 'checkpoint_adjustment_v2'
CHOICES = [
    ('E0', 'ema', 20, 'middle_candidate', '18至22轮已形成有效开发判别，新增中期参照，检验继续拟合同来源是否损害迁移。'),
    ('E0', 'ema', 35, 'late_control', '原EMA原图BCE最佳保留，与EMA20同轨迹同推理比较。'),
    ('E1', 'ema', 7, 'early_diagnostic', '固定此前提出的早期代表，已过EMA启用首轮，开发AUC0.9635；不从6至10轮按预测均衡搜索。'),
    ('E1', 'ema', 24, 'middle_candidate', '原EMA处理BCE最佳，兼具中期拟合与处理证据，不再只提交30多轮原图最佳。'),
    ('E1', 'ema', 36, 'late_control', 'EMA原图Accuracy最佳，作为EMA7的同轨迹同权重类型晚期对照。'),
    ('E1', 'raw', 39, 'score_candidate', '普通权重处理BCE最佳，保留原冲分候选，不把晚期全部宣布无效。'),
    ('P1', 'ema', 24, 'middle_candidate', '22至26轮开发已在95%左右，新增中期候选，和EMA36检验后续拟合的取舍。'),
    ('P1', 'ema', 36, 'late_control', 'EMA原图BCE及Accuracy最佳保留，与EMA24组成同类型早晚对照。'),
    ('P1', 'raw', 34, 'score_candidate', '普通权重原图最佳保留，普通与EMA混合比较不当作纯训练时长效应。'),
]


def compare_pair(first, second):
    first_test = experiment.numeric(experiment.read_csv(ROOT / first['predictions_csv']))
    second_test = experiment.numeric(experiment.read_csv(ROOT / second['predictions_csv']))
    first_dev = experiment.numeric(experiment.read_csv(experiment.RUNS[first['variant']] / f'dev/{first["kind"]}/epoch{first["epoch"]:03d}.csv'))
    second_dev = experiment.numeric(experiment.read_csv(experiment.RUNS[second['variant']] / f'dev/{second["kind"]}/epoch{second["epoch"]:03d}.csv'))
    return {'earlier': first['id'], 'later': second['id'], 'same_variant_and_kind': first['variant'] == second['variant'] and first['kind'] == second['kind'],
            'test': experiment.delta(first_test, second_test), 'development': experiment.delta(first_dev, second_dev),
            'development_corrected': sum(left['prediction'] != left['label'] and right['prediction'] == right['label'] for left, right in zip(first_dev, second_dev)),
            'development_broken': sum(left['prediction'] == left['label'] and right['prediction'] != right['label'] for left, right in zip(first_dev, second_dev)),
            'test_error_changes_unknown': True, 'competition_scores': [None, None]}


def replay_new(candidates):
    experiment.bridge.current.setup()
    development, unused_panel = experiment.bridge.panels()
    tests = experiment.read_csv(experiment.bridge.current.STATE / 'test_manifest.csv')
    batches = {'dev': experiment.loader(experiment.LabeledEvaluation([(row, 'raw') for row in development[:8]]), batch_size=8),
               'test': experiment.loader(experiment.bridge.full.FullTest(tests[:8]), batch_size=8)}
    records = []
    for candidate in candidates:
        model = experiment.PhaseNPR().cuda()
        saved = torch.load(ROOT / candidate['checkpoint'], map_location='cpu', weights_only=False)
        model.load_state_dict(saved['model'], strict=True)
        checks = {}
        for role, loader in batches.items():
            source = ROOT / candidate['predictions_csv'] if role == 'test' else experiment.RUNS[candidate['variant']] / f'dev/{candidate["kind"]}/epoch{candidate["epoch"]:03d}.csv'
            expected = {row['image_id']: row for row in experiment.numeric(experiment.read_csv(source))}
            observed = experiment.predict(model, loader, forward_batch=4)
            difference = max(abs(row['logit'] - expected[row['image_id']]['logit']) for row in observed)
            experiment.require(difference <= 1e-4 and all(row['prediction'] == expected[row['image_id']]['prediction'] for row in observed),
                               'Independent frozen checkpoint replay differs')
            checks[role] = {'rows': len(observed), 'max_logit_difference': difference, 'decisions_identical': True}
        records.append({'id': candidate['id'], 'passed': True, 'checks': checks})
        del model, saved
        torch.cuda.empty_cache()
    return records


def main():
    experiment.require(not (OUTPUT / 'adjustment_freeze.json').exists(), 'This adjustment batch already exists')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    previous_rows = experiment.read_csv(previous.OUTPUT / 'selected_weights.csv')
    prior_by_id = {row['id']: row for row in previous_rows}
    candidates, new_candidates = [], []
    for variant, kind, epoch, role, reason in CHOICES:
        candidate = previous.load_candidate(variant, kind, epoch)
        original = prior_by_id.get(candidate['id'])
        if original:
            submission = ROOT / original['submission']
            experiment.require(experiment.file_sha256(submission) == original['submission_sha256'], 'Original CSV identity changed')
        else:
            submission = OUTPUT / 'submissions' / f'submission_OPT4_{variant}_{kind}_epoch{epoch:03d}_s17.csv'
            predictions = experiment.numeric(experiment.read_csv(ROOT / candidate['predictions_csv']))
            experiment.table(submission, [{'image_id': row['image_id'], 'label': row['prediction']} for row in predictions])
            new_candidates.append(candidate)
        candidate.update(role=role, reason=reason, roles=[role], submission_csv=str(submission.relative_to(ROOT)),
                         submission_sha256=experiment.file_sha256(submission), competition_accuracy=None)
        candidates.append(candidate)
    module_spec = importlib.util.spec_from_file_location('pj3_audit_v2', previous.SKILL / 'scripts/audit_candidates.py')
    audit_module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(audit_module)
    audit_input = {'project_root': str(ROOT), 'goal': {'accuracy': '0.759', 'comparison': 'strictly_greater'},
                   'template_csv': 'data/versions/ai_detection_20261125/sample_submission.csv',
                   'scoring': {'metric': 'accuracy', 'all_submission_rows_scored': True, 'ai_count': 500,
                               'count_information_allowed': True, 'prior_verified': False,
                               'evidence': 'Conditional population assumptions only; user authorized test-statistics-informed exploratory checkpoint adjustment'},
                   'candidates': candidates}
    audit, unused_protected = audit_module.audit(audit_input)
    experiment.require(all(row['status'] == 'eligible' for row in audit['candidates']), 'Skill audit candidate identity failed')
    experiment.save_json(OUTPUT / 'audit_input.json', audit_input)
    experiment.save_json(OUTPUT / 'skill_audit.json', audit)
    by_id = {row['id']: row for row in candidates}
    pair_keys = [('E0_ema_epoch020', 'E0_ema_epoch035'), ('E1_ema_epoch007', 'E1_ema_epoch024'),
                 ('E1_ema_epoch007', 'E1_ema_epoch036'), ('E1_ema_epoch024', 'E1_ema_epoch036'),
                 ('P1_ema_epoch024', 'P1_ema_epoch036')]
    pairs = [compare_pair(by_id[first], by_id[second]) for first, second in pair_keys]
    experiment.save_json(OUTPUT / 'paired_comparisons.json', pairs)
    window_rows = []
    distribution = experiment.read_csv(experiment.STATE / 'test_distribution_all_models.csv')
    for variant in ('E0', 'E1', 'P1'):
        for start, stop in ((6, 10), (18, 22), (22, 26), (33, 37)):
            selected = [row for row in distribution if row['variant'] == variant and row['kind'] == 'ema' and start <= int(row['epoch']) <= stop]
            window_rows.append({'variant': variant, 'kind': 'ema', 'window': f'{start}-{stop}', 'epochs': len(selected),
                                'mean_dev_accuracy': sum(float(row['dev_accuracy']) for row in selected) / len(selected),
                                'mean_dev_bce': sum(float(row['dev_bce']) for row in selected) / len(selected),
                                'mean_boundary_bce': sum(float(row['boundary_bce']) for row in selected) / len(selected),
                                'predicted_AI_min': min(int(row['predicted_AI']) for row in selected),
                                'predicted_AI_max': max(int(row['predicted_AI']) for row in selected),
                                'window_average_is_not_a_checkpoint': True})
    experiment.table(OUTPUT / 'curve_windows.csv', window_rows)
    experiment.save_json(OUTPUT / 'selection_before_replay.json', {'selected_ids': list(by_id), 'test_statistics_used': True,
                         'choice_is_exploratory': True, 'threshold': 0.5, 'new_competition_feedback_seen': False})
    replay = replay_new(new_candidates)
    experiment.save_json(OUTPUT / 'new_checkpoints_replay.json', {'passed': True, 'new_candidates': replay,
                         'image_forward_count': len(new_candidates) * 16, 'selection_changed': False})
    fusion = previous.review_fusion({}, experiment.numeric(experiment.read_csv(ROOT / 'research/next_round_v3_20261126/delivery/GJ/all_epochs/epoch034/test_predictions.csv')),
                                   experiment.numeric(experiment.read_csv(experiment.INCUMBENT / 'dev/epoch034.csv')))
    skill_by_id = {row['id']: row for row in audit['candidates']}
    flat = []
    for candidate in candidates:
        bounds = skill_by_id[candidate['id']]['count_bounds']
        flat.append({'id': candidate['id'], 'variant': candidate['variant'], 'kind': candidate['kind'], 'epoch': candidate['epoch'],
                     'role': candidate['role'], 'train_accuracy': candidate['training_accuracy'], 'train_bce': candidate['training_bce'],
                     'dev_accuracy': candidate['development']['accuracy'], 'dev_bce': candidate['development']['bce'],
                     'dev_auc': candidate['development']['auc'], 'dev_real_recall': candidate['development']['real_recall'],
                     'dev_AI_recall': candidate['development']['fake_recall'], 'boundary_bce': candidate['boundary_bce'],
                     'predicted_real': candidate['predicted_real'], 'predicted_AI': candidate['predicted_AI'],
                     'conditional_accuracy_upper': bounds['maximum_accuracy'], 'conditional_AI_precision_for0760': bounds['required_AI_precision'],
                     'checkpoint': candidate['checkpoint'], 'checkpoint_sha256': candidate['checkpoint_sha256'],
                     'submission': candidate['submission_csv'], 'submission_sha256': candidate['submission_sha256'],
                     'competition_accuracy': None, 'reason': candidate['reason']})
    experiment.table(OUTPUT / 'adjusted_candidates.csv', flat)
    coverage = experiment.read_csv(previous.OUTPUT / 'candidate_role_coverage.csv')
    for row in coverage:
        row['new_batch_role'] = by_id[row['id']]['role'] if row['id'] in by_id else 'original_candidate_preserved_outside_new_batch'
    coverage += [{'variant': row['variant'], 'kind': row['kind'], 'epoch': row['epoch'], 'id': row['id'],
                  'role': row['role'], 'new_batch_role': row['role']} for row in candidates if row['role'] in ('middle_candidate', 'early_diagnostic')]
    experiment.table(OUTPUT / 'role_coverage.csv', coverage)
    write_report(candidates, pairs, fusion)
    experiment.save_json(OUTPUT / 'adjustment_freeze.json', {'at': experiment.bridge.timestamp(),
                         'incumbent_reported_accuracy': 0.759, 'user_request': 'Adjust current checkpoint choices using observed results,skill,and experience',
                         'test_statistics_assisted_posthoc_selection': True, 'not_an_independent_validation': True,
                         'no_claim_earlier_is_better': True, 'threshold': 0.5, 'new_training_updates': 0,
                         'new_images_forwarded_for_replay_only': len(new_candidates) * 16,
                         'middle_candidates': [row['id'] for row in candidates if row['role'] == 'middle_candidate'],
                         'diagnostic_pair_priority': ['E1_ema_epoch007', 'E1_ema_epoch036'],
                         'optional_intermediate_point': 'E1_ema_epoch024',
                         'score_candidates_preserved': ['F0_GJ34_FR18', 'E1_raw_epoch039'],
                         'old_selection_freezes_not_modified': True, 'candidates': candidates, 'fixed_fusion': fusion,
                         'new_competition_feedback': None, 'automatic_upload': False})
    experiment.save_json(OUTPUT / 'verification.json', {'passed': True, 'candidate_count': len(candidates),
                         'new_submission_CSVs_from_saved_predictions': len(new_candidates), 'new_training_updates': 0,
                         'new_inference_images_for_replay': len(new_candidates) * 16,
                         'native_and_common_processing_metrics_independently_recomputed': True,
                         'hash_ID_probability_threshold_checks_passed': True, 'small_batch_replay_passed': True,
                         'original_models_CSVs_and_freezes_preserved': True, 'threshold': 0.5, 'automatic_upload': False})
    print(json.dumps({'passed': True, 'adjusted_candidates': len(candidates), 'newly_exported_early_middle_CSVs': len(new_candidates),
                      'diagnostic_pair': ['E1_EMA7', 'E1_EMA36'], 'new_training_updates': 0}))


def write_report(candidates, pairs, fusion):
    by_id = {row['id']: row for row in candidates}
    lines = ['# 当前新实验的阶段选点调整', '',
             '本次依据用户要求，补足真正早期和中期检查点；原开发最佳、原提交排序和冻结记录均保留。新比赛成绩仍未知，已测最好为GJ34=0.759。', '',
             '## 从已有比赛结果能学到什么', '',
             '- H20/22/31/37的比赛分数为0.634/0.660/0.669/0.664，说明提前停止值得检验，也说明最早并非已测最好。',
             '- GJ34比35高1.5个百分点，支持保存和检查多个阶段；单次相邻轮差异不能证明后期持续过拟合。',
             '- LJ20预测555/445得0.731，GJ34预测649/351得0.759，更均衡不保证更准。',
             '- 因此把“中期有效候选”和“真正早期诊断”加入下一批，保留晚期对照，不把所有普通权重或晚期检查点删除。', '',
             '## 每模型的阶段候选', '',
             '| 模型 | 提前候选 | 开发Acc | 开发BCE | 两边界BCE | 预测真实/AI | 同类型晚期对照 |',
             '|---|---|---:|---:|---:|---|---|']
    late_map = {'E0': 'E0_ema_epoch035', 'E1': 'E1_ema_epoch036', 'P1': 'P1_ema_epoch036'}
    for row in [candidate for candidate in candidates if candidate['role'] == 'middle_candidate']:
        late = by_id[late_map[row['variant']]]
        lines.append(f'| {row["variant"]} | EMA{row["epoch"]} | {row["development"]["accuracy"]:.2%} | {row["development"]["bce"]:.4f} | '
                     f'{row["boundary_bce"]:.4f} | {row["predicted_real"]}/{row["predicted_AI"]} | EMA{late["epoch"]}，{late["predicted_real"]}/{late["predicted_AI"]} |')
    lines.extend(['', '这些是本次优先补证的提前停止候选，不是已经证明更好的模型。每个实际提交都固定单个权重及0.5阈值，不把窗口平均指标当可提交检查点。', '',
                  '### 为什么选这些中期点', '',
                  '- E0 EMA20所在18至22轮窗口开发Acc均值95.60%，两边界BCE均值0.2599；到EMA35原图改善，但处理BCE改善有限，同时AI预测336→301。用20/35比较覆盖真正不同阶段。',
                  '- E1 EMA24已经是原EMA处理BCE最低点，无需仅因36轮原图高1.58个百分点就优先36。保留24/36的原图与处理取舍。',
                  '- P1 EMA24所在22至26轮窗口开发Acc均值95.55%，与33至37轮95.97%的差距较小；处理BCE仍较差，必须保留此代价，不保证提前有效。',
                  '- 继续保留E1普通39作为冲分候选，P1普通34作为原图最佳；用不同权重类型比较不能单独归因训练时长。', '',
                  '## 最值得补的早晚诊断', '',
                  '优先比较E1 EMA7与EMA36，两者同一训练轨迹、EMA规则、原生512推理和0.5阈值，直接检验本地开发最佳是否选晚。若还需要中间阶段，加入EMA24。',
                  'EMA7开发准确率90.67%、AUC0.9635，测试567真实/433AI；EMA36开发97.08%、AUC0.99485，测试677/323。',
                  'EMA7已过第6轮首次启用EMA的过渡，不因为它更均衡就称更好；其开发及处理判别较弱，也可能只是学习不足。第6/8/10轮保留，不继续按测试数量逐轮搜索。',
                  '7→36有156张测试判断变化，其中133张AI→真实、23张真实→AI。没有标签，不能把这些变化叫错误或纠正。',
                  '若早期实际分数更高，支持该轨迹后续拟合降低测试迁移；若更低，应保留学习不足的解释。测试数量无法预先确定哪种结果。', '',
                  '## 提交安排', '',
                  '用户希望查明选晚的影响时，先为E1 EMA7与EMA36各保留一次额度，不拿普通39替代EMA36作为纯早晚对照。',
                  '只争取当次分数时，F0固定融合和E1普通39仍有较完整开发依据；它们不因新增早期诊断而被取消。本轮不承诺提前候选胜出。',
                  'E0 EMA20、E1 EMA24、P1 EMA24是之后的中期候选。不要为了凑齐所有格子把9份全部上传；当前额度未知。', '',
                  '## 权重与CSV', ''])
    for variant in ('E0', 'E1', 'P1'):
        lines.extend([f'### {variant}', ''])
        for row in [candidate for candidate in candidates if candidate['variant'] == variant]:
            label = {'middle_candidate': '中期候选', 'early_diagnostic': '早期诊断', 'late_control': '晚期对照', 'score_candidate': '保留冲分候选'}[row['role']]
            lines.append(f'- {label}，{row["kind"]}第{row["epoch"]}轮：[权重]({(ROOT / row["checkpoint"]).as_posix()}) · '
                         f'[提交CSV]({(ROOT / row["submission_csv"]).as_posix()}:1)。{row["reason"]}')
        lines.append('')
    lines.extend([f'- F0固定融合：[提交CSV]({(ROOT / fusion["submission"]).as_posix()}:1)。组合配方不变，不重新搜索权重。', '',
                  '## 证据与限制', '',
                  '本次明确使用了无标签测试统计，是用户要求后的探索性调整；不能称纯开发选点或独立外部验证。没有恢复测试逐图标签。',
                  '全部候选重核epoch/step、权重与模型张量SHA256、参数有限性、原图及共同处理指标、测试ID/顺序和固定阈值。新引入3个权重各重放8张开发与8张测试，另有48张次FP32前向。',
                  '原训练日志中的train_accuracy/train_bce属于普通模型的增强训练统计，不能当EMA自身的训练表现。所有EMA开发指标取EMA本身推理。',
                  '旧候选文件与原冻结记录不覆盖，保留全部逐轮权重；本次没有新训练、测试训练、伪标签、阈值调整、权重融合搜索或自动提交。'])
    (OUTPUT / '阶段选点调整与提交文件.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

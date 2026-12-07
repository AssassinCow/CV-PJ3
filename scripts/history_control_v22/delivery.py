from collections import Counter
import gc
from pathlib import Path
import shutil

import numpy as np
import torch

from history_control_v22 import common as shared
from history_control_v22.bootstrap import prediction_path
from history_control_v22.decisions import endpoints
from history_control_v22.evaluation import evaluate_saved, stability
from history_control_v22.models import model_for


def load_model(name, block=40):
    folder = shared.run_path(name)
    path = folder / f'checkpoints/raw/block{block:03d}.pt'
    if not path.exists():
        config = shared.load(folder / 'config.json')
        shared.require(config.get('parent') and block <= 35, 'Checkpoint missing')
        return load_model(config['parent'], block)
    saved = torch.load(path, map_location='cpu', weights_only=False)
    shared.require(saved.get('kind') == 'raw' and 'ema' not in saved, 'Ordinary checkpoint required')
    model = model_for().cuda()
    model.load_state_dict(saved['model'], strict=True)
    return model.eval(), path


def deferred_review(candidate, parent, recipe, scope, improving_targets):
    destination = shared.STATE / 'decisions/cal600_review.json'
    if destination.exists():
        return shared.load(destination)
    values = {}
    for name in (parent, candidate):
        model, path = load_model(name)
        values[name] = evaluate_saved(model, shared.run_path(name), 40, 'cal600', shared.ALL)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    current, reference = values[candidate], values[parent]
    delta = {'core_BA': shared.macro(current, shared.CORE, 'balanced_accuracy') - shared.macro(reference, shared.CORE, 'balanced_accuracy'),
             'raw_BA': current['P0_RAW']['balanced_accuracy'] - reference['P0_RAW']['balanced_accuracy'],
             'raw_real': current['P0_RAW']['real_recall'] - reference['P0_RAW']['real_recall'],
             'core_real': shared.macro(current, shared.CORE, 'real_recall') - shared.macro(reference, shared.CORE, 'real_recall')}
    delta = {key: round(value, 12) for key, value in delta.items()}
    gate = shared.load(shared.QUEUE)['gates']['deferred_review_veto']
    guards = {'core_BA': delta['core_BA'] >= gate['core_BA_min_delta'],
              'raw_BA': delta['raw_BA'] >= gate['raw_BA_min_delta'],
              'raw_real': delta['raw_real'] >= gate['real_recall_min_delta'],
              'core_real': delta['core_real'] >= gate['real_recall_min_delta']}
    for condition in shared.TARGETS[recipe]:
        delta[condition] = {field: round(current[condition][field] - reference[condition][field], 12)
                            for field in ('balanced_accuracy', 'auc', 'real_recall')}
        guards[condition + '_BA'] = delta[condition]['balanced_accuracy'] >= gate['all_registered_targets_BA_min_delta']
        guards[condition + '_AUC'] = delta[condition]['auc'] >= gate['all_registered_targets_AUC_min_delta']
        guards[condition + '_real'] = delta[condition]['real_recall'] >= gate['all_registered_targets_real_recall_min_delta']
    direction = delta['core_BA'] >= 0
    if scope == 'target_scoped':
        direction = direction and all(delta[condition]['balanced_accuracy'] >= 0 for condition in improving_targets)
    result = {'candidate': candidate, 'parent': parent, 'scope': scope, 'delta': delta, 'guards': guards,
              'direction_passed': direction, 'passed': all(guards.values()) and direction,
              'fresh_independent_set_claimed': False, 'threshold_fitted': False,
              'replace_with_second_place': False, 'at': shared.timestamp()}
    shared.freeze(destination, result)
    return result


def test_descriptions(names):
    shared.require((shared.STATE / 'decisions/final_before_test.json').exists(), 'Test before final freeze')
    statistics = []
    for name in names:
        folder = shared.run_path(name)
        config = shared.load(folder / 'config.json')
        for block in range(35, 41):
            shared.check_pause()
            if config.get('parent') and block == 35:
                origin = prediction_path(config['parent'], block, 'test1000')
                destination = folder / 'predictions/test1000/block035.csv'
                destination.parent.mkdir(parents=True, exist_ok=True)
                if not destination.exists():
                    shutil.copyfile(origin, destination)
            else:
                model, path = load_model(name, block)
                evaluate_saved(model, folder, block, 'test1000', ('P0_RAW',))
                del model
                gc.collect()
                torch.cuda.empty_cache()
            rows = shared.numeric(shared.read_rows(folder / f'predictions/test1000/block{block:03d}.csv'))
            shared.require(len(rows) == 1000 and {row['label'] for row in rows} == {-1}, 'Test labels or row count invalid')
            statistics.append({'name': name, 'block': block, 'predicted_AI': sum(row['prediction'] for row in rows),
                               'mean_logit': float(np.mean([row['logit'] for row in rows])),
                               'unlabeled_not_accuracy': True})
        shared.save(folder / 'test_stability.json', stability(folder, role='test1000'))
    shared.table(shared.STATE / 'test_distributions.csv', statistics)
    return statistics


def submission(name, tag):
    rows = shared.numeric(shared.read_rows(shared.run_path(name) / 'predictions/test1000/block040.csv'))
    template = shared.read_rows(shared.ROOT / 'data/versions/ai_detection_20261125/sample_submission.csv')
    lookup = {row['image_id']: row for row in rows}
    identities = [row['image_id'] for row in template]
    shared.require(len(lookup) == len(identities) == 1000 and set(lookup) == set(identities), 'Official ID mismatch')
    values = [{'image_id': identity, 'label': lookup[identity]['prediction']} for identity in identities]
    path = shared.STATE / 'official_submissions' / f'submission_{name}_b40_single_{tag}.csv'
    shared.table(path, values)
    model_path = shared.run_path(name) / 'checkpoints/raw/block040.pt'
    return {'name': name, 'tag': tag, 'file': str(path.relative_to(shared.ROOT)), 'sha256': shared.digest(path),
            'checkpoint': str(model_path.relative_to(shared.ROOT)), 'checkpoint_sha256': shared.digest(model_path),
            'prediction_sha256': shared.digest(shared.run_path(name) / 'predictions/test1000/block040.csv'),
            'rows': 1000, 'AI_predictions': sum(row['label'] for row in values),
            'threshold_probability': .5, 'branch': 'native', 'pretrained': False,
            'reported_external_score': None, 'automatic_upload': False}


def figures(names, statistics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    for name in names:
        history = shared.load(shared.run_path(name) / 'history.json')
        blocks = [row['block'] for row in history]
        label = name.removeprefix('V22_')
        axes[0, 0].plot(blocks, [row['selection']['bce'] for row in history], label=label)
        axes[0, 1].plot(blocks, [row['selection']['balanced_accuracy'] for row in history], label=label)
        axes[1, 0].plot(blocks, [row['learning_rate'] for row in history], label=label)
        selected = [row for row in statistics if row['name'] == name]
        axes[1, 1].plot([row['block'] for row in selected], [row['predicted_AI'] for row in selected], label=label)
    for axis, title in zip(axes.flat, ('Raw development BCE', 'Raw development BA', 'Learning rate', 'Unlabeled test AI counts; not accuracy')):
        axis.set(title=title, xlabel='Registered block')
        axis.grid(alpha=.2)
        axis.legend(fontsize=6)
    figure.tight_layout()
    for suffix in ('png', 'pdf'):
        figure.savefig(shared.STATE / 'figures' / ('training_and_unlabeled_stability.' + suffix), dpi=180)
    plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name in names:
        values = endpoints(name)
        axes[0].scatter(values['core_BA'], values['core_AUC'], s=30)
        axes[0].annotate(name.removeprefix('V22_'), (values['core_BA'], values['core_AUC']), fontsize=7)
        tail = stability(shared.run_path(name), prefix=shared.run_path(shared.load(shared.run_path(name) / 'config.json')['parent'])
                         if shared.load(shared.run_path(name) / 'config.json').get('parent') else None)
        axes[1].plot([row['to'] for row in tail['adjacent']], [row['median_abs_drift'] for row in tail['adjacent']],
                     label=name.removeprefix('V22_'))
    axes[0].set(xlabel='Core BA', ylabel='Core AUC', title='Fixed block40 labeled endpoints')
    axes[1].set(xlabel='Adjacent block endpoint', ylabel='Median absolute logit drift', title='Labeled raw development drift')
    axes[1].legend(fontsize=6)
    figure.tight_layout()
    for suffix in ('png', 'pdf'):
        figure.savefig(shared.STATE / 'figures' / ('processing_and_labeled_stability.' + suffix), dpi=180)
    plt.close(figure)


def deliver(schedule, parent, winner, confirmation, reports):
    destination = shared.STATE / 'completion.json'
    if destination.exists():
        return
    candidate = winner['candidate'] if winner else 'V22_GE_s17'
    recipe = winner['recipe'] if winner else 'GE'
    scope = winner['scope'] if winner else 'diagnostic_only'
    targets = winner['improving_targets'] if winner else []
    shared.freeze(shared.STATE / 'decisions/candidate_before_cal.json',
                  {'candidate': candidate, 'parent': parent, 'recipe': recipe, 'scope': scope,
                   'improving_targets': targets, 'block': 40, 'seed': 17,
                   'diagnostic_fallback_preregistered': winner is None, 'test_used': False})
    cal = deferred_review(candidate, parent, recipe, scope, targets)
    promoted = bool(winner and confirmation and confirmation['passed'] and cal['passed'])
    budget = shared.load(shared.STATE / 'budget.json')
    names = [item['name'] for item in budget['attempts'] if item['status'] == 'completed']
    frozen = {'at': shared.timestamp(), 'candidate': candidate, 'parent': parent, 'schedule': schedule,
              'seed': 17, 'block': 40, 'branch': 'native', 'threshold_probability': .5,
              'locally_promoted': promoted, 'tag': scope if promoted else 'diagnostic_only',
              'candidate_checkpoint_sha256': shared.digest(shared.run_path(candidate) / 'checkpoints/raw/block040.pt'),
              'parent_checkpoint_sha256': shared.digest(shared.run_path(parent) / 'checkpoints/raw/block040.pt'),
              'ordinary_new_runs': names, 'cal600_review': cal,
              'selection_after_new_test_predictions_allowed': False}
    shared.freeze(shared.STATE / 'decisions/final_before_test.json', frozen)
    statistics = test_descriptions(names)
    submissions = [submission(candidate, scope if promoted else 'diagnostic_only'),
                   submission(parent, 'matched_parent')]
    if parent == 'V22_M_OLD_s17':
        submissions[1]['matches_old_FS_weights'] = True
        submissions[1]['historical_same_weights_score'] = .773
        submissions[1]['repeat_submission_needed'] = False
    shared.table(shared.STATE / 'submission_catalog.csv', submissions)
    shared.save(shared.STATE / 'official_submissions/audit.json', submissions)
    factor_rows = []
    effects = []
    for report in reports:
        row = {'name': report['candidate'], 'recipe': report['recipe'], 'parent': report['parent'],
               'eligible': report['eligible'], 'scope': report['scope'],
               **{key: value for key, value in report['delta'].items() if not isinstance(value, dict)}}
        for condition in ('P1_J75', 'V17_R_mid'):
            row.update({condition + '_' + key: value for key, value in report['delta'][condition].items()})
        factor_rows.append(row)
        effects.append({'factor': report['recipe'], 'candidate': report['candidate'], 'matched_parent': report['parent'],
                        'verdict': report['scope'] if report['eligible'] else 'not_eligible',
                        'core_BA_delta': report['delta']['core_BA'], 'core_AUC_delta': report['delta']['core_AUC'],
                        'raw_BA_delta': report['delta']['raw_BA'], 'evidence': 'decisions/' + report['recipe'] + '.json',
                        'general_external_improvement_confirmed': False})
    shared.table(shared.STATE / 'processing_factorial.csv', factor_rows)
    shared.table(shared.STATE / 'parameter_effect_map.csv', effects)
    resources = []
    candidate_roles = []
    for name in names:
        history = shared.load(shared.run_path(name) / 'history.json')
        config = shared.load(shared.run_path(name) / 'config.json')
        own_history = [row for row in history if row['block'] > 35] if config.get('tail') else history
        resources.append({'name': name, 'updates': 875 if config.get('tail') else 7000,
                          'block_seconds_including_evaluation': sum(row['seconds'] for row in own_history),
                          'data_wait_seconds': sum(row['data_wait_seconds'] for row in own_history),
                          'peak_cuda_bytes': max(row['peak_cuda_bytes'] for row in own_history)})
        best_raw = min(history, key=lambda row: row['selection']['bce'])
        candidate_roles.append({'name': name, 'official_matched_block': 40,
                                'raw_BCE_best_block_descriptive_only': best_raw['block'],
                                'raw_BCE_best': best_raw['selection']['bce'],
                                'best_raw_block_not_selected_using_test': True})
    shared.table(shared.STATE / 'resource_ledger.csv', resources)
    shared.table(shared.STATE / 'candidate_roles.csv', candidate_roles)
    figures(names, statistics)
    actual_updates = sum(row['completed_updates'] for row in budget['attempts'])
    shared.require(actual_updates <= 43750 and budget['engineering_updates'] <= 32, 'Final budget violation')
    shared.verify_contract()
    audit = {'source_contract_valid': True, 'formal_updates': actual_updates,
             'engineering_discarded_updates': budget['engineering_updates'], 'maximum_formal_updates': 43750,
             'completed_runs': names, 'all_model_parameters': 126289, 'EMA_states_created': 0,
             'weight_averaging': False, 'ensemble_TTA': False, 'test_training': False,
             'test_threshold_fitting': False, 'new_test_after_final_freeze': True,
             'submissions_verified': True, 'automatic_upload': False, 'at': shared.timestamp()}
    shared.save(shared.STATE / 'audit.json', audit)
    cards = ['# V22证据卡', '', '所有结论限于登记条件；cal600为延后开发复核；尚无本轮外部成绩。', '',
             '## 处理历史与评价', '', '动机：同源开发指标与比赛反馈不一致。实验：冻结面板回溯13份精确历史单模，并单列R0/完整余弦。证据：retrospective_panel_audit.csv、retrospective_correlations.csv及逐模型原图重放。结果：如实报告相关与不相关，不反向调整面板。', '',
             '## 配对尾段', '', f'动机：隔离最后875更新的调度影响。实验：两种子同一完整b35分叉OLD/TC。证据：checks中的原LR逐步恢复与paired_tail_comparison.csv。结果：共同父调度为{schedule}；提质、非劣稳态和稳定性声明分别按Sstar.json判定。', '']
    for report in reports:
        cards.extend([f"## {report['recipe']}", '',
                      f"动机：隔离登记处理因素。实验：{report['candidate']}相对{report['parent']}，相同种子、结构、7000更新、固定b40。证据：决策保护线、35/40均值及原始ID配对区间。结果：{report['scope']}，核心BA差{report['delta']['core_BA'] * 100:+.3f}pp，AUC差{report['delta']['core_AUC'] * 100:+.3f}pp。目标条件与原图回归必须并列，不能解释为完全去偏。", ''])
    shared.write_text(shared.STATE / 'pre_evidence_cards.md', '\n'.join(cards))
    report_text = ['# V22完成报告', '', f'完成时间：{shared.timestamp()}。协议V22.2。', '',
                   f'正式更新{actual_updates}；丢弃工程更新{budget["engineering_updates"]}。共同调度{schedule}。', '',
                   f'冻结候选：{candidate}，seed17普通b40；状态：{scope if promoted else "diagnostic_only"}。',
                   f'匹配参照：{parent}。第二种子：{confirmation["passed"] if confirmation else "未触发"}；延后开发复核：{cal["passed"]}。', '',
                   '未上传比赛，不能声称超过0.773。提交文件与哈希见submission_catalog.csv；诊断候选不作已验证冲分推荐。', '',
                   '逐因素结果：', '']
    report_text.extend(f'- {row["factor"]}：{row["verdict"]}，核心BA {row["core_BA_delta"] * 100:+.3f}pp，AUC {row["core_AUC_delta"] * 100:+.3f}pp，原图BA {row["raw_BA_delta"] * 100:+.3f}pp。' for row in effects)
    shared.write_text(shared.STATE / '完成报告.md', '\n'.join(report_text))
    shared.write_text(shared.STATE / '暂停与恢复说明.md', '# V22状态\n\n队列已完成，无训练待恢复。保留所有普通权重、完整恢复点及冻结合同。若复核，仅重新读取已有结果；不自动追加训练。')
    shared.save(destination, {'completed': True, 'at': shared.timestamp(), 'protocol': 'PJ3-V22.2',
                'formal_updates': actual_updates, 'engineering_updates': budget['engineering_updates'],
                'schedule': schedule, 'candidate': candidate, 'candidate_locally_promoted': promoted,
                'submissions': submissions, 'external_feedback_pending': True})

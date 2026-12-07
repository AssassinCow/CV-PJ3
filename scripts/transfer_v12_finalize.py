import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import threading

import torch

import transfer_v12_common as common
from transfer_v12_models import model_for
from transfer_v12_review import chosen_predictions


ROOT, STATE = common.ROOT, common.STATE
shared, bridge = common.shared, common.bridge


def exposure_pairs():
    receipt = STATE / 'paired_exposure_verification.json'
    if receipt.exists():
        return common.load(receipt)
    first, second = common.RUNS['C0'], common.RUNS['D0']
    checks = Counter()
    for block in range(1, 41):
        one, two = [common.read_rows(folder / f'exposure/epoch{block:03d}.csv') for folder in (first, second)]
        common.require(len(one) == len(two) == 5600, 'Paired exposure length differs')
        for left, right in zip(one, two):
            common.require(all(left[key] == right[key] for key in ('label', 'global_step', 'slot', 'data_cycle', 'condition', 'flipped', 'jpeg_count')), 'Paired actual exposure/augmentation mismatch')
            checks['total_paired_exposures'] += 1
            checks['shared_image_exposures' if left['image_id'] == right['image_id'] else 'replaced_AI_exposures'] += 1
            common.require(left['image_id'] == right['image_id'] or left['label'] == '1', 'Non-AI image replaced')
    result = {'passed': True, **checks, 'test_or_target_trained': False}
    common.save(receipt, result)
    return result


def boundaries(variant):
    from transfer_v12_review import candidates
    selected = candidates(variant)
    if variant.endswith('68'):
        members = common.role('dev1200')
        panel = sum([common.ordered([row for row in members if row['label'] == label], 'v12_deploy_processing')[:128] for label in ('0', '1')], [])
    else:
        panel = common.role('panel256')
    output = []
    for item in selected:
        kind, block = item['kind'], item['block']
        folder = STATE / f'delivery/{variant}/{kind}_block{block:03d}'
        proof = folder / 'boundary_verification.json'
        if proof.exists():
            output.extend(common.read_rows(folder / 'boundary_summary.csv'))
            continue
        state = torch.load(common.RUNS[variant] / f'checkpoints/{kind}/epoch{block:03d}.pt', map_location='cpu', weights_only=False)
        model = model_for(variant).cuda().eval().requires_grad_(False)
        model.load_state_dict(state['model'], strict=True)
        initial_hash = bridge.legacy.state_hash(model)
        predictions, summary = [], []
        for condition in common.BOUNDARIES:
            batches = shared.loader(common.EvaluationImages(panel, condition), batch_size=8)
            rows = common.predict(model, batches)
            common.require([row['image_id'] for row in rows] == [row['image_id'] for row in panel], 'Frozen boundary evaluation IDs differ')
            predictions.extend(rows)
            summary.append({'variant': variant, 'kind': kind, 'block': block, 'condition': condition, **common.metrics(rows)})
            del batches
        common.require(initial_hash == bridge.legacy.state_hash(model), 'Frozen boundary evaluation changed weights')
        common.table(folder / 'boundary_predictions.csv', predictions)
        common.table(folder / 'boundary_summary.csv', summary)
        common.save(proof, {'passed': True, 'new_thresholds_or_calibration_fitted': False,
                    'panel_role': 'dev' if variant.endswith('68') else 'target_unseen', 'conditions': list(common.BOUNDARIES),
                    'candidate_selection_frozen_before_boundaries': True, 'weights_unchanged': True})
        output.extend(summary)
        del model, state
        gc.collect()
        torch.cuda.empty_cache()
    return output


def report():
    complete = common.load(STATE / 'completion.json')
    variants = complete['completed_variants']
    comparison = []
    for stage in ('A', 'B'):
        folder = STATE / f'stage_{stage}'
        if folder.exists():
            for path in sorted(folder.glob('comparison_*.csv')):
                comparison.extend({'stage': stage, **row} for row in common.read_rows(path))
    common.table(STATE / 'all_matched_comparisons.csv', comparison)
    processing = []
    for candidate, reference in (('C0', 'D0'), ('P0', 'N0'), ('P0', 'D0')):
        if candidate not in variants or reference not in variants:
            continue
        for kind in ('raw', 'ema'):
            for block in (20, 35, 40):
                first, second = [chosen_predictions(variant, kind, block, 'processing') for variant in (candidate, reference)]
                for condition in common.CONDITIONS[1:]:
                    candidate_rows = [row for row in first if row['condition'] == condition]
                    reference_rows = [row for row in second if row['condition'] == condition]
                    common.require([row['image_id'] for row in candidate_rows] == [row['image_id'] for row in reference_rows], 'Matched processing IDs differ')
                    candidate_metrics, reference_metrics = common.metrics(candidate_rows), common.metrics(reference_rows)
                    processing.append({'candidate': candidate, 'reference': reference, 'kind': kind, 'block': block, 'condition': condition,
                                       **{name + '_difference': candidate_metrics[name] - reference_metrics[name] for name in ('auc', 'AI_recall_at_FPR10', 'bce', 'real_recall', 'AI_recall')},
                                       'images': len(candidate_rows), 'diagnostic_not_test_domain': True})
    common.table(STATE / 'matched_processing_effects.csv', processing)
    result_rows, selections, distributions = [], [], []
    for variant in variants:
        model_result = common.load(common.RUNS[variant] / 'result.json')
        review = common.load(STATE / f'delivery/{variant}/verification.json')
        common.require(review['passed'] and review['verified_states'] == 80, 'Missing complete independent review')
        distributions.extend(common.read_rows(common.RUNS[variant] / 'test_epoch_distribution.csv'))
        for item in review['candidate_states']:
            test = next(row for row in distributions if row['variant'] == variant and row['kind'] == item['kind'] and int(row['block']) == item['block'])
            selections.append({'variant': variant, 'kind': item['kind'], 'block': item['block'], 'roles': ','.join(item['roles']),
                               'select_BCE': item['scores']['select']['bce'], 'dev_accuracy': item['scores']['dev']['accuracy'],
                               'test_predicted_real': test['predicted_real'], 'test_predicted_AI': test['predicted_AI'],
                               'checkpoint': str((common.RUNS[variant] / f'checkpoints/{item["kind"]}/epoch{item["block"]:03d}.pt').relative_to(ROOT)),
                               'competition_accuracy': None})
        result_rows.append({'variant': variant, **model_result, 'verified_states': review['verified_states']})
    common.table(STATE / 'selected_candidates_with_distribution.csv', selections)
    common.table(STATE / 'test_distribution_all_models.csv', distributions)
    common.table(STATE / 'attempt_ledger.csv', result_rows)
    lines = ['# V12完整结果与结论', '', f'完成阶段：{complete["last_stage"]}；完成轨迹：{", ".join(variants)}。', '',
             '当前已报最好完整系统仍S784=0.784，新比赛成绩未知；未自动上传。', '',
             '## 固定匹配比较', '', '|候选/参照|权重/块|目标AUC变化|FPR10召回变化|目标BA变化|', '|---|---|---:|---:|---:|']
    for row in comparison:
        lines.append(f'|{row["candidate"]}/{row["reference"]}|{row["kind"]}/{row["block"]}|{float(row["auc_difference"]):+.5f}|{float(row["AI_recall_at_FPR10_difference"]):+.2%}|{float(row["balanced_accuracy_difference"]):+.2%}|')
    lines.extend(['', '目标627张为历史导出组代理诊断，不是已确认的生成器留出；AI200、真实427，故按类报告，不依赖总体Accuracy。',
                  '区间为单次训练轨迹下按图像、类别分层的2000次bootstrap；不代表跨种子或未知生成器不确定性。', '', '## 分阶段决策', ''])
    for stage in ('A', 'B', 'C'):
        path = STATE / f'stage_{stage}/decision.json'
        if path.exists():
            decision = common.load(path)
            lines.append(f'- 阶段{stage}：继续={decision["continue"]}；{decision["reason"]}。')
    lines.extend(['', '## 候选覆盖与测试分布', '', '|模型|权重/块|select BCE|dev Accuracy|测试真实/AI|角色|', '|---|---|---:|---:|---:|---|'])
    for row in selections:
        lines.append(f'|{row["variant"]}|{row["kind"]}/{row["block"]}|{row["select_BCE"]:.5f}|{row["dev_accuracy"]:.2%}|{row["test_predicted_real"]}/{row["test_predicted_AI"]}|{row["roles"]}|')
    lines.extend(['', '候选选择不使用目标627、cal600或测试分布；固定匹配状态与各自开发最佳分开。',
                  '测试逐图改判、共同漂移及排序相关见test_distribution_all_models.csv，原始曲线在figures/；测试无逐图标签，不把改判称为纠错。',
                  '校准只在cal600拟合，在目标627诊断，未用于测试或提交；阶段C恢复6800后不再评价627为未见样本。', '',
                  '## 计算与完整性', '', f'正式训练更新：{7000 * len(variants)}；每轨迹224000次原图曝光。12次预检更新丢弃。',
                  '每轨迹80份普通/EMA轻量状态已核验，选中与末步FP32回放通过；模型、配置、逐图CSV及角色哈希保留。',
                  '配对公共图曝光和增强实测一致性见paired_exposure_verification.json；训练全覆盖见各run的actual_coverage.csv。',
                  '20分钟监测、首批/首次评价、失败记录和恢复点保留；旧模型和数据未修改。',
                  '未补种子、未训练测试、未伪标签、未全8000训练、未搜索阈值或融合权重。'])
    path = STATE / '完整结果与结论.md'
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    from transfer_v12 import sources
    common.require(sources() == common.load(STATE / 'contract.json')['source_hashes'], 'Frozen mathematics changed during execution')
    proof = {'passed': True, 'completed_variants': variants, 'verified_states': len(variants) * 80, 'formal_optimizer_updates': len(variants) * 7000,
             'discarded_preflight_updates': 12, 'training_sources_unchanged': True, 'report_sha256': common.digest(path),
             'review_script_sha256': common.digest(ROOT / 'scripts/transfer_v12_review.py'),
             'decision_rules_registered_script_sha256': common.load(STATE / 'decision_protocol.json')['review_script_sha256'],
             'known_best_competition_accuracy': .784, 'test_labels_accessed': False, 'automatic_upload': False}
    common.require(proof['review_script_sha256'] == proof['decision_rules_registered_script_sha256'], 'Registered analysis rules changed')
    common.save(STATE / 'final_integrity_review.json', proof)
    common.status('completed_and_verified', completed_variants=variants, final_report=str(path.relative_to(ROOT)))
    common.event('final_integrity_review_passed', completed_variants=variants, verified_states=len(variants) * 80)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--skip-boundaries', action='store_true')
    args = parser.parse_args()
    stop = threading.Event()
    monitor = threading.Thread(target=common.monitor, args=(stop,), daemon=True)
    monitor.start()
    try:
        complete = common.load(STATE / 'completion.json')
        exposure_pairs()
        if not args.skip_boundaries:
            summary = sum([boundaries(variant) for variant in complete['completed_variants']], [])
            common.table(STATE / 'frozen_boundary_summary.csv', summary)
        report()
    finally:
        stop.set()
        monitor.join(timeout=2)


if __name__ == '__main__':
    main()

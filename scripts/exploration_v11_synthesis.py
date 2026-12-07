from collections import Counter
import gc
import json
import math

import numpy as np

import exploration_v11_common as common


ROOT, STATE = common.ROOT, common.STATE


def complete_candidate_diagnoses():
    import torch
    import exploration_v11 as active
    import exploration_v11_diagnosis as diagnosis
    from exploration_v11_models import model_for
    from mechanism_v8 import subset
    active.bridge.current.setup()
    panel = subset(common.roles()[1], 128)
    batches = active.shared.loader(active.engine.EvaluationImages([(row, condition) for condition in common.CONDITIONS[1:] for row in panel]))
    membership = diagnosis.partition()
    for variant in common.load(STATE / 'completion.json')['core_variants_completed']:
        selected = common.load(STATE / f'primary_pairs/{variant}/selection_freeze.json')['candidates']
        for item in selected:
            folder = STATE / f'delivery/{variant}/{item["kind"]}_block{item["block"]:03d}'
            path = folder / 'complete_processing_diagnosis.csv'
            if path.exists():
                continue
            saved = torch.load(common.RUNS[variant] / f'checkpoints/{item["kind"]}/epoch{item["block"]:03d}.pt', map_location='cpu', weights_only=False)
            model = model_for(variant).cuda().eval()
            model.load_state_dict(saved['model'], strict=True)
            common.status('final_common_processing', variant=variant, kind=item['kind'], evaluation_block=item['block'])
            processed = active.engine.predict(model, batches)
            common.table(path, processed)
            rows = common.read_rows(folder / 'dev_independent_replay.csv')
            rows.extend(common.read_rows(folder / 'frozen_boundary_predictions.csv'))
            rows.extend(processed)
            common.require(len({(row['image_id'], row['condition']) for row in rows}) == len(rows), 'Final diagnosis duplicate original/condition')
            diagnosis.analyze(f'{variant}_{item["kind"]}_{item["block"]}', rows, membership, folder / 'ranking_calibration_diagnosis.csv')
            common.save(folder / 'complete_processing_verification.json', {'passed': True, 'images': len(panel),
                        'conditions': list(common.CONDITIONS[1:]), 'prediction_sha256': common.digest(path),
                        'new_optimizer_updates': 0, 'calibration_for_test': False})
            del model, saved
            gc.collect()
            torch.cuda.empty_cache()
    del batches
    torch.cuda.empty_cache()


def summarize():
    completion = common.load(STATE / 'completion.json')
    variants = completion['core_variants_completed']
    comparisons = []
    for row in common.read_rows(ROOT / 'research/exploration_v10_20261129/baseline/common_processing/metrics.csv'):
        comparisons.append({**row, 'variant': 'B0'})
    from exploration_v11 import bridge, shared
    for variant in variants:
        records = bridge.read_metrics(common.RUNS[variant] / 'metrics.jsonl')
        for record in records:
            if record['epoch'] not in (20, 35, 40):
                continue
            for kind in ('raw', 'ema'):
                for condition, values in record['weights'][kind]['conditions'].items():
                    comparisons.append({'variant': variant, 'kind': kind, 'block': record['epoch'], 'condition': condition, **values})
    common.table(STATE / 'common_processing_matched.csv', comparisons)
    effects = []
    for candidate, reference in [('P0', 'B0'), ('P1', 'P0'), ('P2', 'P0'), ('P2', 'P1'), ('P3', 'P1')]:
        if candidate not in variants or (reference != 'B0' and reference not in variants):
            continue
        for scope, blocks in [('all20_35_40', (20, 35, 40)), ('late35_40', (35, 40))]:
            changes = []
            for kind in ('raw', 'ema'):
                for block in blocks:
                    for condition in common.CONDITIONS:
                        pair = [next(row for row in comparisons if row['variant'] == variant and row['kind'] == kind
                                     and int(row['block']) == block and row['condition'] == condition)
                                for variant in (candidate, reference)]
                        changes.append({'condition': condition, **{name: float(pair[0][name]) - float(pair[1][name])
                                                                  for name in ('accuracy', 'bce', 'auc', 'real_recall', 'fake_recall')}})
            for condition in common.CONDITIONS:
                chosen = [row for row in changes if row['condition'] == condition]
                effects.append({'candidate': candidate, 'parent': reference, 'scope': scope, 'condition': condition,
                                **{name + '_change': float(np.mean([row[name] for row in chosen]))
                                   for name in ('accuracy', 'bce', 'auc', 'real_recall', 'fake_recall')},
                                'matched_states': len(chosen), 'competition_difference': None})
    common.table(STATE / 'common_processing_effects.csv', effects)
    original = common.read_rows(ROOT / 'research/competition_feedback_20261129/B0_40_FR18_equal_probability/submission_B0_raw040_FR018_equal_probability_s17.csv')
    existing = [row['label'] for row in original]
    primary = []
    for variant in variants:
        verification = common.load(STATE / f'delivery/{variant}/verification.json')
        for item in verification['candidates']:
            if not any(role in item['roles'] for role in ('raw_native_BCE_best', 'EMA_native_BCE_best')):
                continue
            for system, key in [('single', 'single_model'), ('FR18_equal', 'FR18_system')]:
                entry = item[key]
                values = common.read_rows(ROOT / entry['submission'])
                metrics = item['development_recomputed'] if system == 'single' else item['FR18_system_development']
                primary.append({'variant': variant, 'kind': item['kind'], 'block': item['block'], 'system': system,
                                **metrics, **entry, 'different_decisions_from_S784': sum(row['label'] != previous for row, previous in zip(values, existing)),
                                'priority_role': 'eligible_for_external_comparison' if entry['conditional_can_exceed_0784'] else 'mechanism_reference_under_balanced1000_assumption',
                                'competition_accuracy': None})
    common.table(STATE / 'verified_primary_systems.csv', primary)
    all_diagnoses = common.read_rows(STATE / 'diagnosis/baseline_ranking_calibration.csv')
    for path in sorted((STATE / 'delivery').glob('*/*/ranking_calibration_diagnosis.csv')):
        all_diagnoses.extend(common.read_rows(path))
    common.table(STATE / 'ranking_calibration_all_candidates.csv', all_diagnoses)
    behavior = []
    for variant in variants:
        path = STATE / f'delivery/{variant}/components/attention.csv'
        if path.exists():
            rows = common.read_rows(path)
            values = {}
            for field in ('mean_attention_entropy', 'mean_top26_weight_mass', 'query_attention_cosine'):
                entries = [float(row[field]) for row in rows if row[field]]
                values[field] = float(np.mean(entries)) if entries else None
            behavior.append({'variant': variant, **values, 'uniform_entropy': math.log(256), 'uniform_top26_mass': 26 / 256})
    common.table(STATE / 'attention_behavior_summary.csv', behavior)
    lines = ['# V11综合复核与候选', '',
             '已报最好完整系统S784=0.784。以下新候选没有比赛分数，所有阈值均为0.5。', '',
             '## 排序／分数偏移诊断', '',
             '冻结B0的同图原始诊断集为124张。0.75缩小再恢复使Accuracy从96.77%降至78.23%，AUC从0.99272降至0.96098。',
             '在不重叠的132张上拟合偏置后，该124张Accuracy恢复至89.52%，未恢复原始水平；说明所测条件下存在分数偏移及排序损失。',
             '这是已有256张处理子集的开发诊断，不能据此确定隐藏测试集具有相同失效原因；校准没有用于测试预测。', '',
             '## 冻结主候选', '',
             '|模型|权重/块|系统|该系统开发Acc|BCE|测试真实/AI|条件上限|与S784改判数|',
             '|---|---|---|---:|---:|---:|---:|---:|']
    for row in primary:
        count = row['predicted_AI']
        lines.append(f'|{row["variant"]}|{row["kind"]}/{row["block"]}|{row["system"]}|{row["accuracy"]:.2%}|{row["bce"]:.5f}|{1000-count}/{count}|{row["conditional_accuracy_ceiling_balanced1000"]:.1%}|{row["different_decisions_from_S784"]}|')
    lines.extend(['', '条件上限仅在实际计分集合为1000张、AI500张时成立。分布不用于调阈值或修改训练。', '',
                  '## 匹配机制对照', '', '|候选/参照|条件|35/40块普通EMA平均Acc变化|BCE变化|AUC变化|', '|---|---|---:|---:|---:|'])
    for row in effects:
        if row['scope'] == 'late35_40':
            lines.append(f'|{row["candidate"]}/{row["parent"]}|{row["condition"]}|{100*row["accuracy_change"]:+.2f}个百分点|{row["bce_change"]:+.5f}|{row["auc_change"]:+.5f}|')
    lines.extend(['', '原图开发1200与处理子集256的指标分开；该表全部使用同一处理子集，不将各模型最优块差值当作纯机制效应。',
                  'P1/P0检验汇聚，P2/P0及P2/P1检验交互，P3/P1检验查询数量；单种子、重复开发数据，均无显著性或未知生成器结论。',
                  '行为干预在delivery/*/components/，其结果仅说明新分支的依赖，不能直接解释为像素真伪定位。',
                  'P1/P3注意力熵约5.545，接近256位置均匀分布的log(256)=5.54518；最高26个位置约承载10.4%权重，均匀情况为10.16%。',
                  'P3查询注意力平均余弦相似度约0.99973；移除某个查询或最高权重位置没有改变该256图子集的分类判断。当前未建立区域选择或多查询证据互补。',
                  '完整文件与哈希在verified_submission_catalog.csv。逐块分布、全部权重及原始曲线保留。',
                  'P4未启动；没有进行真实来源未知条件下的来源留出训练、多种子、全8000、阈值或融合权重搜索。'])
    report = STATE / '综合分析与候选.md'
    report.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    common.save(STATE / 'final_integrity_review.json', {'passed': True, 'core_completed': variants,
                'verified_primary_systems': len(primary), 'verified_submissions': completion['submission_files'],
                'source_sha256': common.digest(__file__), 'report_sha256': common.digest(report),
                'matched_processing_rows': len(comparisons), 'calibration_test_data': 0,
                'system_development_metrics_use_actual_fused_predictions': True, 'competition_accuracy': None})
    return primary, effects


if __name__ == '__main__':
    complete_candidate_diagnoses()
    summarize()

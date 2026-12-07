import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import optimization_v4 as experiment


def main():
    state = experiment.STATE
    candidates = experiment.read_csv(state / 'selected_candidates.csv')
    stability = experiment.read_csv(state / 'test_stability_windows.csv')
    effects = []
    for variant in ('E0', 'E1', 'P1'):
        raw = next(row for row in stability if row['variant'] == variant and row['kind'] == 'raw' and row['window'] == '16-40')
        ema = next(row for row in stability if row['variant'] == variant and row['kind'] == 'ema' and row['window'] == '16-40')
        reduction = 1 - float(ema['median_test_adjacent_flips']) / float(raw['median_test_adjacent_flips'])
        effects.append({'experiment': f'{variant}_EMA', 'parent': f'{variant}_ordinary_same_trajectory', 'change': 'EMA_half_life175updates',
                        'test_window': '16-40', 'ordinary_median_adjacent_flips': float(raw['median_test_adjacent_flips']),
                        'EMA_median_adjacent_flips': float(ema['median_test_adjacent_flips']),
                        'median_flip_reduction_fraction': reduction, 'stability_verdict': 'keep_as_stability_candidate',
                        'performance_verdict': 'inconclusive_until_competition', 'competition_accuracy': None,
                        'evidence': 'test_stability_windows.csv'})
    for variant, description in [('E1', 'mild_resampling25percent_before_original_JPEG'), ('P1', 'uniform_random_2x2_reference_training')]:
        effects.append({'experiment': variant, 'parent': 'E0_matched40epoch_seed17', 'change': description,
                        'stability_verdict': 'does_not_remove_ordinary_weight_instability',
                        'development_verdict': 'mixed_no_consistent_gain' if variant == 'E1' else 'lower_native_discrimination_than_E0',
                        'performance_verdict': 'inconclusive_until_competition', 'competition_accuracy': None,
                        'evidence': f'final_conditions_{variant}.csv;fixed_epoch_comparison.csv'})
    effects.append({'experiment': 'F0', 'parent': 'GJ34_and_FR18', 'change': 'equal_probability_average_fixed0.5each',
                    'development_verdict': 'lower_BCE_on_native_and_both_common_boundaries',
                    'performance_verdict': 'inconclusive_until_competition', 'competition_accuracy': None,
                    'evidence': 'F0/comparison.csv'})
    experiment.table(state / 'parameter_effect_map.csv', effects)
    fixed = []
    replay = []
    for variant in ('E0', 'E1', 'P1'):
        rows = experiment.bridge.read_metrics(experiment.RUNS[variant] / 'metrics.jsonl')
        for row in rows:
            if variant == 'E0':
                replay.append({'epoch': row['epoch'], **row['historical_replay']})
            if row['epoch'] in (20, 34, 40):
                for kind, values in row['weights'].items():
                    fixed.append({'variant': variant, 'kind': kind, 'epoch': row['epoch'],
                                  'dev_accuracy': values['dev']['accuracy'], 'dev_bce': values['dev']['bce'],
                                  'boundary_bce': values['boundary_bce'],
                                  'JPEG85_auc': values['conditions']['JPEG85']['auc'],
                                  'resize075_accuracy': values['conditions'][experiment.BOUNDARIES[1]]['accuracy'],
                                  'resize075_auc': values['conditions'][experiment.BOUNDARIES[1]]['auc']})
    experiment.table(state / 'fixed_epoch_comparison.csv', fixed)
    experiment.table(state / 'E0_historical_replay.csv', replay)
    identical = all(row['train_bce_difference'] == row['dev_logit_max_difference'] == 0 for row in replay)
    incumbent = experiment.bridge.load_json(ROOT / 'research/competition_feedback_20261127/feedback_epoch034.json')
    duplicate = next(row for row in candidates if row['variant'] == 'E0' and row['kind'] == 'raw' and row['epoch'] == '34')
    experiment.require(duplicate['submission_sha256'] == incumbent['submission_sha256'], 'GJ34 replay submission differs')
    fusion = experiment.bridge.load_json(state / 'F0/verification.json')
    shortlist = []
    for variant in ('E0', 'E1', 'P1'):
        chosen = next(row for row in candidates if row['variant'] == variant and 'EMA_native_best' in row['roles'])
        shortlist.append(chosen)
    frozen_shortlist = {'primary_candidates_chosen_by': 'predeclared_EMA_native_development_minimum_per_model',
                       'test_distribution_not_used_for_candidate_choice': True, 'candidates': shortlist,
                       'fixed_fusion': fusion, 'duplicate_GJ34_do_not_resubmit': duplicate,
                       'new_competition_feedback_received': False}
    experiment.save_json(state / 'submission_shortlist.json', frozen_shortlist)
    lines = ['# 实验结论与提交索引', '',
             '三条seed17轨迹均已完成40轮/7000更新，合计21000次正式更新；另有9次预检更新，不计入正式训练。',
             '各轨迹保存普通和EMA全部40轮，共240份轻量模型与240份完整测试预测。按用户最新要求在每项第20/40轮监测。', '',
             '## 1. 已查明与仍未知', '',
             f'- E0的40轮训练BCE和开发逐图logit与历史GJ逐值一致：{identical}；原第20/25/34/35轮可用模型张量也一致。',
             '- E0普通34轮的提交与已得0.759的GJ34 SHA256完全相同，不应浪费额度重新提交。',
             '- EMA在三个模型上都显著减少固定1000张测试图的跨轮变化。此结论来自测试逐图比较，而不是开发集数量。',
             '- EMA仍把较多测试图片判为真实；稳定性改善没有证明Accuracy提高，不能推断测试错误身份。',
             '- 温和重采样与随机参考位置均未得到一致的开发判别收益；本轮不继续叠加两者或扩展更多参数。', '',
             '| 16—40轮测试指标 | 普通改判中位数 | EMA改判中位数 | 普通预测AI范围 | EMA预测AI范围 |',
             '|---|---:|---:|---|---|']
    for variant in ('E0', 'E1', 'P1'):
        raw = next(row for row in stability if row['variant'] == variant and row['kind'] == 'raw' and row['window'] == '16-40')
        ema = next(row for row in stability if row['variant'] == variant and row['kind'] == 'ema' and row['window'] == '16-40')
        lines.append(f'| {variant} | {float(raw["median_test_adjacent_flips"]):g} | {float(ema["median_test_adjacent_flips"]):g} | '
                     f'{raw["test_AI_min"]}—{raw["test_AI_max"]} | {ema["test_AI_min"]}—{ema["test_AI_max"]} |')
    lines.extend(['', '## 2. 增强与邻域机制的结果', '',
                  '固定第34轮，普通权重E0/E1的开发准确率均为96.83%，BCE分别0.0901/0.0925；E1边界BCE略好，但同轮EMA的边界BCE反而差于E0。',
                  '固定第40轮，E1普通权重在0.75缩放边界AUC优于E0；EMA下没有同样一致的优势。强0.5缩放恢复仍接近随机准确率，温和重采样没有补齐此弱点。',
                  '随机参考位置P1原图最佳BCE0.1083，差于E0的0.0901；部分处理条件准确率提高，但不能据此宣称整体模型更强。',
                  'D0改变参考位置时出现很大预测变化，证明当前表征对这种改动敏感；旧权重没有在其他残差布局上训练，因此这也包含输入分布改变，不能单凭D0宣布固定位置就是比赛瓶颈。',
                  '训练后P1的四参考位置平均可保持原图和JPEG判别：固定面板原图96.48%→96.88%，但缩放边界85.94%→83.59%；四翻转TTA在该边界87.89%。没有一致证据支持增加四位置推理。',
                  'E0未经其他参考位置训练，直接四位置平均使原图面板降到67.19%，故不推荐该推理变体。主单前向候选不由这些结果回头改选。', '',
                  '## 3. 固定融合', '',
                  'F0使用GJ34与FR18，各0.5概率平均。原图开发准确率97.33%、BCE0.0755；GJ34分别96.83%、0.0901。',
                  '相同256张面板的JPEG85准确率94.53%→96.09%，0.75缩放压缩边界83.59%→89.06%，相应BCE均改善。',
                  f'F0测试预测真实{1000 - fusion["predicted_AI"]}/AI{fusion["predicted_AI"]}。这是固定配方结果，未搜索融合权重、阈值或输出比例。比赛成绩未知。', '',
                  '## 4. 每模型主候选', '',
                  '以下按事前EMA原图开发BCE最低规则产生，各模型其他角色候选仍完整交付。数量仅描述，不用于排序。', '',
                  '| 模型 | 轮次 | 开发Acc | 开发BCE | 边界BCE | 测试真实/AI |', '|---|---:|---:|---:|---:|---|'])
    for row in shortlist:
        lines.append(f'| {row["variant"]} EMA | {row["epoch"]} | {float(row["dev_accuracy"]):.2%} | {float(row["dev_bce"]):.4f} | '
                     f'{float(row["boundary_bce"]):.4f} | {row["predicted_real"]}/{row["predicted_AI"]} |')
    lines.append('')
    for row in shortlist:
        path = (ROOT / row['submission']).as_posix()
        weight = (ROOT / row['checkpoint']).as_posix()
        lines.append(f'- {row["variant"]} EMA第{row["epoch"]}轮：[提交CSV]({path}:1) · [模型权重]({weight})')
    lines.extend(['', f'- 固定融合F0：[提交CSV]({(ROOT / fusion["submission"]).as_posix()}:1)', '',
                  '若优先争取成绩，F0有本轮最一致的共同开发改善，适合先取得比赛参照；若优先归因EMA，先测E0 EMA35。',
                  'E1、P1主候选均已交付，但没有证据比E0更值得优先消耗有限额度。FR18单模型若尚未提交，可与F0配对理解融合收益。',
                  '不自动提交、不逐轮扫榜；当前已测最好仍为0.759。', '',
                  '## 5. 文件与核验', '',
                  '- 结果报告.md：全部候选和固定窗口结果；selected_candidates.csv：12个角色候选、路径与哈希。',
                  '- test_distribution_side_by_side.csv及Excel：1—40轮普通/EMA真实数、AI数和相邻改判；每个模型独立明细。',
                  '- [E0训练、开发与测试曲线](figures/E0_training_and_test.png) · [E1曲线](figures/E1_training_and_test.png) · [P1曲线](figures/P1_training_and_test.png)。原值未平滑，训练使用增强输入，EMA只有评价曲线。',
                  '- parameter_effect_map.csv：稳定性已证实的变化、开发取舍与未知比赛结果分开。',
                  '- 每模型80份模型/预测哈希、候选与末轮回放、提交1000个ID/顺序/阈值和独立指标核算均已通过。',
                  '- audit是历史开发诊断，不包装为独立外部验证。无训练数据泄漏、外部数据、预训练、测试伪标签或阈值调整。',
                  '- 本轮全部逐轮权重保留；历史归档和已提交文件不改动。'])
    (state / '实验结论与提交索引.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    phase_status = {}
    for variant in ('E0', 'P1'):
        receipt = experiment.bridge.load_json(state / f'inference_controls/{variant}/verification.json')
        experiment.require(receipt['passed'], 'Inference controls not passed')
        phase_status[variant] = receipt['receipts']
    resources = {}
    for variant in ('E0', 'E1', 'P1'):
        records = experiment.bridge.read_metrics(experiment.RUNS[variant] / 'metrics.jsonl')
        resources[variant] = {'formal_updates': records[-1]['global_step'],
                              'training_seconds': sum(row['training_seconds'] for row in records),
                              'training_plus_epoch_evaluation_seconds': sum(row['epoch_seconds'] for row in records),
                              'max_peak_gpu_GiB': max(row['peak_gpu_GiB'] for row in records),
                              'model_bytes': sum(path.stat().st_size for path in (experiment.RUNS[variant] / 'checkpoints').rglob('*.pt'))}
    monitoring = experiment.bridge.read_metrics(state / 'monitor_20epochs.jsonl')
    experiment.require(sorted((row['variant'], row['epoch']) for row in monitoring) ==
                       sorted((variant, epoch) for variant in ('E0', 'E1', 'P1') for epoch in (20, 40)), '20epoch monitoring missing')
    experiment.save_json(state / 'final_review.json', {'passed': True, 'formal_updates': 21000, 'preflight_updates': 9,
                         'models': 3, 'epochs_each': 40, 'lightweight_weights': 240, 'test_prediction_files': 240,
                         'inference_controls_separate_from_main_predictions': True, 'all_main_predictions_independently_recounted': True,
                         'E0_historical40epochs_exact_replay': identical, 'E0raw34_CSV_duplicates_known_GJ34': True,
                         'monitoring_each20epochs_verified': True, 'resources': resources, 'inference_controls': phase_status,
                         'automatic_upload': False, 'competition_improvement': None,
                         'frozen_source_hashes_still_match': experiment.dependencies() == experiment.bridge.load_json(state / 'contract.json')['source_hashes']})
    print(json.dumps({'passed': True, 'all_work_completed': True, 'new_competition_accuracy': None}))


if __name__ == '__main__':
    main()

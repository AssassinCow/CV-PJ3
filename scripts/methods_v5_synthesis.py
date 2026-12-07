import json
from pathlib import Path

import numpy as np
import torch

import methods_v5 as runtime


def stage_review():
    selections = {
        'W0': [('raw', 8, 'early_diagnostic'), ('raw', 25, 'middle_candidate'),
               ('raw', 39, 'native_best_control'), ('ema', 40, 'EMA_native_best_control')],
        'W1': [('raw', 33, 'native_best'), ('ema', 38, 'EMA_native_best'), ('raw', 20, 'earlier_candidate')],
        'T0': [('raw', 38, 'native_best'), ('ema', 29, 'EMA_native_best'), ('raw', 20, 'earlier_candidate'), ('ema', 25, 'processing_tradeoff')],
        'T1': [('raw', 34, 'native_best_control'), ('ema', 31, 'EMA_native_best'), ('raw', 20, 'earlier_candidate'), ('ema', 34, 'matched_texture_control')],
        'T2': [('raw', 25, 'native_best'), ('ema', 35, 'EMA_native_best'), ('raw', 20, 'earlier_candidate'), ('ema', 34, 'matched_texture_control')],
        'C0': [('raw', 35, 'native_best'), ('ema', 34, 'EMA_native_best'), ('raw', 20, 'earlier_candidate'), ('ema', 30, 'processing_tradeoff')],
        'C1': [('raw', 34, 'native_best_and_matched'), ('ema', 34, 'EMA_native_best'), ('raw', 20, 'fixed_earlier_candidate'), ('ema', 30, 'processing_tradeoff')],
        'C2': [('raw', 35, 'native_best'), ('ema', 36, 'EMA_native_best'), ('raw', 20, 'fixed_earlier_candidate'), ('ema', 30, 'processing_tradeoff')],
        'C3': [('raw', 34, 'native_best_and_matched'), ('ema', 35, 'EMA_native_best_processing'), ('raw', 17, 'earlier_candidate')],
    }
    output = runtime.STATE / 'stage_review_v2'
    runtime.require(not (output / 'selection_freeze.json').exists(), 'Stage selection already frozen')
    runtime.save_json(output / 'selection_freeze.json',
                      {'selections': selections, 'exploratory_after_unlabeled_test_statistics': True,
                       'competition_feedback_for_new_models_available': False, 'threshold': 0.5,
                       'reason': 'Retain early/middle roles; preserve old metric-only freeze; matched EMA34 for texture relation',
                       'W0_early_choice': 'Epoch8: early trained classifier near90%dev before further rise; not claimed peak or score winner',
                       'W0_middle_choice': 'Epoch25: first raw dev95% milestone; contrasts late best, not adjacent leaderboard scan'})
    development, panel = runtime.bridge.panels()
    dev_loader = runtime.shared.loader(runtime.shared.LabeledEvaluation([(row, 'raw') for row in development[:8]]), batch_size=8)
    tests = runtime.read_csv(runtime.bridge.current.STATE / 'test_manifest.csv')
    test_loader = runtime.shared.loader(runtime.bridge.full.FullTest(tests[:8]), batch_size=8)
    template = runtime.read_csv(runtime.DATA / 'sample_submission.csv')
    candidates = []
    for variant, selected in selections.items():
        previous = {(candidate['kind'], candidate['epoch']): candidate for candidate in
                    runtime.bridge.load_json(runtime.STATE / f'delivery/{variant}/verification.json')['candidates']}
        metrics = {record['epoch']: record for record in runtime.bridge.read_metrics(runtime.RUNS[variant] / 'metrics.jsonl')}
        for kind, epoch, role in selected:
            checkpoint = runtime.RUNS[variant] / f'checkpoints/{kind}/epoch{epoch:03d}.pt'
            dev_rows = runtime.shared.numeric(runtime.read_csv(runtime.RUNS[variant] / f'dev/{kind}/epoch{epoch:03d}.csv'))
            test_rows = runtime.shared.numeric(runtime.read_csv(runtime.RUNS[variant] / f'test/{kind}/epoch{epoch:03d}.csv'))
            runtime.shared.check_test(test_rows, template)
            if (kind, epoch) in previous:
                submission = runtime.ROOT / previous[(kind, epoch)]['submission']
                replay = {'reused_verified_export': True}
            else:
                saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
                model = runtime.MethodDetector(variant).cuda()
                model.load_state_dict(saved['model'])
                index = {row['image_id']: row for row in dev_rows}
                dev_error = max(abs(row['logit'] - index[row['image_id']]['logit']) for row in runtime.predict(model, dev_loader, 4))
                index = {row['image_id']: row for row in test_rows}
                test_error = max(abs(row['logit'] - index[row['image_id']]['logit']) for row in runtime.predict(model, test_loader, 4))
                runtime.require(max(dev_error, test_error) <= 1e-4, 'New stage replay failed')
                replay = {'dev_error': dev_error, 'test_error': test_error, 'passed': True}
                submission = output / 'submissions' / f'submission_MV5_{variant}_{kind}_epoch{epoch:03d}_s17.csv'
                runtime.table(submission, [{'image_id': row['image_id'], 'label': row['prediction']} for row in test_rows])
                del model, saved
                torch.cuda.empty_cache()
            native = runtime.shared.independent_metrics(dev_rows)
            candidates.append({'variant': variant, 'kind': kind, 'epoch': epoch, 'role': role, **native,
                               'boundary_bce': metrics[epoch]['weights'][kind]['boundary_bce'],
                               'predicted_real': sum(not row['prediction'] for row in test_rows),
                               'predicted_AI': sum(row['prediction'] for row in test_rows),
                               'checkpoint': str(checkpoint.relative_to(runtime.ROOT)), 'checkpoint_sha256': runtime.file_sha256(checkpoint),
                               'submission': str(submission.relative_to(runtime.ROOT)), 'submission_sha256': runtime.file_sha256(submission),
                               'competition_accuracy': None, 'replay': json.dumps(replay)})
    runtime.table(output / 'adjusted_candidates.csv', candidates)
    runtime.save_json(output / 'verification.json', {'passed': True, 'candidate_count': len(candidates),
                      'original_freezes_preserved': True, 'threshold': 0.5, 'new_training_updates': 0})
    return candidates


def synthesize(candidates):
    baseline = {record['epoch']: record for record in runtime.bridge.read_metrics(runtime.ROOT / 'runs/OPT4_E0_nprGN32_native512_s17/metrics.jsonl')}
    records_by_variant = {variant: runtime.bridge.read_metrics(runtime.RUNS[variant] / 'metrics.jsonl') for variant in runtime.VARIANTS}
    tables, windows, fixed = [], [], []
    for variant, records in records_by_variant.items():
        for kind in ('raw', 'ema'):
            best = min(records[5:] if kind == 'ema' else records, key=lambda row: row['weights'][kind]['dev']['bce'])
            test_rows = runtime.read_csv(runtime.RUNS[variant] / f'test/{kind}/epoch{best["epoch"]:03d}.csv')
            for start, stop in ((6, 15), (16, 30), (31, 40)):
                selected = [row for row in records if start <= row['epoch'] <= stop]
                windows.append({'variant': variant, 'kind': kind, 'window': f'{start}-{stop}',
                                'mean_dev_bce': float(np.mean([row['weights'][kind]['dev']['bce'] for row in selected])),
                                'mean_dev_accuracy': float(np.mean([row['weights'][kind]['dev']['accuracy'] for row in selected]))})
            for epoch in (10, 20, 34, 40):
                metrics = records[epoch - 1]['weights'][kind]
                reference = baseline[epoch]['weights'][kind]
                fixed.append({'variant': variant, 'kind': kind, 'epoch': epoch,
                              **metrics['dev'], 'boundary_bce': metrics['boundary_bce'],
                              'accuracy_difference_vs_E0': metrics['dev']['accuracy'] - reference['dev']['accuracy'],
                              'bce_difference_vs_E0': metrics['dev']['bce'] - reference['dev']['bce'],
                              'boundary_bce_difference_vs_E0': metrics['boundary_bce'] - reference['boundary_bce']})
            tables.append({'variant': variant, 'kind': kind, 'epoch': best['epoch'], **best['weights'][kind]['dev'],
                           'predicted_real': sum(int(row['prediction']) == 0 for row in test_rows),
                           'predicted_AI': sum(int(row['prediction']) == 1 for row in test_rows),
                           'formal_updates': 7000, 'competition_accuracy': None})
    runtime.table(runtime.STATE / 'final_comparison.csv', tables)
    runtime.table(runtime.STATE / 'curve_windows.csv', windows)
    runtime.table(runtime.STATE / 'matched_vs_E0.csv', fixed)
    interventions = runtime.read_csv(runtime.STATE / 'mechanisms/fixed_weight_interventions.csv')
    lines = ['# Methods v5完成分析', '',
             '9项seed17正式训练均完成40轮、7000次更新，共63000次已保存的正式更新；27次预检更新另记。全部720份普通/EMA权重与对应逐轮开发、测试文件已核验。',
             '本轮尚无新比赛反馈，已测最好仍为GJ34=0.759。开发表现、预测数量和稳定性不能代替比赛Accuracy。', '',
             '## 各方法的普通权重开发BCE最佳', '',
             '| 模型 | 轮次 | 开发Acc | 开发BCE | AUC | 测试真实/AI |', '|---|---:|---:|---:|---:|---|']
    for row in tables:
        if row['kind'] == 'raw':
            lines.append(f'| {row["variant"]} | {row["epoch"]} | {row["accuracy"]:.2%} | {row["bce"]:.4f} | {row["auc"]:.4f} | '
                         f'{row["predicted_real"]}/{row["predicted_AI"]} |')
    lines += ['', '同表各自最优点的比较是完整方案比较，不当作纯模块因果效应。固定10/20/34/40轮与E0匹配结果见matched_vs_E0.csv。', '',
              '## 目前实验回答了什么', '',
              '- SAFE核心表示W0能学到强同来源开发判别，但后期测试严重偏真实。原开发最佳不是值得默认优先上传的比赛候选。',
              '- SAFE作者增强适配W1的开发判别明显弱于W0；它同时改变旋转、颜色和遮挡，不能把下降单独归罪某一个操作。停止围绕这组强增强排列组合。',
              '- T0/T1/T2没有建立明显一致的开发优势。第34轮EMA，T1/T2的开发BCE约0.101418/0.101411，近乎相同；第40轮T2的BCE反而更低。因此目前不支持正确高低纹理关系是突破机制。',
              '- C1空间对齐没有超过其全部必要控制。C2错位模型原图BCE更低，C3普通加性融合也有竞争力；尚不能主张收益来自位置对应或内容解释细节。',
              '- 这些负结论限于本轮实现、数据和单种子，不证明所有小波或内容关系方法无效。当前无需继续加宽相同关系头或叠更多注意力。', '',
              '## 固定权重机制诊断', '',
              '下表为同一个第34轮普通模型的开发面板干预；改变输入关系会造成分布变化，不是重新训练的独立消融。', '',
              '| 模型 | 干预 | 条件 | 样本数 | Acc | BCE |', '|---|---|---|---:|---:|---:|']
    for row in interventions:
        if row['condition'] == 'raw':
            lines.append(f'| {row["variant"]} | {row["intervention"]} | raw | {row["images"]} | '
                         f'{float(row["accuracy"]):.2%} | {float(row["bce"]):.4f} |')
    lines += ['', '## 调整后的候选与提交顺序', '',
              '保留原先开发指标自动冻结结果；本次补早期、中期和匹配点，另存stage_review_v2，明确使用了无标签测试统计的探索属性。没有按预测数量调阈值。',
              'W0增加原生第8轮和第25轮：前者覆盖已学会判别的早期阶段，后者覆盖第一次达到95%开发判别的中期。两者不是已知测试最佳；旧晚期控制仍保留，不继续扫相邻点。',
              'C1/C2补固定第20轮普通候选，避免5—20轮开发BCE最小点的单轮波动代替全部早期阶段；T1/T2补同轮EMA34以方便机制参照。', '',
              '若希望先争取当前成绩，建议先C2普通35，再C3普通34或C1普通34。它们有较强原图判别，且不像W0晚期明显接近单类输出；这不是得分预测。C2本身是控制实验，其得分高也不能算正确空间关系成功。',
              '若优先检验高低纹理关系，可用同类型同轮EMA34的T1/T2各一份；不要用T1普通34与T2普通25的差值直接声称机制有效。W1只保留为成熟组合参照，优先级较低。', '',
              '| 模型 | 权重 | 角色 | 开发Acc | BCE | 预测真实/AI | 提交CSV |', '|---|---|---|---:|---:|---|---|']
    important = {('C2', 'raw', 35), ('C3', 'raw', 34), ('C1', 'raw', 34), ('W0', 'raw', 8), ('W0', 'raw', 25),
                 ('T1', 'ema', 34), ('T2', 'ema', 34)}
    for candidate in candidates:
        if (candidate['variant'], candidate['kind'], candidate['epoch']) in important:
            lines.append(f'| {candidate["variant"]} | {candidate["kind"]}{candidate["epoch"]} | {candidate["role"]} | '
                         f'{candidate["accuracy"]:.2%} | {candidate["bce"]:.4f} | {candidate["predicted_real"]}/{candidate["predicted_AI"]} | '
                         f'[CSV]({(runtime.ROOT / candidate["submission"]).as_posix()}:1) |')
    lines += ['', '全部候选见stage_review_v2/adjusted_candidates.csv；全部原始导出见结果与提交索引.md。没有自动上传，比赛分数待用户反馈。', '',
              '## 运行与证据边界', '',
              '- 每1200秒监测，首批和首次评价另行检查；监测记录见monitor_20min.jsonl。Windows状态文件替换故障造成一次队列中断，已保存现场，增加有界重试后从T1第36轮恢复。未改变训练数学、数据、初始化或学习率；重复的未保存部分开销无法精确计数，不伪装为额外完成更新。',
              '- 从首项开始到末项结束约16小时19分；实际时间包括逐轮FP32预测、诊断、保存及一次恢复，不能当作纯GPU优化耗时。',
              '- historical_audit/为已反复接触数据的冻结后开发复测，不是新的独立外部验证，不据此返回调参。',
              '- 每项普通/EMA选中与末轮小批量FP32回放通过，全部720份权重/逐图文件哈希和开发指标独立复核。归一化和阈值均未用测试标签或预测比例拟合。',
              '- 1—40轮普通/EMA全部轻量权重保留；逐轮测试数量和双向改判表、曲线PNG/PDF及Excel已交付。',
              '- 统计解释保持单种子、重复开发、容量、不同选点、同权重分布干预、处理历史、来源未知和缺测试标签等限制；没有显著性或泛化SOTA主张。']
    (runtime.STATE / '完成分析与优先提交.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    effects = []
    for variant in runtime.VARIANTS:
        effects.append({'experiment': variant, 'formal_updates': 7000,
                        'verdict': 'inconclusive_competition;no_clear_mechanism_breakthrough',
                        'competition_accuracy': None, 'evidence': 'final_comparison.csv;matched_vs_E0.csv;mechanisms/fixed_weight_interventions.csv'})
    runtime.table(runtime.STATE / 'parameter_effect_map_final.csv', effects)
    runtime.save_json(runtime.STATE / 'final_review.json', {'all9_training_complete': True, 'completed_formal_updates': 63000,
                      'preflight_updates': 27, 'all720_checkpoints_and_predictions_verified': True,
                      'mechanism_diagnostics_complete': True, 'new_training_or_threshold_search_in_synthesis': False,
                      'new_competition_accuracy': None, 'best_reported_competition_accuracy': 0.759,
                      'raw_and_EMA_retained': True, 'runtime_failure_and_repair_preserved': True,
                      'followthrough': runtime.bridge.load_json(runtime.STATE / 'followthrough_verification.json')})
    runtime.save_json(runtime.STATE / 'handoff.json', {'state': 'completed_waiting_for_manual_competition_feedback',
                      'incumbent': 'GJ34=.759', 'next': 'One frozen candidate submission, no further training automatically',
                      'primary_candidates': ['C2raw35', 'C3raw34', 'C1raw34'], 'remaining_authorized_training': [],
                      'reports': ['完成分析与优先提交.md', '训练验证与逐轮测试预测.xlsx', 'stage_review_v2/adjusted_candidates.csv']})


if __name__ == '__main__':
    runtime.bridge.current.setup()
    synthesize(stage_review())

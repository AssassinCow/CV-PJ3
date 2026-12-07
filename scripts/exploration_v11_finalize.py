from datetime import datetime
import hashlib
from pathlib import Path
import shutil
import time

import numpy as np

import exploration_v11_common as common


ROOT, STATE = common.ROOT, common.STATE


def main():
    completion = common.load(STATE / 'completion.json')
    common.require(completion['completed'] and completion['formal_updates'] == 28000 and completion['verified_states'] == 320,
                   'Core evidence incomplete')
    contract = common.load(STATE / 'contract.json')
    for name, expected in contract['source_hashes'].items():
        common.require(common.digest(ROOT / name) == expected, 'Frozen training source changed')
    systems = common.read_rows(STATE / 'verified_primary_systems.csv')
    template = common.read_rows(common.DATA / 'sample_submission.csv')
    catalog = common.read_rows(STATE / 'verified_submission_catalog.csv')
    for item in catalog:
        path = ROOT / item['submission']
        rows = common.read_rows(path)
        common.require(common.digest(path) == item['sha256'] and len(rows) == 1000, 'Final CSV hash or size changed')
        common.require([row['image_id'] for row in rows] == [row['image_id'] for row in template], 'Final CSV official order differs')
        common.require(list(rows[0]) == ['image_id', 'label'] and all(row['label'] in ('0', '1') for row in rows), 'Final CSV format differs')
    for item in systems:
        changes = int(item['different_decisions_from_S784'])
        item.update(conditional_score_lower_from_S784=max(0., .784 - changes / 1000),
                    conditional_score_upper_from_S784=min(float(item['conditional_accuracy_ceiling_balanced1000']), .784 + changes / 1000),
                    score_bounds_require_same_full_scoring_domain=True)
    original = STATE / 'primary_submission_summary.csv'
    archived = STATE / 'primary_submission_summary_before_system_metric_correction.csv'
    if not archived.exists():
        shutil.copyfile(original, archived)
    common.table(original, systems)
    common.table(STATE / 'verified_primary_systems.csv', systems)
    matches = common.read_rows(STATE / 'mechanism_effect_map.csv')
    summaries = []
    verdicts = {
        'P0': ('B0', 'evidence_insufficient_to_replace_baseline', 'Added capacity does not consistently improve late validation; resize robustness regresses'),
        'P1': ('P0', 'evidence_insufficient_for_learned_region_selection', 'Best checkpoint improves native BCE but fixed-state effects conflict; attention nearly uniform'),
        'P2': ('P1', 'mixed_evidence_external_candidate_only', 'Some classification gains; resizing and AUC effects conflict; interaction intervention is not retrained ablation'),
        'P3': ('P1', 'discard_current_complementarity_claim_keep_frozen_candidate', 'Queries almost identical and head removal does not alter panel decisions; no complementarity demonstrated')}
    for variant, (parent, verdict, reason) in verdicts.items():
        selected = [row for row in matches if row['candidate'] == variant and row['parent'] == parent and int(row['block']) in (35, 40)]
        summaries.append({'variant': variant, 'parent': parent, 'verdict': verdict, 'reason': reason,
                          **{name: float(np.mean([float(row[name]) for row in selected]))
                             for name in ('accuracy_change', 'bce_change', 'auc_change', 'real_recall_change', 'fake_recall_change')},
                          'matched_states': len(selected), 'competition_difference': None})
    common.table(STATE / 'method_verdicts.csv', summaries)
    priority_keys = [('P2', 'raw', 34, 'FR18_equal'), ('P1', 'raw', 34, 'FR18_equal'), ('P2', 'ema', 37, 'FR18_equal')]
    priorities = []
    for rank, key in enumerate(priority_keys, 1):
        item = next(row for row in systems if (row['variant'], row['kind'], int(row['block']), row['system']) == key)
        priorities.append({'priority': rank, **item,
                           'reason': ['Frozen self-attention system; useful external comparison, local evidence mixed',
                                      'Matched block34 simple-query system to distinguish interaction from aggregation',
                                      'Same P2 trajectory EMA reference; not independent reproduction'][rank - 1]})
    common.table(STATE / 'priority_submissions.csv', priorities)
    lines = ['# V11优先提交与解释', '', '当前已报最好仍S784=0.784。以下顺序是下一批探索，不是分数保证；没有自动上传。', '',
             '|顺序|候选|真实/AI|实际融合开发Acc/BCE|相对S784改判|CSV|', '|---|---|---:|---:|---:|---|']
    for row in priorities:
        lines.append(f'|{row["priority"]}|{row["variant"]} {row["kind"]}/{row["block"]}＋FR18|{row["predicted_real"]}/{row["predicted_AI"]}|{float(row["accuracy"]):.2%}/{float(row["bce"]):.5f}|{row["different_decisions_from_S784"]}|{row["submission"]}|')
    lines.extend(['', '前两份同为普通第34块并固定融合FR18，可减少选点混杂；仍为完整方案差异，不直接证明某个机制。',
                  '第三份检验EMA，不是第二次独立训练。先做有信息量的方案比较，不连续扫相邻块。',
                  'P3普通34单模型预测580/420，但分布接近平衡不证明它更准，多查询行为也没有建立互补。该CSV仍在完整目录保留。',
                  '若完整1000张均参与计分，P2普通34系统与S784仅26张改判，则成绩变化最多2.6个百分点；公开子集未知时只能条件性使用此界限。',
                  '全部16个主单模型/系统、24份CSV及哈希见primary_submission_summary.csv与verified_submission_catalog.csv。'])
    (STATE / '优先提交文件.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    cost = common.load(STATE / 'budget.json')
    records = common.read_rows(STATE / 'attempt_ledger.csv')
    monitors = (STATE / 'monitor_20min.jsonl').read_text(encoding='utf-8').splitlines()
    common.save(STATE / 'resource_and_failure_accounting.json', {
        'formal_trainings': 4, 'formal_updates': 28000, 'original_exposures': 896000,
        'discarded_preflight_optimizer_updates': 12, 'formal_training_restarts': 0,
        'training_evaluation_seconds_sum': sum(float(row['elapsed_seconds']) for row in records),
        'wall_since_recorded_budget_start_seconds': time.time() - cost['started_unix'],
        'budget_clock_scope': 'Starts at prepare; initial implementation edits before prepare are not included',
        'training_monitor_interval_seconds': 1200, 'periodic_training_monitor_records': len(monitors),
        'final_synthesis_optimizer_updates': 0, 'external_new_competition_evaluations': 0,
        'failure_records': len((STATE / 'failures.jsonl').read_text(encoding='utf-8').splitlines()) if (STATE / 'failures.jsonl').exists() else 0})
    source_files = [ROOT / f'scripts/exploration_v11_{suffix}.py' for suffix in ('common', 'models', 'diagnosis', 'review', 'synthesis', 'finalize')]
    source_files.append(ROOT / 'scripts/exploration_v11.py')
    for path in source_files:
        destination = STATE / 'final_source' / path.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
    integrity = common.load(STATE / 'final_integrity_review.json')
    integrity.update(training_source_hashes_still_match=True, all24_CSVs_rechecked=True,
                     main_system_metrics_corrected=True, figures_visually_inspected=['P0', 'P1', 'P2', 'P3'],
                     final_source_hashes=common.source_hashes(source_files), completed_at=common.timestamp())
    common.save(STATE / 'final_integrity_review.json', integrity)
    completion.update(final_synthesis_completed=True, final_submission_catalog_rechecked=True,
                      finished_at=common.timestamp(), final_elapsed_since_prepare_seconds=time.time() - cost['started_unix'],
                      final_report='综合分析与候选.md', final_report_sha256=common.digest(STATE / '综合分析与候选.md'))
    common.save(STATE / 'completion.json', completion)
    handoff = ['# V11已完成', '', '四项核心训练、先行排序校准诊断、候选后的共同诊断、独立回放、320状态校验及24份CSV复核均完成。没有待续训练。',
               '当前状态以completion.json和final_integrity_review.json为准；不要根据旧启动消息重新开跑。',
               '研究结论见综合分析与候选.md和method_verdicts.csv；优先文件见优先提交文件.md。比赛成绩仍未知，最好仍S784=0.784。',
               'P1/P3注意力接近均匀、P3查询余弦约0.99973，不支持已学到互补证据。P2只有混合开发信号。',
               'B0所测缩放条件同时有校准可恢复部分和AUC损失；诊断124张，校准132张，均来自反复开发集。未使用测试校准，未做真实来源留出。',
               'primary_submission_summary.csv已修正系统开发指标为实际融合预测；早期表保存在before_system_metric_correction文件，模型及CSV没有改变。',
               'P4未启动，无多种子、全8000重训、自动提交、测试适配或阈值/融合搜索。所有本轮权重保留。',
               '下一步等待人工有限比较冻结候选的比赛反馈，不自动追加同类注意力层。']
    (STATE / 'HANDOFF.md').write_text('\n'.join(handoff) + '\n', encoding='utf-8')
    common.status('completed', core_variants=list(common.VARIANTS), pending=[], final_integrity_passed=True,
                  submissions=24, competition_accuracy=None)
    common.event('finalized', formal_updates=28000, verified_states=320, submissions=24)


if __name__ == '__main__':
    main()

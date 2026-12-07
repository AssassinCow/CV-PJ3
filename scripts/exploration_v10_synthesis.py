from collections import Counter
import hashlib
from pathlib import Path
import shutil
import time

import numpy as np
import torch

import exploration_v10 as experiment
import exploration_v10_common as common
from exploration_v10_models import model_for
from exploration_v10_review import profile


ROOT, STATE = common.ROOT, common.STATE
shared, bridge = experiment.shared, experiment.bridge


def retained_checkpoint(path):
    if path.exists():
        return path
    manifest = ROOT / 'research/checkpoint_staging_20261129_1512/move_manifest.csv'
    rows = common.read_rows(manifest)
    selected = next((row for row in rows if Path(row['source']).resolve() == path.resolve()), None)
    common.require(selected is not None, 'Missing old checkpoint has no relocation record: ' + str(path))
    archived = Path(selected['destination'])
    common.require(archived.exists() and common.digest(archived) == selected['sha256'], 'Archived old checkpoint is absent or changed')
    common.append(STATE / 'baseline/archive_reads.jsonl', {'requested': str(path), 'read_only_archive': str(archived),
                  'sha256': selected['sha256'], 'relocation_manifest_sha256': common.digest(manifest),
                  'training_replayed': False, 'archived_file_moved_or_deleted': False})
    return archived


def baseline_panels():
    folder = STATE / 'baseline/common_processing'
    complete = folder / 'verification.json'
    if complete.exists():
        return
    from mechanism_v8 import subset
    panel = subset(common.roles()[1], 128)
    batches = shared.loader(experiment.EvaluationImages([(row, condition) for condition in common.CONDITIONS for row in panel]))
    records = []
    for block in (20, 35, 40):
        for kind in ('raw', 'ema'):
            model = experiment.parent.Baseline().cuda().eval()
            checkpoint = retained_checkpoint(experiment.parent.RUNS['B0'] / f'checkpoints/{kind}/epoch{block:03d}.pt')
            saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
            model.load_state_dict(saved['model'])
            common.status('B0_common_processing', kind=kind, evaluation_block=block)
            rows = experiment.predict(model, batches)
            common.table(folder / f'{kind}_block{block:03d}.csv', rows)
            for condition in common.CONDITIONS:
                records.append({'variant': 'B0', 'kind': kind, 'block': block, 'condition': condition,
                                **shared.independent_metrics([row for row in rows if row['condition'] == condition])})
            if block == 40 and kind == 'raw':
                profile(model, 'B0')
            del model, saved
            torch.cuda.empty_cache()
    common.table(folder / 'metrics.csv', records)
    common.save(complete, {'passed': True, 'matching_v10_panel_IDs': [row['image_id'] for row in panel],
                'blocks': [20, 35, 40], 'conditions': list(common.CONDITIONS), 'new_training_updates': 0})
    del batches


def comparisons():
    rows = common.read_rows(STATE / 'baseline/common_processing/metrics.csv')
    native = common.read_rows(STATE / 'all_development_metrics.csv')
    for variant in common.load(STATE / 'contract.json')['core_variants']:
        history = bridge.read_metrics(common.RUNS[variant] / 'metrics.jsonl')
        for block in (20, 35, 40):
            for kind in ('raw', 'ema'):
                rows.extend({'variant': variant, 'kind': kind, 'block': block, 'condition': condition, **values}
                            for condition, values in history[block - 1]['weights'][kind]['conditions'].items())
    common.table(STATE / 'common_processing_matched.csv', rows)
    effects = []
    for candidate, parent in (('G0', 'B0'), ('G1', 'G0'), ('G1', 'G2'), ('X0', 'B0'), ('X1', 'X0'), ('X1', 'X2'), ('X3', 'X2'), ('X1', 'X3')):
        for kind in ('raw', 'ema'):
            for block in (20, 35, 40):
                first = [row for row in rows if row['variant'] == candidate and row['kind'] == kind and int(row['block']) == block]
                second = [row for row in rows if row['variant'] == parent and row['kind'] == kind and int(row['block']) == block]
                for condition in common.CONDITIONS:
                    first_value = next(row for row in first if row['condition'] == condition)
                    second_value = next(row for row in second if row['condition'] == condition)
                    effects.append({'candidate': candidate, 'parent': parent, 'kind': kind, 'block': block, 'condition': condition,
                                    **{name + '_change': float(first_value[name]) - float(second_value[name]) for name in ('accuracy', 'bce', 'auc', 'real_recall', 'fake_recall')}})
    common.table(STATE / 'common_processing_effects.csv', effects)
    result = []
    for candidate, parent in (('G1', 'G0'), ('G1', 'G2'), ('X1', 'X0'), ('X1', 'X2'), ('X3', 'X2'), ('X1', 'X3')):
        for scope, blocks in (('fixed20_35_40', (20, 35, 40)), ('late35_40', (35, 40))):
            chosen = [row for row in effects if row['candidate'] == candidate and row['parent'] == parent and row['block'] in blocks]
            raw = [row for row in chosen if row['condition'] == 'raw']
            processed = [row for row in chosen if row['condition'] != 'raw']
            matched_native = []
            for kind in ('raw', 'ema'):
                for block in blocks:
                    first = next(row for row in native if row['variant'] == candidate and row['kind'] == kind and int(row['block']) == block)
                    second = next(row for row in native if row['variant'] == parent and row['kind'] == kind and int(row['block']) == block)
                    matched_native.append({name: float(first[name]) - float(second[name]) for name in ('accuracy', 'bce', 'auc', 'worst_group_recall')})
            result.append({'candidate': candidate, 'parent': parent, 'scope': scope,
                           **{name + '_average_change': float(np.mean([row[name] for row in matched_native])) for name in ('accuracy', 'bce', 'auc', 'worst_group_recall')},
                           'processing_accuracy_average_change': float(np.mean([row['accuracy_change'] for row in processed])),
                           'processing_BCE_average_change': float(np.mean([row['bce_change'] for row in processed])),
                           'matched_native_states': len(matched_native), 'processing_conditions': 3, 'competition_difference': None})
    common.table(STATE / 'mechanism_effect_map.csv', result)
    return result


def decision(effect_map):
    def item(candidate, parent):
        return next(row for row in effect_map if row['candidate'] == candidate and row['parent'] == parent and row['scope'] == 'late35_40')

    group_rows = [item('G1', parent) for parent in ('G0', 'G2')]
    cross_rows = [item('X1', parent) for parent in ('X0', 'X2')]
    joint = item('X3', 'X2')
    group_support = all(row['accuracy_average_change'] >= 0 and row['bce_average_change'] < 0
                        and row['auc_average_change'] >= 0 and row['worst_group_recall_average_change'] >= 0 for row in group_rows)
    cross_support = all(row['accuracy_average_change'] > 0 and row['bce_average_change'] < 0
                        and row['auc_average_change'] >= 0 and row['processing_accuracy_average_change'] >= 0 for row in cross_rows)
    cross_support = cross_support and joint['accuracy_average_change'] > 0 and joint['bce_average_change'] < 0
    result = {'at': common.timestamp(), 'G_control_support': group_support, 'X_control_support': cross_support,
              'evidence': {'G': group_rows, 'X': cross_rows, 'joint_vs_misaligned': joint},
              'decision_rule_scope': 'Post-core conservative descriptive coherence review; not a preregistered significance test or parameter search',
              'combination_C0': 'eligible' if group_support and cross_support else 'not_started_insufficient_control_support',
              'proxy_holdout_D_pair': 'eligible_X1' if cross_support else 'eligible_G1' if group_support else 'not_started_insufficient_control_support',
              'test_statistics_or_leaderboard_used': False, 'new_competition_accuracy': None}
    path = STATE / 'conditional_decision.json'
    if path.exists():
        existing = common.load(path)
        common.require({key: value for key, value in existing.items() if key != 'at'} == {key: value for key, value in result.items() if key != 'at'}, 'Frozen conditional evidence changed')
        return existing
    common.freeze(path, result)
    return result


def catalog_and_report(effect_map, conditional):
    primary = common.read_rows(STATE / 'primary_submission_summary.csv')
    lines = ['# V10结果、机制判断与候选', '', '本轮7项核心训练全部完成。已报最好完整系统仍为0.784，新候选均未自动提交。', '',
             '## 主候选', '', '|模型|权重/块|开发Acc|BCE|最差代理组召回|测试真实/AI|固定FR18系统真实/AI|', '|---|---|---:|---:|---:|---:|---:|']
    for row in primary:
        lines.append(f"|{row['variant']}|{row['kind']}/{row['block']}|{float(row['accuracy']):.2%}|{float(row['bce']):.5f}|{float(row['worst_group_recall']):.2%}|{1000-int(row['predicted_AI'])}/{row['predicted_AI']}|{1000-int(row['system_predicted_AI'])}/{row['system_predicted_AI']}|")
    lines.extend(['', '以上是同一原图BCE规则选出的完整方案，不是相同更新位置的纯机制效果；后者见matched_blocks_20_35_40.csv。', '',
                  '## 机制对照', '', '|候选/参照|35/40块普通EMA平均Acc变化|BCE变化|最差组召回变化|处理Acc变化|', '|---|---:|---:|---:|---:|'])
    for row in effect_map:
        if row['scope'] == 'late35_40':
            lines.append(f"|{row['candidate']}/{row['parent']}|{row['accuracy_average_change']:+.2%}|{row['bce_average_change']:+.5f}|{row['worst_group_recall_average_change']:+.2%}|{row['processing_accuracy_average_change']:+.2%}|")
    lines.extend(['', '这些均为单seed17、同一反复开发集上的描述性对照。平均取舍不能被当作显著性或比赛效果；逐条件、逐块数据完整保留。', '',
                  '## 条件追加', '',
                  f"- G控制支持：{conditional['G_control_support']}；X控制支持：{conditional['X_control_support']}。",
                  f"- C组合：{conditional['combination_C0']}。",
                  f"- D代理域留出：{conditional['proxy_holdout_D_pair']}。", '',
                  '## 完整性与边界', '',
                  '- 每模型6800原图、224000曝光、7000更新；7模型共49000正式核心更新。560份普通/EMA状态及逐图文件独立核验。',
                  '- 首批/首次评价与队列每20分钟监测记录完整，21次预检优化器更新丢弃；无数学修复后重训核心轨迹。',
                  '- G前875步与B0状态精确匹配；组标准化/质心/q没有读取开发或测试。类内粗外观代理组不是真实生成器标签。',
                  '- X四模型同参数量、初始化、两尺度和图像流，空间操作是主要变化；NPR固定参考仍保留。',
                  '- 各候选选中与末步FP32独立回放通过，像素CPU除255路径一致；CSV官方1000行顺序、标签方向与阈值0.5核验。',
                  '- 普通EMA来自同一次训练，稳定并不等于准确或跨种子可复现；真实比赛结果仍待人工提交。',
                  '- 旧数据/模型/提交未删除。当前不自动全8000、多种子、五折、测试适配或融合阈值搜索。',
                  '- 处理面板是受控干预，不代表测试域；低频探针AUC0.54443，不支持强线性外观标签关联。', '',
                  '文件：primary_submission_summary.csv为主候选；all_submission_files.csv为提交哈希与重复判断；figures/为每模型曲线；paired_prediction_changes.csv含同图改判；common_processing_effects.csv含同处理比较；cost/为计算/吞吐口径。'])
    (STATE / '结果分析与提交.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    costs = []
    for path in sorted((STATE / 'cost').glob('*.json')):
        row = common.load(path)
        costs.append({key: value for key, value in row.items() if key not in ('image_IDs', 'FLOPs_exclude')})
    common.table(STATE / 'cost/summary.csv', costs)
    common.save(STATE / 'completion_review.json', {'core_completed': True, 'conditional_decision': conditional,
                'report_sha256': common.digest(STATE / '结果分析与提交.md'),
                'known_best_competition_accuracy': .784, 'new_competition_accuracy': None,
                'source_sha256': common.digest(Path(__file__)), 'automatic_upload': False})


def main():
    common.require(common.load(STATE / 'core_completion.json')['completed'], 'Core experiments not complete')
    bridge.current.setup()
    stop, worker = common.start_monitor()
    try:
        baseline_panels()
        effect_map = comparisons()
        conditional = decision(effect_map)
        catalog_and_report(effect_map, conditional)
        common.event('core_synthesis_completed', conditional=conditional['proxy_holdout_D_pair'])
        print(conditional, flush=True)
    finally:
        stop.set()
        worker.join(timeout=2)


if __name__ == '__main__':
    main()

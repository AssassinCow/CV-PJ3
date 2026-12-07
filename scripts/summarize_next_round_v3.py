import csv
import json
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/next_round_v3_20261126'
RUNS = {'J0': 'J0_full512_JPEG_only_s17', 'GJ': 'NX3R1_GJ_nprGN32_native512_J0_micro8_s17',
        'SJ': 'NX3_SJ_nprBN_native512_scaleonly_s17', 'LJ': 'NX3_LJ_nprBN_native512_J0_earlyLR_s17'}


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    stability = []
    for variant, run in RUNS.items():
        base = ROOT / 'runs' / run
        previous, flips = None, []
        for epoch in range(1, 41):
            rows = read_csv(base / f'dev/epoch{epoch:03d}.csv')
            identities = [row['image_id'] for row in rows]
            current = [float(row['logit']) >= 0 for row in rows]
            if previous is not None:
                if identities != previous[0]:
                    raise ValueError('Development IDs changed')
                if epoch >= 16:
                    flips.append(sum(before != after for before, after in zip(previous[1], current)))
            previous = (identities, current)
        summary = {'variant': variant, 'epoch_range': '16-40', 'development_images': 1200,
                   'dev_adjacent_flip_median': statistics.median(flips), 'dev_adjacent_flip_max': max(flips),
                   'test_AI_min': '', 'test_AI_max': '', 'test_adjacent_flip_median': '', 'test_adjacent_flip_max': ''}
        if variant != 'J0':
            distribution = read_csv(STATE / 'delivery' / variant / f'distribution_{variant}.csv')
            late = [row for row in distribution if int(row['epoch']) >= 16]
            summary.update({'test_AI_min': min(int(row['predicted_AI']) for row in late),
                            'test_AI_max': max(int(row['predicted_AI']) for row in late),
                            'test_adjacent_flip_median': statistics.median(int(row['flips_vs_previous_epoch']) for row in late),
                            'test_adjacent_flip_max': max(int(row['flips_vs_previous_epoch']) for row in late)})
        stability.append(summary)
    write_csv(STATE / 'stability_recount.csv', stability)
    effects = [
        {'variant': 'GJ', 'parent': 'J0', 'change': 'BN24_to_GN32_24',
         'observation': 'dev adjacent flip median58_to47,max204_to129; test median116,max294 at epochs16to40',
         'verdict': 'partial_development_stabilization; competition_inconclusive',
         'limitation': 'GN micro8 accumulation4 FP32 verified; one seed; test J0 lacks all40 predictions'},
        {'variant': 'SJ', 'parent': 'R0_J0_H_operation_mask', 'change': 'retain_H_scale_slots_disable_all_JPEG',
         'observation': 'epoch20 scale_AUC0.97894,JPEG85_AUC0.53235; test_AI17to79 at epochs16to40',
         'verdict': 'discard_as_current_robustness_replacement; retain_failure_control; competition_unknown',
         'limitation': 'publishedPNG512 does not remove prior histories; source mechanisms unverified'},
        {'variant': 'LJ', 'parent': 'J0', 'change': 'LRx0.25_from_epoch6; no_other_training_change',
         'observation': 'first5 exact replay; dev flip median58_to53,max204_to96; test median145,max409',
         'verdict': 'partial_development_stabilization; competition_inconclusive',
         'limitation': 'no direct all40 J0 test baseline; residual instability and domain shift remain'},
    ]
    write_csv(STATE / 'parameter_effect_map.csv', effects)
    mechanisms = read_csv(STATE / 'fixed_epoch_mechanism_comparison.csv')
    lookup = {(row['variant'], int(row['epoch']), row['condition']): row for row in mechanisms}
    interactions = []
    for epoch in (20, 35, 40):
        for condition in ('raw', 'JPEG75', 'JPEG85', 'resize_half_restore', 'resize_075_then_JPEG85_then_restore'):
            if all((variant, epoch, condition) in lookup for variant in ('R0', 'J0', 'SJ', 'H')):
                row = {'epoch': epoch, 'condition': condition}
                for metric in ('accuracy', 'bce', 'auc'):
                    values = {variant: float(lookup[(variant, epoch, condition)][metric]) for variant in ('R0', 'J0', 'SJ', 'H')}
                    row[f'{metric}_H_minus_J0_minus_SJ_plus_R0'] = values['H'] - values['J0'] - values['SJ'] + values['R0']
                interactions.append(row)
    write_csv(STATE / 'operation_mask_interaction.csv', interactions)
    candidate_rows = read_csv(STATE / 'candidate_comparison.csv')
    lines = ['# 剩余三项实验：完成状态与结果判断', '',
             '2026-11-27，Asia/Shanghai。GJ、SJ、LJ各完成seed17的40轮、7000更新，合计120轮、21000次正式更新；'
             '120个检查点均完成测试预测，全部原图与处理诊断、权重、提交格式及逐图计数独立核验通过。',
             '每20分钟监测并落盘，最后一次训练／推理队列在01:21完成。新比赛成绩均未知，当前已报告最好仍为0.669。', '',
             '## 已冻结候选', '',
             '| 实验 | 候选 | 轮次 | 原图开发准确率 | 预测真实 | 预测AI |',
             '|---|---|---:|---:|---:|---:|']
    for row in candidate_rows:
        lines.append(f'| {row["variant"]} | {row["role"]} | {row["epoch"]} | {float(row["dev_accuracy"]):.2%} | '
                     f'{row["predicted_real"]} | {row["predicted_AI"]} |')
    lines += ['', 'primary按原先登记的10个时点、两个边界条件平均BCE选择；fixed020是事前固定对照。'
              '所有候选在读取本项测试预测前冻结，未按预测比例改选点。', '',
              '## 1. GN改善部分开发稳定性，但没有消除测试波动', '',
              '在同一开发1200、相同16—40轮相邻跨度上，J0/GJ的改判中位数为58/47，最大值204/129。'
              'GJ测试相邻改判中位数仍为116、最大294，预测AI范围176—592。说明去掉跨批统计后波动仍存在，'
              'BN运行统计不能解释全部问题。该对照涉及GN的运行方式修复，micro8累计4，有效32张、初始化相同；'
              'FP32梯度等价及恢复检查通过，但BF16浮点运算分组变化已披露。', '',
              '这支持部分开发稳定性改善，不证明测试提升。J0只有11个测试权重点，不能拿其5轮跨度与GJ相邻1轮直接比较。', '',
              '## 2. 仅缩放增强没有替代JPEG增强，稳定也可能是塌陷', '',
              '固定第20轮、相同真假各128张面板：SJ缩小恢复AUC为0.97894，但JPEG85 AUC仅0.53235，'
              'JPEG75 AUC0.55139；JPEG85下AI召回仅3.125%。这同时出现排序区分和阈值判别退化，不能只归因于阈值。', '',
              '对照J0第20轮，JPEG85 AUC0.98468、缩小恢复AUC0.61304。二者揭示增强对应的证据取舍。'
              '完整H第20轮JPEG85 AUC0.95282、缩小恢复AUC0.90979，但H并未在所有条件都占优。', '',
              'SJ在16—40轮测试相邻改判中位数仅6张，却只预测17—79张AI；这种稳定是预测趋向单类，不能视为成功。'
              '不继续把仅缩放当作稳健替代配方，保留作为失败对照。真实比赛结论仍未知。', '',
              '主候选落在第1轮，恰好暴露了既有边界选择规则在该配方上的局限：它选择相对较小的边界损失，'
              '并不意味着模型已充分学会任务。按原协议保留该文件，不事后换一轮包装为原先主候选；固定20轮文件并列提供。', '',
              '## 3. 提前降学习率也没有单独解决问题', '',
              'LJ前5轮训练指标、逐图开发logit及第5轮模型张量均与J0完全一致，第6轮起学习率才乘0.25。'
              '在16—40轮，开发相邻改判中位数从58降至53，最大值从204降至96；'
              '但测试相邻改判中位数仍145、最大409，预测AI范围76—603。较小学习率没有消除域外敏感性。', '',
              '第20轮JPEG85 AUC0.98212、缩小恢复AUC0.57300，仍保留J0对尺度变化的薄弱点。'
              '目前只支持部分开发波动减弱，不能称过拟合或迁移问题已解决，也不能声称测试波动比J0更大或更小。', '',
              '## 文件与核验', '',
              '- `outputs/remaining_v3_20261126/剩余三项实验逐轮测试预测分布.xlsx`：并排及各实验40轮，共4张表，数值按源CSV逐格核对。',
              '- `delivery/{GJ,SJ,LJ}/distribution_*.csv`：逐轮计数、分位数、改判、排序与开发指标。',
              '- `delivery/{GJ,SJ,LJ}/per_image_*.csv`：每张测试图的40轮输出。',
              '- `fixed_epoch_mechanism_comparison.csv`：固定20/35/40轮的R0/J0/SJ/H及GJ/LJ对照。',
              '- `operation_mask_interaction.csv`：固定操作槽位上的H−J0−SJ+R0系统差异，没有多种子或显著性主张。',
              '- `parameter_effect_map.csv`：变化、观测、判定、限制；`stability_recount.csv`：独立开发／测试波动统计。',
              '- `GJ/SJ/LJ_training_validation.png`及同名PDF：逐轮原始准确率和BCE，不平滑。',
              '- `independent_review_*.json`、`final_review.json`：训练／预测完整性核验，不能替代比赛成绩。', '',
              '开跑预检共18次优化器更新（含归档全批预检），另有GN梯度等价反传；'
              '初始全批GN正式进程在首轮完成前中断，完整计数不可恢复，单独披露，不把额外成本写为零。'
              '正式候选均随机初始化，无预训练、外部图像、测试训练、伪标签或测试统计重估。', '',
              '## 提交文件', '']
    for row in candidate_rows:
        lines.append(f'- {row["variant"]} {row["role"]} 第{row["epoch"]}轮：[{Path(row["submission"]).name}]'
                     f'({(ROOT / row["submission"]).as_posix()}:1)')
    lines += ['', '主候选先比较GJ25与LJ25可检验原方案的两项机制；fixed20用于匹配轮次比较。'
              '未根据测试输出接近500来排序，未自动上传，也不自动开启新的训练队列。', '', 'Origin Skill：auto-research。']
    (STATE / '结果分析与文件索引.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({'passed': True, 'effects': len(effects), 'stability_rows': len(stability),
                      'interaction_rows': len(interactions), 'candidate_files': len(candidate_rows)}))


if __name__ == '__main__':
    main()

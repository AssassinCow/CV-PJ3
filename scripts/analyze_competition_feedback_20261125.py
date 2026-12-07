import csv
from datetime import datetime, timezone, timedelta
import hashlib
import io
import json
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / 'analysis/competition_feedback_20261125'


def read_csv(relative):
    with (ROOT / relative).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def checksum(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1048576), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def main():
    template = read_csv('data/sample_submission.csv')
    identifiers = [row['image_id'] for row in template]
    paths = {
        'original99': 'analysis/original_npr_submission_20261124/submission_original_npr_s17.csv',
        'D1': 'research/diagnosis_v1/submissions/submission_D1_s17_step26250.csv',
        'D3': 'research/diagnosis_v1/submissions/submission_D3_s17_step26250.csv',
        'C0': 'research/cross_group_v1/submissions/C0/submission_CG1_C0_s17_step22750.csv',
        'C2': 'research/debias_v6/external_reference_20261124/submission_v6_C2_seed17.csv',
    }
    scores = {'original99': .530, 'D1': .604, 'D3': .554, 'C0': None, 'C2': .483}
    formats = {}
    for identifier in identifiers:
        with Image.open(ROOT / 'data/dataset/test' / identifier) as source:
            formats[identifier] = source.format
    variants, loaded = {}, {}
    for variant, path in paths.items():
        rows = read_csv(path)
        assert len(rows) == 1000 and [row['image_id'] for row in rows] == identifiers
        assert list(rows[0]) == ['image_id', 'label'] and all(row['label'] in {'0', '1'} for row in rows)
        table = {kind: {'predicted_real': 0, 'predicted_AI': 0} for kind in sorted(set(formats.values()))}
        for row in rows:
            table[formats[row['image_id']]]['predicted_AI' if row['label'] == '1' else 'predicted_real'] += 1
        variants[variant] = {
            'submission_file': path, 'sha256': checksum(ROOT / path), 'competition_score': scores[variant],
            'images': len(rows), 'predicted_AI': sum(int(row['label']) for row in rows),
            'format_prediction_crosstab': table,
            'agreement_with_PNG_AI_other_real_rule': sum(int(row['label']) == int(formats[row['image_id']] == 'PNG') for row in rows) / 1000,
        }
        loaded[variant] = rows
    assert variants['original99']['agreement_with_PNG_AI_other_real_rule'] == 1
    receipt = load_json(ROOT / 'research/cross_group_v1/submissions/C0/receipt.json')
    freeze = load_json(ROOT / 'research/cross_group_v1/submissions/C0/freeze.json')
    directory = ROOT / 'research/cross_group_v1/submissions/C0'
    assert all(checksum(directory / name) == expected for name, expected in receipt['files'].items())
    assert checksum(ROOT / 'runs/V6_main_C0_s17/checkpoints/step_022750.pt') == freeze['checkpoint_sha256']
    logits = read_csv('research/cross_group_v1/submissions/C0/predictions.csv')
    assert [row['image_id'] for row in logits] == identifiers
    for row, output in zip(loaded['C0'], logits):
        values = json.loads(output['view_logits'])
        assert abs(sum(values) / len(values) - float(output['logit'])) < 1e-12
        assert int(row['label']) == int(float(output['logit']) >= 0)
    variants['C0']['current_integrity_recheck_passed'] = True
    variants['C0']['historical_independent_replay_passed'] = load_json(ROOT / 'research/cross_group_v1/verification/C0.json')['passed']
    changed = sum(first['label'] != second['label'] for first, second in zip(loaded['D1'], loaded['D3']))
    paired = {'different_predictions': changed, 'net_correct_change': -50,
              'conditional_wrong_to_correct': (changed - 50) // 2, 'conditional_correct_to_wrong': (changed + 50) // 2,
              'assumptions': 'Scored uploads correspond to these local CSVs and all1000 images are scored. Server-side file hashes unavailable.'}
    aggregate = {}
    for variant in ('D1', 'D3'):
        correct = round(scores[variant] * 1000)
        predicted = variants[variant]['predicted_AI']
        true_positive = (correct + predicted - 500) // 2
        true_negative = correct - true_positive
        aggregate[variant] = {'TP': true_positive, 'TN': true_negative, 'FP': 500 - true_negative, 'FN': 500 - true_positive,
                              'real_recall': true_negative / 500, 'AI_recall': true_positive / 500}
    study = ROOT / 'research/cross_group_v1'
    records = [json.loads(line) for line in (ROOT / 'runs/CG1_E0_s17/metrics.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    progress = {'observed_time_local': datetime.now(timezone(timedelta(hours=8))).isoformat(),
                'stale_status': load_json(study / 'status.json'), 'E0_last_complete_saved_block': records[-1]['block'],
                'E0_last_saved_step': records[-1]['step'], 'E0_saved_training_minutes': records[-1]['wall_seconds'] / 60,
                'completed_run_result_files': {variant: (ROOT / f'runs/CG1_{variant}_s17/result.json').exists() for variant in ('E0', 'E1', 'E2', 'E3', 'F1', 'F2')},
                'current_process_check': 'No python.exe process observed through Get-CimInstance in this turn',
                'state': 'incomplete_not_running_deadline_expired',
                'exit_cause': 'Not established from saved logs; no terminal exception or completed-run receipt found',
                'C0_export_complete': True, 'F1_F2_available': False,
                'training_restarted': False, 'original_protocol_deadline_preserved': True}
    board = [
        {'rank': 1, 'team': 'Jimmmyyyyyyyyy', 'score': 1., 'entries': 18},
        {'rank': 2, 'team': 'liuqiyu', 'score': 1., 'entries': 20},
        {'rank': 3, 'team': 'CattleHorse', 'score': 1., 'entries': 2},
        {'rank': 4, 'team': 'fredffu', 'score': .810, 'entries': 1},
        {'rank': 5, 'team': 'wangyhan', 'score': .801, 'entries': 15},
        {'rank': 6, 'team': 'Di Deut Carbide', 'score': .790, 'entries': 15},
        {'rank': 7, 'team': 'Frank Yang', 'score': .688, 'entries': 5},
        {'rank': 8, 'team': 'kewan111', 'score': .672, 'entries': 2},
        {'rank': 9, 'team': 'zhenghongbo', 'score': .656, 'entries': 3},
        {'rank': 10, 'team': 'gagipusn', 'score': .639, 'entries': 5},
        {'rank': 11, 'team': 'Elesia', 'score': .622, 'entries': 9},
        {'rank': 12, 'team': 'alexanderwei_ds', 'score': .615, 'entries': 5},
        {'rank': 13, 'team': 'Aerondight_Geralt', 'score': .611, 'entries': 10},
        {'rank': 14, 'team': 'Ronzel Wang', 'score': .572, 'entries': 10},
    ]
    screenshots = [Path('C:/Users/LZX/AppData/Local/Temp/codex-clipboard-b77df88b-31c1-4fa7-bef2-20d6724dae86.png'),
                   Path('C:/Users/LZX/AppData/Local/Temp/codex-clipboard-bf3a2e83-47e3-4430-8ea8-4a4ccd12dab4.png')]
    evidence = {'time_local': progress['observed_time_local'], 'source': 'User screenshots plus live Kaggle visible DOM independently read with browser',
                'screenshot_sha256': {str(path): checksum(path) for path in screenshots},
                'urls': {'leaderboard': 'https://www.kaggle.com/competitions/ai-generated-image-detection-benchmark/leaderboard',
                         'overview': 'https://www.kaggle.com/competitions/ai-generated-image-detection-benchmark/overview',
                         'rules': 'https://www.kaggle.com/competitions/ai-generated-image-detection-benchmark/rules',
                         'submissions': 'https://www.kaggle.com/competitions/ai-generated-image-detection-benchmark/submissions'},
                'leaderboard': board, 'all1000_test_images_scored': True, 'official_class_counts': {'real': 500, 'AI': 500},
                'public_overview_anyone_can_participate': True, 'public_overview_csv_only_no_code_weights_or_report_required': True,
                'course_no_pretrained_rule_found_in_checked_public_overview_or_rules': False,
                'public_discussions': 'No discussions found', 'public_notebooks': 'No notebooks found',
                'competitor_methods_or_course_compliance_verified': False,
                'full_score_interpretation': 'Observed perfect score on this fixed test set; does not establish a compliant from-scratch generalization result or demonstrate misconduct',
                'variants': variants, 'D3_minus_D1_paired_aggregate': paired, 'conditional_confusion': aggregate,
                'aggregate_confusion_assumptions': 'Scored uploads match local CSVs, full1000 Accuracy and official500/500 composition. No individual test labels inferred or saved.',
                'original_model_encoding_interpretation': 'All1000 decisions coincide with a container-based rule; strong behavior-level shortcut evidence, not proof the network reads file headers or that encoding is its only internal feature',
                'execution_audit': progress, 'new_training': False, 'new_model_inference': False,
                'test_labels_inferred': False, 'test_threshold_search': False, 'automatic_upload': False}
    write_json(TARGET / 'feedback_and_leaderboard.json', evidence)
    write_json(study / 'execution_audit_20261125.json', progress)
    write_json(ROOT / 'research/diagnosis_v1/feedback_20261125.json', {
        'source': evidence['source'], 'D1': variants['D1'], 'D3': variants['D3'], 'paired_aggregate': paired,
        'conditional_confusion': aggregate, 'assumptions': evidence['aggregate_confusion_assumptions'],
        'historical_best': .611, 'D3_improved_D1': False, 'test_labels_inferred': False,
        'evidence_record': str((TARGET / 'feedback_and_leaderboard.json').relative_to(ROOT))})
    lines = [
        '# D3比赛反馈、排行榜与后续测试', '',
        '2026-11-25（Asia/Shanghai）。本轮只读取用户截图、Kaggle可见页面、已有预测与训练记录，并读取测试文件编码头部；没有新训练、模型推理、测试拟合、阈值搜索、逐图测试标签推断或自动上传。', '',
        '## 1．可以提交的文件', '',
        '`research/cross_group_v1/submissions/C0/submission_CG1_C0_s17_step22750.csv`已经生成。当前复核1000行、模板顺序、标签0/1、阈值0.5、平均块logit、权重/CSV哈希均通过；历史独立回放复现v6 select800准确率85.625%。比赛分数未知。', '',
        'C0是完整RGB ResNet18＋GroupNorm的最小处理系统，不新增JPEG、缩放或JS；与已提交0.483的C2共享骨干、训练划分和22750步选择。补测C0可检验此前增强选择的实际代价，不能保证它更高。', '',
        '九小时队列没有完成：E0最近保存2450步，日志评价到2625步；当前没有Python训练进程，六项均没有完成回执，F1/F2不存在。最后保存的正式训练耗时约5.29分钟，不能将整夜经过时间当成已执行训练。退出原因未从日志确认。原截止时间已过，本轮没有擅自延长或重启训练。', '',
        '## 2．D3相对D1的外部结果', '',
        '| 方案 | 开发原图Accuracy（同dev1200） | 比赛Accuracy | 比赛真实召回，条件推算 | 比赛AI召回，条件推算 |',
        '|---|---:|---:|---:|---:|',
        '| D1，整图JPEG75后裁块 | 85.0% | 60.4% | 46.2% | 74.6% |',
        '| D3，裁块后JPEG75 | 81.0% | 55.4% | 48.4% | 62.4% |', '',
        '条件推算依赖截图/在线分数对应这些本地CSV、全部1000图计分、官方真假各500张；服务端上传哈希未取得。只做全体汇总，不恢复逐图真值。', '',
        '两文件210张预测不同，条件汇总为纠正80张、新增130张错误，净少对50张。D3真实图多对11张，AI图少对61张；不是两类全面改善。改顺序同时改变JPEG网格原点和边界上下文，结论限定这一次完整方案比较，不推广到所有裁块或JPEG策略。', '',
        'D3开发/比赛准确率仍差25.6个百分点，D1差24.6个百分点；该处理没有解决核心迁移落差。当前不建议提交D2/D4等未见组诊断模型，也不制作D1/D3的排行榜驱动融合或阈值变体。', '',
        '## 3．原99.58%模型的新证据', '',
        '在线提交记录确认原始模型比赛分数0.530。逐图预测与真实文件编码交叉统计：', '',
        '| 实际编码 | 预测真实 | 预测AI |', '|---|---:|---:|', '| JPEG | 965 | 0 |', '| PNG | 0 | 30 |', '| WebP | 5 | 0 |', '',
        '其1000张决策与“PNG→AI、其余→真实”规则100%一致，直接显示原验证高分路线的行为与编码来源高度绑定。模型输入是解码RGB，不能说它读取了后缀/文件头，也不能由一致预测唯一证明内部机制；但结合训练真图全JPEG、AI全PNG，这是比单看分数更强的来源捷径证据。', '',
        'D1/D3/C0已不再严格遵循这个规则，但这不等于其他网格、缩放历史和来源线索已消失。统一最后一次编码只能改变新增处理，不能消除完整历史。', '',
        '## 4．排行榜实际说明什么', '',
        '本次在线核实14队，当前最好0.611排第13。前三1.000；第四0.810（1次提交），第五0.801（15次），第六0.790（15次）；第七0.688。相对0.810差19.9个百分点，即同1000张少判对199张；相对1.000差389张。', '',
        'Overview写明任意个人/队伍可参与，仅交CSV，无需代码、权重或报告；本次检查的Overview/Rules未显示课程禁预训练要求。Discussion无公开讨论，Code无公开笔记本。不能默认所有榜单队伍都处在课程约束内，也不能断言他们违规。', '',
        '三个1.000只能确认在这套固定测试上全对，无法证明未知生成器泛化、从零训练合规性或解释使用何种方法。可能的训练条件、数据来源、可见捷径或方法差异都没有被公开材料区分；应向助教核实同约束可复现分数和榜单审核口径，不能用未经核实的猜测解释掉我们与0.79—0.81的实际差距。', '',
        '全部测试图计分已由官方说明和榜单确认，这不是只在很小公开子集上的随机分差；同时也没有保留未反馈的独立测试部分供当前结论确认。提交次数本身不能解释差距：0.810仅提交1次，1.000有队伍仅提交2次。', '',
        '## 5．当前痛点与下一步', '',
        '已明确的痛点是监督/数据奖励了跨来源不稳定的区别，且本地评价对比赛性能的指导不足；没有找到标签/ID/格式算术错位这种足以解释全部差距的工程错误。原始路线的编码捷径已有直接行为证据，D3的负结果否定了本次处理顺序修复的预期。', '',
        '尚未证明新监督改善跨组迁移：昨晚E0/E1/E2及F1/F2未完成，不能以计划或短程结果代替完整实验。现阶段最有价值且已可执行的外部对照是提交已有C0。之后若继续新训练，应恢复可审计的小队列并先取得匹配监督对照，而不是继续JPEG/JS细节搜索。', '',
        '向助教核实的问题：前三满分是否为课程约束下审核过的学生结果；是否存在公开方法/基线或官方数据补充；从零训练、外部数据、测试来源匹配和人工标注的课程边界。此处只是建议核实，没有向任何人发送消息。', '',
        '证据：`feedback_and_leaderboard.json`、`research/diagnosis_v1/feedback_20261125.json`及`research/cross_group_v1/execution_audit_20261125.json`。原冻结协议、模型、CSV与导出前回执均保留。',
    ]
    TARGET.mkdir(parents=True, exist_ok=True)
    (TARGET / 'D3结果与排行榜分析.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({'D1': .604, 'D3': .554, 'original99': .530, 'C0_verified_and_ready': True,
                      'original99_encoding_rule_agreement': 1., 'paired_D3_minus_D1': paired,
                      'completed_new_trainings': 0, 'report': str(TARGET / 'D3结果与排行榜分析.md')}, ensure_ascii=False))


if __name__ == '__main__':
    main()

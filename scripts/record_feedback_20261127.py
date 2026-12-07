import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'research/competition_feedback_20261127'
SCORES = {'GJ': 0.744, 'FR': 0.739, 'LJ': 0.731, 'J0': 0.699}


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    selected = read_csv(ROOT / 'research/submission_selection_20261127/selected_candidates.csv')
    feedback = []
    conditional = []
    for row in selected:
        submission = ROOT / row['submission']
        if sha256(submission) != row['submission_sha256']:
            raise ValueError('Submitted file identity changed')
        actual = read_csv(submission)
        ai_count = sum(int(value['label']) for value in actual)
        score = SCORES[row['method']]
        feedback.append({'method': row['method'], 'epoch': int(row['epoch']), 'accuracy': score,
                         'submission': row['submission'], 'submission_sha256': row['submission_sha256'],
                         'predicted_real': len(actual) - ai_count, 'predicted_AI': ai_count,
                         'gain_vs_previous_best_percentage_points': round((score - 0.669) * 100, 3)})
        correct = round(score * 1000)
        if (correct - 500 + ai_count) % 2:
            raise ValueError('Score/count parity inconsistent with conditional assumptions')
        true_positive = (correct - 500 + ai_count) // 2
        false_positive = ai_count - true_positive
        true_negative = 500 - false_positive
        false_negative = 500 - true_positive
        conditional.append({'method': row['method'], 'accuracy': score, 'TP_AI': true_positive,
                            'TN_real': true_negative, 'FP_real_as_AI': false_positive,
                            'FN_AI_as_real': false_negative, 'real_recall': true_negative / 500,
                            'AI_recall': true_positive / 500, 'AI_precision': true_positive / ai_count,
                            'assumption': 'all1000_scored_exactly500real500AI_and_exact_scores'})
    save_json(OUTPUT / 'competition_feedback.json', {
        'date_Asia_Shanghai': '2026-11-27',
        'source': 'User-provided screenshot; no independent online fetch',
        'screenshot': 'C:/Users/LZX/AppData/Local/Temp/codex-clipboard-af15a7e9-902e-4733-9b44-81f94a6fcda2.png',
        'records': feedback, 'best_reported': {'method': 'GJ', 'epoch': 35, 'accuracy': 0.744},
        'previous_best': 0.669, 'remaining_daily_submissions_user_reported': 1,
        'filename_and_local_hash_crosschecked': True,
        'not_inferred': ['other teams methods', 'individual test labels', 'independent generalization guarantee'],
    })
    write_csv(OUTPUT / 'reported_scores.csv', feedback)
    write_csv(OUTPUT / 'conditional_class_metrics.csv', conditional)
    run = ROOT / 'runs/NX3R1_GJ_nprGN32_native512_J0_micro8_s17'
    records = {row['epoch']: row for row in
               [json.loads(line) for line in (run / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()]}
    comparison = []
    for epoch in (20, 22, 25, 34, 35):
        row = records[epoch]
        comparison.append({'epoch': epoch, 'train_accuracy': row['train_accuracy'],
                           'dev_accuracy': row['dev']['accuracy'], 'dev_bce': row['dev']['bce'],
                           'boundary_bce': sum(row['conditions'][name]['bce'] for name in
                                              ('JPEG85', 'resize_075_then_JPEG85_then_restore')) / 2,
                           'competition_accuracy': 0.744 if epoch == 35 else ''})
    write_csv(OUTPUT / 'GJ_checkpoint_comparison.csv', comparison)
    predictions_base = ROOT / 'research/next_round_v3_20261126/delivery/GJ/all_epochs'
    chosen = predictions_base / 'epoch034/test_predictions.csv'
    reference = predictions_base / 'epoch035/test_predictions.csv'
    chosen_rows, old_rows = read_csv(chosen), read_csv(reference)
    chosen_receipt = json.loads(chosen.with_name('verification.json').read_text(encoding='utf-8'))
    if sha256(chosen) != chosen_receipt['predictions_sha256']:
        raise ValueError('Chosen predictions changed')
    manifest = read_csv(ROOT / 'research/next_round_v3_20261126/checkpoint_manifest_GJ.csv')
    identity = next(row for row in manifest if int(row['epoch']) == 34)
    if sha256(ROOT / identity['path']) != identity['sha256']:
        raise ValueError('Chosen checkpoint changed')
    template = read_csv(ROOT / 'data/versions/ai_detection_20261125/sample_submission.csv')
    expected_ids = [row['image_id'] for row in template]
    if len(chosen_rows) != 1000 or [row['image_id'] for row in chosen_rows] != expected_ids:
        raise ValueError('Chosen prediction IDs differ')
    if [row['image_id'] for row in old_rows] != expected_ids:
        raise ValueError('Reference prediction IDs differ')
    labels = [int(float(row['logit']) >= 0) for row in chosen_rows]
    if labels != [int(row['prediction']) for row in chosen_rows]:
        raise ValueError('Threshold mismatch')
    target = OUTPUT / 'submission_GJ_exploratory_epoch034_s17.csv'
    write_csv(target, [{'image_id': row['image_id'], 'label': label} for row, label in zip(chosen_rows, labels)])
    exported = read_csv(target)
    if [(row['image_id'], int(row['label'])) for row in exported] != list(zip(expected_ids, labels)):
        raise ValueError('Exported predictions differ')
    flips = sum(int(before['prediction']) != after for before, after in zip(old_rows, labels))
    freeze = {'model': 'GJ', 'epoch': 34, 'checkpoint': identity['path'], 'checkpoint_sha256': identity['sha256'],
              'selection': 'exploratory follow-up after four new competition results; not original primary selection',
              'reason': 'winner-family; native devBCE minimum; both native and two-boundary devBCE lower than epoch35',
              'predicted_real': 1000 - sum(labels), 'predicted_AI': sum(labels),
              'test_decisions_different_from_epoch35': flips, 'threshold': 0.5,
              'submission': str(target.relative_to(ROOT)), 'submission_sha256': sha256(target),
              'new_training_updates': 0, 'new_inference_passes': 0,
              'threshold_or_fusion_search': False, 'automatic_upload': False,
              'competition_accuracy': None, 'guaranteed_improvement': False}
    save_json(OUTPUT / 'last_candidate_freeze.json', freeze)
    write_csv(OUTPUT / 'last_candidate.csv', [freeze])
    lines = ['# 新比赛反馈与最后一次提交建议', '',
             '用户于2026-11-27提供截图：GJ35=0.744、FR10=0.739、LJ20=0.731、J030=0.699。'
             '名称与本地冻结提交及SHA256已核对，没有重新在线读取分数。今日剩余一次提交为用户报告。', '',
             '## 已有实际进展', '',
             '| 模型 | 比赛Accuracy | 相对旧最好0.669 |', '|---|---:|---:|']
    for row in sorted(feedback, key=lambda row: row['accuracy'], reverse=True):
        lines.append(f'| {row["method"]}{row["epoch"]} | {row["accuracy"]:.3f} | '
                     f'+{row["gain_vs_previous_best_percentage_points"]:.1f}个百分点 |')
    lines += ['', 'GJ35和FR10仅差5张净正确数（假设1000全量计分），不能据此认定GN必然优于Ferret。'
              'J030与GJ35、LJ20选点不同；FR优化器和结构也不同，这些是完整方案成绩，不能把差值全归给一个模块。', '',
              '若全1000张计分且真假各500，GJ35真实召回90.4%、AI召回58.4%；'
              'FR10为81.0%/66.8%，LJ20为78.6%/67.6%，J030为83.2%/56.6%。'
              'GJ更少误报，FR/LJ识别更多AI，存在证据取舍。该推导是总体指标，不识别逐图标签。'
              '公开子集或显示舍入会限制精确推导。', '',
              'GJ35对比旧H31：条件推导下，AI正确数237→292，真实正确数432→452，'
              '不是只把分布拉向均衡而换取分数。GJ35的660/340仍得分最高，也说明500/500不是优化目标。', '',
              '原图开发与测试的差距仍大：GJ约22.3个百分点、FR约19.9个百分点；'
              '不能据新高分宣称训练／测试差异已解决。', '',
              '## 最后一次：GJ34', '',
              '| 指标 | 已提交GJ35 | 建议GJ34 |', '|---|---:|---:|',
              f'| 原图开发准确率 | {records[35]["dev"]["accuracy"]:.2%} | {records[34]["dev"]["accuracy"]:.2%} |',
              f'| 原图开发BCE | {records[35]["dev"]["bce"]:.4f} | {records[34]["dev"]["bce"]:.4f} |',
              f'| 两边界平均BCE | {comparison[-1]["boundary_bce"]:.4f} | {comparison[-2]["boundary_bce"]:.4f} |',
              '| 预测真实/AI | 660/340 | 649/351 |', '',
              '34轮是已经存在的全程原图验证BCE最低点，不根据测试数量搜索阈值。'
              '此前先测35轮，是为了用完整处理面板覆盖不同机制；四个不同系统都有反馈后，'
              '最后一次转为在已表现最强的GN方案里检验选点。这是后验探索，旧选点记录不覆盖。', '',
              '34与35仅49张判断不同，开发集上纠正7张、引入5张错误。'
              '这支持把它作为有限额度下的候选，但没有证据保证这些测试改判正确。'
              '不承诺超过0.744，更不把开发改善线性换算为比赛分数。', '',
              '不优先GN20：虽然508/492更平衡，开发BCE0.1694和边界BCE0.4606都差于GN34，'
              '相对GN35在开发集纠正16张却引入54张错误。若以完善早停机制实验为目标仍有价值，'
              '当前最后一次优先检验更有本地依据的GN34。', '',
              '不临时加入融合或阈值调整：没有匹配对照验证它们，不能因已有模型分歧就保证互补收益。', '',
              f'提交文件：[GJ34]({target.as_posix()}:1)。1000唯一ID、官方模板顺序、0.5阈值、权重及预测哈希已核验。'
              '只导出现有预测，未训练或推理新模型，未自动提交。']
    (OUTPUT / '反馈分析与最后一次提交建议.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({'passed': True, 'reported_best': 0.744, 'last_candidate': 'GJ34',
                      'real': 1000 - sum(labels), 'AI': sum(labels), 'changed_vs_GJ35': flips,
                      'new_training_or_inference': False, 'automatic_upload': False}))


if __name__ == '__main__':
    main()

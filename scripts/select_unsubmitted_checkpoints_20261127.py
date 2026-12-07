import csv
import hashlib
import itertools
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'research/submission_selection_20261127'
SELECTION = (
    ('GJ', 35, 'first', 'research/next_round_v3_20261126/delivery/GJ/all_epochs/epoch035',
     'runs/NX3R1_GJ_nprGN32_native512_J0_micro8_s17',
     'research/next_round_v3_20261126/delivery/GJ/distribution_GJ.csv'),
    ('FR', 10, 'second', 'research/architecture_methods_v1_20261126/delivery/FR/primary',
     'runs/AM1R1_FR_ferretnet_S_median3_native512_J0_s17',
     'research/architecture_methods_v1_20261126/test_distribution_all_epochs/distribution_FR.csv'),
    ('LJ', 20, 'third', 'research/next_round_v3_20261126/delivery/LJ/fixed020',
     'runs/NX3_LJ_nprBN_native512_J0_earlyLR_s17',
     'research/next_round_v3_20261126/delivery/LJ/distribution_LJ.csv'),
    ('J0', 30, 'unsubmitted_reference', 'research/processing_bridge_v2_20261126/delivery/J0/primary',
     'runs/J0_full512_JPEG_only_s17',
     'research/processing_bridge_v2_20261126/test_distribution_saved_epochs/distribution_J0.csv'),
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    contract = {
        'date_Asia_Shanghai': '2026-11-27', 'scope': 'user_requested_exploratory_checkpoint_selection',
        'primary_order': ['GJ35', 'FR10', 'LJ20'], 'additional_reference': 'J030',
        'selection_uses': ['existing training/development curves', 'processing diagnostics',
                           'unlabeled test count ceilings and decision differences'],
        'exploratory_reselection': True, 'original_registered_selections_unchanged': True,
        'test_ratio_target_or_threshold_search': False, 'threshold': 0.5,
        'new_training_or_inference': False, 'automatic_upload': False,
        'scores': 'not present in current local feedback records; user may have newer submissions',
        'bounds_assumption': 'All1000 scored by Accuracy; exactly500 real and500 AI. '
                             'All-real0.5 alone establishes balance only on scored examples.',
    }
    output_contract = OUTPUT / 'contract.json'
    if output_contract.exists() and load_json(output_contract) != contract:
        raise ValueError('Selection contract changed')
    output_contract.write_text(json.dumps(contract, ensure_ascii=False, indent=2), encoding='utf-8')
    template = read_csv(ROOT / 'data/versions/ai_detection_20261125/sample_submission.csv')
    template_ids = [row['image_id'] for row in template]
    selected, predictions = [], {}
    for method, epoch, priority, prediction_directory, run, distribution_path in SELECTION:
        directory = ROOT / prediction_directory
        receipt = load_json(directory / 'verification.json')
        prediction_path = directory / 'test_predictions.csv'
        rows = read_csv(prediction_path)
        if len(rows) != 1000 or [row['image_id'] for row in rows] != template_ids:
            raise ValueError('Wrong test IDs or count')
        labels = [int(row['prediction']) for row in rows]
        if any(label != int(float(row['logit']) >= 0) for label, row in zip(labels, rows)):
            raise ValueError('Threshold changed')
        if method == 'GJ':
            manifest = read_csv(ROOT / 'research/next_round_v3_20261126/checkpoint_manifest_GJ.csv')
            entry = next(row for row in manifest if int(row['epoch']) == epoch)
            checkpoint = ROOT / entry['path']
            expected = entry['sha256']
            if sha256(prediction_path) != receipt['predictions_sha256']:
                raise ValueError('Saved GJ predictions changed')
            submission = OUTPUT / 'submission_GJ_exploratory_epoch035_s17.csv'
            write_csv(submission, [{'image_id': row['image_id'], 'label': label} for row, label in zip(rows, labels)])
        else:
            checkpoint = ROOT / receipt['checkpoint']
            expected = receipt['checkpoint_sha256']
            submission = ROOT / receipt['submission']
            if sha256(submission) != receipt['submission_sha256']:
                raise ValueError('Existing submission changed')
        if sha256(checkpoint) != expected:
            raise ValueError('Checkpoint changed')
        exported = read_csv(submission)
        if list(exported[0]) != ['image_id', 'label'] or len(exported) != 1000:
            raise ValueError('Wrong submission format')
        if [(row['image_id'], int(row['label'])) for row in exported] != list(zip(template_ids, labels)):
            raise ValueError('Submission differs from saved predictions')
        saved_distribution = read_csv(ROOT / distribution_path)
        distribution = next(row for row in saved_distribution if int(row['epoch']) == epoch)
        ai_count = sum(labels)
        if ai_count != int(distribution['predicted_AI']):
            raise ValueError('Distribution recount differs')
        records = [json.loads(line) for line in (ROOT / run / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()]
        record = next(row for row in records if row['epoch'] == epoch)
        boundary_bce = sum(record['conditions'][name]['bce'] for name in
                           ('JPEG85', 'resize_075_then_JPEG85_then_restore')) / 2
        selected.append({'method': method, 'epoch': epoch, 'priority': priority,
                         'train_accuracy': record['train_accuracy'], 'dev_accuracy': record['dev']['accuracy'],
                         'dev_bce': record['dev']['bce'], 'boundary_bce': boundary_bce,
                         'predicted_real': 1000 - ai_count, 'predicted_AI': ai_count,
                         'conditional_max_accuracy': 1 - abs(ai_count - 500) / 1000,
                         'competition_accuracy': '', 'selection': 'exploratory_batch; original protocol retained',
                         'checkpoint': str(checkpoint.relative_to(ROOT)), 'checkpoint_sha256': expected,
                         'submission': str(submission.relative_to(ROOT)), 'submission_sha256': sha256(submission)})
        predictions[f'{method}{epoch}'] = labels
    write_csv(OUTPUT / 'selected_candidates.csv', selected)
    disagreements = [{'first': first, 'second': second,
                      'different_decisions': sum(before != after for before, after in zip(predictions[first], predictions[second]))}
                     for first, second in itertools.combinations(predictions, 2)]
    write_csv(OUTPUT / 'candidate_disagreements.csv', disagreements)
    bounds = []
    for real in (500, 600, 650, 700, 750, 800, 831, 850, 900):
        ai = 1000 - real
        maximum = 1 - abs(real - 500) / 1000
        needed_tp = (700 - 500 + ai) / 2
        bounds.append({'predicted_real': real, 'predicted_AI': ai, 'conditional_max_accuracy': maximum,
                       'AI_precision_needed_for_70percent_continuous': needed_tp / ai if maximum >= 0.7 else '',
                       'actual_accuracy_known': False})
    write_csv(OUTPUT / 'conditional_count_bounds.csv', bounds)
    lines = ['# 未反馈模型的探索性提交选择', '',
             '2026-11-27。根据用户要求，结合已有曲线、处理诊断与无标签测试分布选下一批提交，'
             '不重训、不新增推理、不改变0.5阈值。新批次属于事后探索性选择，不覆盖原来预登记的主候选。', '',
             '## 分布判断', '',
             '若全部1000张参与Accuracy计分且真假恰好各500，预测真实为r张时，'
             'Accuracy上限为1−|r−500|/1000。真实600/AI400最高90%，700/300最高80%，750/250最高75%，'
             '800/200最高70%，831/169最高66.9%。因此“偏向真实会压低可达上限”成立，但600+/300+不是数学硬界线。', '',
             '同样条件下，真实700/AI300要达到70%，至少250张AI预测正确，即AI预测精度83.3%；'
             '真实750/AI250则需要225张正确，即90%。所以过多真实预测会要求少量AI预测极准，'
             '从当前反复漏检的历史看是不利风险，但不能仅凭数量估计实际分数。'
             '500/500随机预测的期望仍为50%，平衡不等于判别正确。', '',
             '全真实0.5直接反映的是参与计分样本的类别占比；若存在公开子集或显示舍入，'
             '以上完整1000张的精确上限不能直接套到公开榜。该条件与之前证据记录保持一致。', '',
             '## 本批选择', '',
             '| 顺序 | 模型 | 轮次 | 开发准确率 | 开发BCE | 边界BCE | 真实/AI | 条件理论上限 |',
             '|---|---|---:|---:|---:|---:|---|---:|']
    for row in selected:
        lines.append(f'| {row["priority"]} | {row["method"]} | {row["epoch"]} | {row["dev_accuracy"]:.2%} | '
                     f'{row["dev_bce"]:.4f} | {row["boundary_bce"]:.4f} | '
                     f'{row["predicted_real"]}/{row["predicted_AI"]} | {row["conditional_max_accuracy"]:.1%} |')
    lines += ['', '### GJ35先测', '',
              '第31轮降低学习率后，训练与原图验证曲线仍相对贴合。35轮开发BCE0.0992，优于20轮0.1694；'
              '边界BCE0.2943也优于20轮0.4606，并与原主候选25轮0.2939几乎相同。'
              '它还是有完整处理面板的既登记时点，故选35而不是凭649/351挑最低原图BCE的34轮。'
              '第34→35轮49张改判、排序相关0.983，但下一轮仍有107张改判，不能称稳定问题已解决。'
              '660/340提供更高可达上限，只是风险信息，不是预计得分。', '',
              '### FR10第二', '',
              '保留原先冻结的边界主候选，既检验不同于NPR的专用邻域方法，又避免只测三个NPR变体。'
              '10轮边界BCE0.4362优于20轮0.9498；20轮原图虽然高，但处理诊断更差且782/218使上限仅71.8%。'
              '相邻轮仍剧烈变化，选择10不表示整条FR训练轨迹稳定；不因15轮517/483更平衡而改选15。', '',
              '### LJ20第三', '',
              '这是事前固定20轮的对照，曲线已进入较高拟合阶段，开发95.17%，555/445。'
              '其边界BCE不及原主候选25轮，但25轮756/244要上70%需预测AI精度约91%。'
              '两者都仍可能有效，本批预算先覆盖20轮，不同时提交相邻轮进行排行榜搜索。'
              '第19→20轮仍255张改判，不能只因分布较平衡就声称稳定或最优。', '',
              '### J0第30轮是未反馈的关键参照', '',
              '仓库仍没有J0的实际比赛反馈。它是原JPEG-only主候选，633/367、边界BCE0.3247。'
              '如果提交配额只有三次，应先用J030替换本批第三项LJ20：GJ35→FR10→J030；'
              'LJ20放到下一批。这样保留归一化比较的比赛参照，不只测新配方。', '',
              '## 暂不占用配额', '',
              '- SJ1/SJ20几乎单类输出且压缩区分失败，不用原图高分推动提交。',
              '- MR15预测888真实/112AI，条件上限61.2%，不可能超过66.9%；'
              'MR18原图BCE最低但878/122，上限62.2%。',
              '- MR20上限72.8%，仍未被数学排除，但局部诊断与过拟合轨迹使其优先级低。'
              '不因MR10/11/13输出更多AI就跳过曲线与完整处理诊断，从40轮中挑出一个平衡点。',
              '- GJ20不是因为508/492就首选；GJ25、LJ25原主候选保留，之后需要时再做对应选点对照。', '',
              'GJ35与FR10、LJ20分别有223、207张判断不同。这提供不同系统的比较价值，'
              '不证明错误互补，也不据此自动融合。', '',
              '## 提交文件', '']
    for row in selected:
        path = ROOT / row['submission']
        lines.append(f'- {row["method"]} 第{row["epoch"]}轮：[{path.name}]({path.as_posix()}:1)')
    lines += ['', '上述四份文件均通过官方模板顺序、1000唯一ID、0.5阈值、检查点与提交SHA256核对。'
              '按当前本地记录，它们没有真实比赛成绩；若已在线下提交，以用户新反馈更新。'
              '只用真实成绩判断是否超过0.669，不承诺达到0.7。']
    (OUTPUT / '选择说明与提交文件.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    receipt = {'passed': True, 'candidates': len(selected), 'new_csv_exports': 1,
               'new_inference_passes': 0, 'new_training_updates': 0, 'threshold_changed': False,
               'original_registered_candidates_preserved': True, 'exploratory_reselection_disclosed': True,
               'known_competition_scores': False,
               'source_script_sha256': sha256(Path(__file__))}
    (OUTPUT / 'verification.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()

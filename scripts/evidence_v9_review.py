import hashlib
from pathlib import Path

import torch

import evidence_v9_common as common
from evidence_v9_heads import Reference


ROOT, STATE = common.ROOT, common.STATE


def fingerprint(path, template):
    rows = common.read_rows(path)
    common.require(len(rows) == 1000 and list(rows[0]) == ['image_id', 'label'], 'Delivery CSV shape differs')
    common.require([row['image_id'] for row in rows] == template and all(row['label'] in ('0', '1') for row in rows), 'Delivery CSV ID/order/label differs')
    return hashlib.sha256(bytes(int(row['label']) for row in rows)).hexdigest()


def main():
    common.require(common.load(STATE / 'completion.json')['completed'], 'Main V9 execution incomplete')
    template = [row['image_id'] for row in common.read_rows(common.DATA / 'sample_submission.csv')]
    known = {
        'S784': ('research/competition_feedback_20261129/B0_40_FR18_equal_probability/submission_B0_raw040_FR018_equal_probability_s17.csv', .784),
        'S776': ('research/optimization_v4_20261127/F0/submission_F0_GJ34_FR18_equal_probability.csv', .776),
        'B0_raw40': ('research/training_pool_v7_20261128/primary_pairs/B0/submission_P68_B0_raw_block040_s17.csv', .766),
    }
    known_hashes = {fingerprint(ROOT / path, template): {'name': name, 'reported_accuracy': score} for name, (path, score) in known.items()}
    rows, seen = [], {}
    for folder in ('existing', 'operator/delivery', 'delivery'):
        for path in sorted((STATE / folder).rglob('submission_*.csv')):
            decision_hash = fingerprint(path, template)
            known_record = known_hashes.get(decision_hash, {})
            rows.append({'submission': str(path.relative_to(ROOT)), 'file_sha256': common.digest(path),
                         'decision_sha256': decision_hash, 'predicted_AI': sum(int(row['label']) for row in common.read_rows(path)),
                         'same_decisions_as_prior_file': seen.get(decision_hash),
                         'known_tested_system_same_decisions': known_record.get('name'),
                         'known_reported_accuracy': known_record.get('reported_accuracy'),
                         'automatic_upload': False})
            seen.setdefault(decision_hash, str(path.relative_to(ROOT)))
    common.table(STATE / 'all_submission_files.csv', rows)
    reference = Reference()
    saved = torch.load(STATE / 'conditional_reference/reference_step2000.pt', weights_only=False)
    reference.load_state_dict(saved['model'], strict=True)
    linear = [(layer.in_features, layer.out_features) for layer in reference.modules() if isinstance(layer, torch.nn.Linear)]
    common.require(linear == [(8, 32), (32, 32)] and saved['step'] == 2000, 'Final reference architecture or step differs')
    diagnoses = []
    phase = [row for row in common.read_rows(STATE / 'diagnostics/phase/summary.csv') if row['role'] == 'dev']
    diagnoses.append('NPR固定参考相位的控制结果：同一508×508内容区域、无插值/补边，开发准确率随四相位分别为' + '、'.join(f"{float(row['accuracy']):.2%}" for row in phase) + '。说明后端强依赖训练时的参考构造；尚未证明它是测试落差的原因，也不直接支持四相位平均推理。')
    diagnoses.append('LMR68原图开发继续提高，末步普通98.50%、EMA98.33%，测试AI预测226/196；这说明更好的来源内拟合未消除输出偏移。无测试标签，不能把输出比例等同于错误率。')
    diagnoses.append('固定400更新普通权重：H3最差处理条件BA91.83%，H2为89.42%，原图准确率同为97.42%；H3原图BCE更高。支持处理响应在开发干预上的取舍，不证明比赛提高。')
    diagnoses.append('H4相对H3及打乱内容H5没有一致非支配优势；K1也没有一致优于K0/打乱K2/不除sigma的K3。本轮不足以支持正确内容对应或条件不确定性为主要收益来源。')
    diagnoses.append('简单校准H1使原图开发BCE0.07551→0.07441、准确率97.33%→97.50%，改善较小。H2降低BCE更多但也更偏真实；须通过冻结候选的比赛比较判定。')
    all_heads = common.load(STATE / 'delivery/head_summary.json')
    source = min([row for row in all_heads if row['family'] == 'H2' and row['system'] == 'GJ34_FR18_source'], key=lambda row: row['bce'])
    target = next(row for row in all_heads if row['family'] == source['family'] and row['kind'] == source['kind'] and row['step'] == source['step'] and row['system'] == 'B0_FR18_frozen_transfer')
    diagnoses.append(f"H2门控冻结迁移后，B0+FR18原图开发BCE为{target['bce']:.5f}、准确率{target['accuracy']:.2%}、预测AI{target['predicted_AI']}；迁移改变专家分数分布，不能假设源系统收益必然保留。")
    lines = ['# V9执行复核与下一次提交用途', '', '本轮主执行完成；已报最好仍0.784。总耗时约85分钟，完整检测器训练约57分钟。计划原估5—9小时过于保守；实际复用缓存的小头仅需CPU短时训练，没有补足无必要训练量。', '', '## 本轮能支持的判断', '']
    lines.extend(f'{index + 1}. {message}' for index, message in enumerate(diagnoses))
    lines.extend(['', '## 后续文件的用途', '',
                  '|用途|文件|理由与风险|', '|---|---|---|',
                  '|已验证系统中的EMA比较|existing/P1/submission_V9_P1_s17.csv|固定B0 EMA40替换普通40；开发有取舍，未知比赛效果|',
                  '|不同残差、相同NPR后端对照|existing/P2/submission_V9_P2_s17.csv|与S784比较异构专家价值；无需新训练|',
                  '|简单校准参照|delivery/H1/raw_step400/submission_V9_H1_raw_step400_GJ34_FR18_source_s17.csv|只有5参数，判断校准能解释多少|',
                  '|仅分数非线性融合|delivery/H2/raw_step400/submission_V9_H2_raw_step400_GJ34_FR18_source_s17.csv|同原图两专家，源开发BCE下降|',
                  '|受控响应观察|delivery/H3/raw_step400/submission_V9_H3_raw_step400_GJ34_FR18_source_s17.csv|与H2比较六次前向能否改善真实比赛|',
                  '|目标系统冻结迁移|delivery/H2/raw_step400/submission_V9_H2_raw_step400_B0_FR18_frozen_transfer_s17.csv|不拟合B0训练内错误；迁移可能退化|', '',
                  '这些是不同问题的代表，不要求全部提交。优先覆盖尚缺的机制比较，禁止相邻轮次和系数搜索。H0与旧0.776文件判断完全一致；所有重复提交判断由all_submission_files.csv标记，避免浪费配额。', '',
                  'LMR早期/末步、普通/EMA和固定B0融合均已保留，因当前输出偏移较重不默认列为冲分首位。所有CSV阈值0.5，未上传。', '',
                  '## 完整性', '',
                  '- 原始代码、权重、负结果及两次实现修复记录保留。',
                  '- 完整检测器独立回放、80状态身份和CSV重算通过；6800图全部用于训练，无dev/test进入梯度或BN。',
                  '- 条件参考最终严格8→32→32，仅用2800真实图；四分类头监督与参考fit隔离。',
                  '- 旧专家缺逐图曝光归档，训练成员证据来自已冻结manifest和原训练源码过滤；该证据范围已披露。',
                  '- 原dev与原audit已经多次接触；本轮不提供独立未知生成器泛化证明。',
                  '- 可靠主题标签不可用，仅报告历史尺寸/导出代理组和训练内定义的纹理分组。',
                  '- 预测图表、逐时点表和提交索引全部保留。'])
    (STATE / 'review_and_submission_guide.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    common.save(STATE / 'final_integrity_review.json', {'passed': True, 'submission_files_verified': len(rows),
                'unique_decision_vectors': len(seen), 'known_tested_duplicates': sum(bool(row['known_tested_system_same_decisions']) for row in rows),
                'final_reference_linear_dimensions': linear, 'reference_fixed_step': saved['step'],
                'source_sha256': common.digest(Path(__file__)), 'competition_score_for_new_candidates': None,
                'user_facing_guide': str((STATE / 'review_and_submission_guide.md').relative_to(ROOT))})
    print({'passed': True, 'submission_files': len(rows), 'unique_decision_vectors': len(seen), 'guide': 'review_and_submission_guide.md'})


if __name__ == '__main__':
    main()

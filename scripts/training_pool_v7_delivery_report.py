import csv
import hashlib
import json
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/training_pool_v7_20261128'
VARIANTS = ('B0', 'M1', 'F1', 'R0', 'R1', 'M2', 'M2D', 'R2')


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def save_rows(path, rows):
    if rows:
        with path.open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def error_set(variant, kind, block):
    rows = read_rows(ROOT / f'runs/P68_{variant}_s17/dev/{kind}/epoch{block:03d}.csv')
    labels = {row['image_id']: row['label'] for row in rows}
    if len(labels) != 1200:
        raise ValueError('Development identity count differs')
    errors = {row['image_id'] for row in rows if row['label'] != row['prediction']}
    return labels, errors


def main():
    primary, stability, overlap, completed = [], [], [], []
    for variant in VARIANTS:
        run = ROOT / f'runs/P68_{variant}_s17'
        if not (STATE / f'independent/{variant}/verification.json').exists():
            continue
        completed.append(variant)
        freeze = STATE / f'primary_pairs/{variant}/selection_freeze.json'
        if freeze.exists():
            report = json.loads(freeze.read_text(encoding='utf-8'))
            for candidate in report['candidates']:
                path = ROOT / candidate['submission']
                if hashlib.sha256(path.read_bytes()).hexdigest() != candidate['submission_sha256']:
                    raise ValueError('Frozen submission hash differs')
                primary.append(candidate)
        distribution = read_rows(run / 'test_epoch_distribution.csv')
        for kind in ('raw', 'ema'):
            late = [row for row in distribution if row['kind'] == kind and int(row['epoch']) >= 31]
            counts = [int(row['predicted_AI']) for row in late]
            flips = [float(row['adjacent_flips']) for row in late]
            movements = [float(row['adjacent_mean_abs_logit_change']) for row in late]
            stability.append({'variant': variant, 'kind': kind, 'evaluation_blocks': '31-40',
                              'AI_count_min': min(counts), 'AI_count_max': max(counts),
                              'adjacent_flips_median': statistics.median(flips),
                              'adjacent_flips_max': max(flips),
                              'adjacent_mean_absolute_logit_change_median': statistics.median(movements),
                              'test_accuracy': None})
            if variant != 'B0':
                for block in (10, 20, 34, 40):
                    labels, errors = error_set(variant, kind, block)
                    reference_labels, reference_errors = error_set('B0', kind, block)
                    if labels != reference_labels:
                        raise ValueError('Paired development labels differ')
                    overlap.append({'variant': variant, 'kind': kind, 'evaluation_block': block,
                                    'B0_errors': len(reference_errors), 'candidate_errors': len(errors),
                                    'common_errors': len(errors & reference_errors),
                                    'corrected_B0_errors': len(reference_errors - errors),
                                    'new_errors': len(errors - reference_errors)})
    save_rows(STATE / 'primary_submission_summary.csv', primary)
    save_rows(STATE / 'late_test_stability.csv', stability)
    save_rows(STATE / 'development_error_overlap.csv', overlap)
    lines = ['# P68 实施结果与主提交', '',
             '训练池6800张，原开发1200张ID保持不变；原audit1200已并入训练，不能再作留出评价。',
             '每模型7000次更新、224000次原图曝光。评价块每175次更新一次；40块约为32.94次数据曝光遍历，不是40个完整数据轮。',
             '普通和EMA来自同一次训练，所有候选阈值固定0.5。下表仅列独立核验后、比赛反馈前冻结的主提交。', '',
             '| 模型 | 权重/评价块 | 开发Acc | 开发BCE | 处理BCE | 测试真实/AI | 提交 |',
             '|---|---|---:|---:|---:|---|---|']
    for row in primary:
        boundary = '-' if row['boundary_bce'] is None else f'{row["boundary_bce"]:.4f}'
        lines.append(f'| {row["variant"]} | {row["kind"]}/{row["evaluation_block"]} | '
                     f'{row["accuracy"]:.2%} | {row["bce"]:.4f} | {boundary} | '
                     f'{row["predicted_real"]}/{row["predicted_AI"]} | [CSV]({(ROOT / row["submission"]).as_posix()}) |')
    lines += ['', '## 测试输出的后期稳定性', '',
              '均为第31—40评价块的实际测试逐图变化。数量跨度与改判数衡量稳定性，不表示准确率；稳定但错误的模型同样可能得到较低比赛分数。', '',
              '| 模型 | 权重 | 预测AI最少/最多 | 相邻改判中位数/最多 |', '|---|---|---:|---:|']
    for row in stability:
        lines.append(f'| {row["variant"]} | {row["kind"]} | {row["AI_count_min"]}/{row["AI_count_max"]} | '
                     f'{row["adjacent_flips_median"]:g}/{row["adjacent_flips_max"]:g} |')
    lines += ['', '## 核验与证据边界', '']
    for variant in completed:
        coverage = STATE / f'actual_coverage_{variant}.json'
        if coverage.exists():
            actual = json.loads(coverage.read_text(encoding='utf-8'))
            lines.append(f'- {variant}：80份普通/EMA检查点及预测核验通过；实际训练'
                         f'{actual["unique_originals_trained"]}张，新增原audit'
                         f'{actual["new_audit_originals_trained"]}张全部参与；开发/测试进入训练为0。')
        else:
            lines.append(f'- {variant}：80份状态及预测核验通过；完整曝光复核待队列结束后运行。')
    lines += ['', '开发集已反复使用，仅作开发诊断。处理BCE也是开发代理指标，不是测试准确率。',
              '尚未收到本轮新比赛成绩，历史最好F0=0.776保持不变。无自动提交、阈值拟合、测试训练或全8000重训。',
              '各模型完整曲线位于figures/；逐块测试分布位于test_distribution_all_models.csv；'
              '源合同、曝光、回放与提交哈希均保留。',
              '旧的“结果与提交索引.md”和selected_candidates.csv列的是自动预选；本文件与primary_pairs/列的是审查后主提交。']
    (STATE / '完成结果与提交.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    if len(completed) == 7:
        contract = json.loads((STATE / 'contract.json').read_text(encoding='utf-8'))
        for name, expected in contract['source_hashes'].items():
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
                raise ValueError('Frozen training source differs')
        for variant in completed:
            actual = json.loads((STATE / f'actual_coverage_{variant}.json').read_text(encoding='utf-8'))
            if not actual['passed'] or actual['unique_originals_trained'] != 6800 or actual['new_audit_originals_trained'] != 1200:
                raise ValueError('Final original coverage differs')
        receipt = {'passed': True, 'completed_variants': completed, 'formal_training_updates': 49000,
                   'original_exposures': 1568000, 'independently_verified_checkpoints': 560,
                   'frozen_primary_submissions': len(primary), 'training_sources_unchanged': True,
                   'all_new_1200_used_in_each_model': True, 'dev_test_images_trained': 0,
                   'automatic_upload': False, 'competition_accuracy': None,
                   'analysis_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        (STATE / 'completion_verification.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(json.dumps({'completed': completed, 'frozen_primary_files': len(primary),
                      'new_training_updates': 0, 'new_inference': 0}, ensure_ascii=False))


if __name__ == '__main__':
    main()

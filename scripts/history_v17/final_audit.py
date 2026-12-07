from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import numpy as np
from scipy.stats import spearmanr
import torch

from history_v17 import common as shared


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def score_rows(path, members):
    values = shared.numeric(read(path))
    require(len(values) == len(members), 'Prediction row count differs: ' + str(path))
    require([row['image_id'] for row in values] == [row['image_id'] for row in members], 'Prediction ID order differs')
    require(all(row['label'] == int(member['label']) for row, member in zip(values, members)), 'Prediction labels differ')
    require(all(math.isfinite(row['logit']) and abs(row['probability'] - float(__import__('scipy').special.expit(row['logit']))) < 1e-12 for row in values), 'Nonfinite/inconsistent score')
    return values


def stability(name):
    folder = shared.STATE / 'test_distributions' / name
    records = sorted(read(folder / 'summary.csv'), key=lambda row: int(row['block']))
    adjacent = [row for row in records if row.get('block_gap') == '1']
    return {'name': name, 'states': len(records), 'adjacent_comparisons': len(adjacent),
            'min_predicted_AI': min(int(row['predicted_AI']) for row in records),
            'max_predicted_AI': max(int(row['predicted_AI']) for row in records),
            'mean_adjacent_flips': float(np.mean([float(row['flips']) for row in adjacent])) if adjacent else None,
            'max_adjacent_flips': max(int(row['flips']) for row in adjacent) if adjacent else None,
            'median_adjacent_rank_correlation': float(np.median([float(row['rank_spearman']) for row in adjacent])) if adjacent else None,
            'test_correctness_unknown': True}


def seed_pair():
    summaries = []
    reference = shared.ROOT / 'runs/V16_F_S_s17'
    candidates = [('s17', shared.run_path('R0_s17'), reference), ('s29', shared.run_path('R0_s29'), shared.run_path('M_s29'))]
    for seed, candidate, parent in candidates:
        for block in (35, 40):
            row = {'seed': seed, 'block': block}
            for group, filename, conditions in (
                ('native', f'select/raw/block{block:03d}.csv', ('A_raw',)),
                ('pressure', f'processing/raw/block{block:03d}.csv', shared.PRESSURE),
                ('wide', f'history_panel/raw/block{block:03d}.csv', shared.NEW[:4]),
                ('geometry', f'history_panel/raw/block{block:03d}.csv', shared.NEW[4:])):
                if seed == 's17' and group in ('wide', 'geometry'):
                    cache = shared.STATE / 'comparisons/REF_F_S' / f'block{block:03d}/select600' / ('+'.join(conditions) + '.csv')
                    second = shared.numeric(read(cache))
                else:
                    second = shared.numeric(read(parent / filename))
                first = shared.numeric(read(candidate / filename))
                changes = []
                for condition in conditions:
                    left = [value for value in first if value['condition'] == condition]
                    right = [value for value in second if value['condition'] == condition]
                    require([value['image_id'] for value in left] == [value['image_id'] for value in right], 'Seed comparison ID mismatch')
                    left_metrics, right_metrics = shared.metrics(left), shared.metrics(right)
                    changes.append({key: left_metrics[key] - right_metrics[key] for key in ('auc', 'balanced_accuracy', 'real_recall', 'AI_recall')})
                row.update({group + '_' + key + '_change': float(np.mean([change[key] for change in changes])) for key in changes[0]})
            summaries.append(row)
    shared.table(shared.STATE / 'replication/fixed_seed17_seed29.csv', summaries)
    means = {seed: {key: float(np.mean([row[key] for row in summaries if row['seed'] == seed]))
                    for key in summaries[0] if key not in ('seed', 'block')} for seed in ('s17', 's29')}
    output = {'fixed_blocks': [35, 40], 'states': summaries, 'seed_means': means,
              'only_two_seeds': True, 'development_diagnostic': True, 'used_for_test_selection': False,
              'pressure_role': 'select_panel256', 'other_roles': 'select600',
              'report_completion': 'Paired training finished before test freeze; comparison report resumed after review interruption without changing candidates'}
    shared.save(shared.STATE / 'replication/paired_seed29.json', output)
    return output


def training_audit():
    shared.verify()
    roles = {name: shared.role(name) for name in ('fit6800', 'fit5946', 'select600', 'dev1200', 'target627')}
    require(not {row['image_id'] for row in roles['fit6800']} & {row['image_id'] for row in roles['dev1200']}, 'Train/dev overlap')
    require(not {row['image_id'] for row in roles['fit5946']} & {row['image_id'] for row in roles['target627']}, 'Target leakage')
    results, fixed = [], []
    for result_path in sorted((shared.ROOT / 'runs').glob('V17_*/result.json')):
        folder = result_path.parent
        name = folder.name.removeprefix('V17_')
        config = shared.load(folder / 'config.json')
        history = shared.load(folder / 'history.json')
        require(config['EMA'] is False and len(history) == (10 if config['tail'] else 40), 'Weight type or trajectory length')
        require(not list(folder.glob('**/*ema*.pt')), 'Unexpected new EMA weight')
        role = roles[config['fit_role']]
        coverage = Counter()
        for record in history:
            block = record['block']
            require(record['global_step'] == block * 175, 'Update count mismatch')
            checkpoint = folder / f'checkpoints/raw/block{block:03d}.pt'
            require(shared.digest(checkpoint) == record['checkpoint_sha256'], 'Checkpoint hash changed')
            scores = score_rows(folder / f'select/raw/block{block:03d}.csv', roles['select600'])
            measured = shared.metrics(scores)
            require(all(abs(measured[key] - record['selection'][key]) < 1e-12 for key in measured if measured[key] is not None), 'Saved metric mismatch')
            with (folder / f'exposure/block{block:03d}.csv').open(encoding='utf-8-sig', newline='') as stream:
                count = 0
                for row in csv.DictReader(stream):
                    coverage[row['image_id']] += 1
                    count += 1
                require(count == 5600, 'Block exposures mismatch')
            if block in ((40, 50) if config['tail'] else (35, 40)):
                fixed.append({'name': name, 'block': block, **measured})
        require(set(coverage) == {row['image_id'] for row in role}, 'Incomplete/unexpected training ownership')
        require(sum(coverage.values()) == config['updates'] * 32, 'Exposure budget mismatch')
        for item in shared.load(shared.STATE / 'delivery' / name / 'selection_freeze.json')['candidates']:
            state = torch.load(folder / f"checkpoints/raw/block{item['block']:03d}.pt", map_location='cpu', weights_only=False)
            require(state['kind'] == 'raw' and state['config']['EMA'] is False, 'Candidate type mismatch')
            require(all(bool(torch.isfinite(value).all()) for value in state['model'].values() if value.is_floating_point()), 'Nonfinite model state')
        receipt = shared.load(shared.STATE / 'delivery' / name / 'replay.json')
        require(receipt['passed'] and all(row['error'] == 0 for row in receipt['states']), 'Replay failed')
        results.append({'name': name, 'updates': config['updates'], 'blocks': len(history), 'fit_images': len(role),
                        'exposures': sum(coverage.values()), 'minimum_exposures': min(coverage.values()), 'maximum_exposures': max(coverage.values()),
                        'all_checkpoints_and_raw_metrics_verified': True, 'all_candidates_replayed_exactly': True, 'EMA': False})
    require(sum(row['updates'] for row in results) <= 70000, 'Budget exceeded')
    for block in range(41, 51):
        left = read(shared.run_path('END_OLD_s17') / f'exposure/block{block:03d}.csv')
        right = read(shared.run_path('END_LOW_s17') / f'exposure/block{block:03d}.csv')
        require(left == right, 'Tail original/processing stream differs')
    for block in range(1, 41):
        first = read(shared.run_path('M_s29') / f'exposure/block{block:03d}.csv')
        second = read(shared.run_path('R0_s29') / f'exposure/block{block:03d}.csv')
        fields = ('image_id', 'label', 'global_step', 'condition', 'chain', 'kernel', 'flipped', 'data_cycle', 'data_position')
        require(all(all(left[field] == right[field] for field in fields) for left, right in zip(first, second)), 'Seed29 matched stream differs')
    fork_left = torch.load(shared.run_path('END_OLD_s17') / 'fork_full.pt', map_location='cpu', weights_only=False)
    fork_right = torch.load(shared.run_path('END_LOW_s17') / 'fork_full.pt', map_location='cpu', weights_only=False)
    require(all(torch.equal(value, fork_right['model'][key]) for key, value in fork_left['model'].items()), 'Tail fork weights differ')
    shared.table(shared.STATE / 'synthesis/fixed_checkpoint_metrics.csv', fixed)
    shared.table(shared.STATE / 'synthesis/training_identity_audit.csv', results)
    return results


def submission_audit():
    template = read(shared.old.base.bridge.current.DATA / 'sample_submission.csv')
    catalog = read(shared.STATE / 'submission_catalog.csv')
    require(len(catalog) <= 6, 'Too many final submissions')
    from evidence_v9_existing import location
    partner = {row['image_id']: row for row in shared.numeric(read(location('B0', 'test')))}
    checks = []
    for item in catalog:
        path = shared.ROOT / item['path']
        rows = read(path)
        require(list(rows[0]) == ['image_id', 'label'], 'Submission header mismatch')
        require(len(rows) == 1000 and [row['image_id'] for row in rows] == [row['image_id'] for row in template], 'Submission order mismatch')
        require(len({row['image_id'] for row in rows}) == 1000 and all(row['label'] in ('0', '1') for row in rows), 'Invalid submission label')
        scores = shared.numeric(read(shared.STATE / 'test_distributions' / item['name'] / f"block{int(item['block']):03d}.csv"))
        mapping = {row['image_id']: row for row in scores}
        for row in rows:
            score = mapping[row['image_id']]['probability']
            if item['system'] == 'B0_equal':
                score = .5 * (score + partner[row['image_id']]['probability'])
            require(int(score >= .5) == int(row['label']), 'Submission arithmetic mismatch')
        require(shared.digest(path) == item['sha256'], 'Submission hash mismatch')
        checks.append({'name': item['name'], 'block': int(item['block']), 'system': item['system'],
                       'rows': 1000, 'predicted_AI': sum(int(row['label']) for row in rows), 'sha256': item['sha256'], 'passed': True})
    shared.table(shared.STATE / 'synthesis/submission_independent_audit.csv', checks)
    return checks


def distribution_figure(distributions):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot
    columns = 3
    rows = math.ceil(len(distributions) / columns)
    with pyplot.rc_context({'font.size': 9, 'pdf.fonttype': 42}):
        figure, axes = pyplot.subplots(rows, columns, figsize=(12, 3 * rows), layout='constrained', squeeze=False)
        for axis, item in zip(axes.flat, distributions):
            records = read(shared.STATE / 'test_distributions' / item['name'] / 'summary.csv')
            points = {int(row['block']): int(row['predicted_AI']) for row in records}
            blocks = list(range(min(points), max(points) + 1))
            generated = np.array([points.get(block, np.nan) for block in blocks])
            axis.plot(blocks, generated, '-o', markersize=3, color='#0072B2', label='Predicted AI')
            axis.plot(blocks, 1000 - generated, '--s', markersize=3, color='#D55E00', label='Predicted real')
            axis.set(title=item['name'], xlabel='175-update block', ylabel='Images (test N=1000)', ylim=(0, 1000))
            axis.legend(fontsize=8)
        for axis in list(axes.flat)[len(distributions):]:
            axis.set_visible(False)
        figure.suptitle('V17 frozen test diagnostics; ordinary weights; gaps are unmeasured; no smoothing')
        destination = shared.STATE / 'figures/test_prediction_distributions'
        figure.savefig(destination.with_suffix('.png'), dpi=150)
        figure.savefig(destination.with_suffix('.pdf'))
        pyplot.close(figure)
    shared.save(shared.STATE / 'figures/test_distribution_provenance.json', {
        'source': 'synthesis/test_distribution_all.csv', 'source_sha256': shared.digest(shared.STATE / 'synthesis/test_distribution_all.csv'),
        'smoothing': False, 'missing_blocks': 'NaN gaps, never interpolated', 'labels_are_predictions_not_truth': True})


def report(training, seeds, submissions, distributions):
    lines = ['# V17独立收尾与实验结论', '', f'核验时间：{datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()}。', '',
             '已测最好仍为V16 Ferret-S40+B0普通40的0.791；本轮新文件比赛分数未知。', '',
             f'共完成{sum(row["updates"] == 7000 for row in training)}条7000步训练与{sum(row["updates"] == 1750 for row in training)}条1750步配对续训，合计{sum(row["updates"] for row in training)}次新增正式更新。', '',
             '## 1. 主要对照', '', '|配方|原图BA变化(pp)|压力AUC变化(pp)|宽尺度AUC变化(pp)|几何AUC变化(pp)|判断|', '|---|---:|---:|---:|---:|---|']
    for name in ('L0_s17', 'S0_s17', 'R0_s17', 'RS0_s17', 'C0_s17'):
        values = shared.load(shared.STATE / 'decisions' / (name + '_vs_REF_F_S.json'))
        verdict = '证据不足/有权衡' if values['has_signal'] else '舍弃本次轻处理替代方案'
        lines.append(f"|{name}|{values['native_BA']*100:+.2f}|{values['families']['pressure']['auc']*100:+.2f}|{values['families']['wide']['auc']*100:+.2f}|{values['families']['geometry']['auc']*100:+.2f}|{verdict}|")
    lines.extend(['', '变化为固定35/40块均值，全部是已反复使用的开发诊断。每项分条件与两类代价见decisions；几何面板并非真实生成器留出。', '',
                  'L0原图与M相近，但处理后AI召回明显下降。S0宽尺度排序改善，同时若干几何条件AI组召回退化。R0/C0/RS0在几何排序方面有收益，但真实误报增加；不能把正向AUC等同固定阈值准确率已改善。', '',
                  '## 2. 迁移与独立种子', ''])
    transferred = shared.load(shared.STATE / 'transfer/T_R0_s17/summary.json')
    lines.extend([f"T_R0对target627的原图及三处理，35/40共8个条件的平均AUC变化为{transferred['mean_AUC_change']*100:+.2f}pp，平均BA变化{transferred['mean_BA_change']*100:+.2f}pp。", '',
                  '这是历史尺寸代理留出的开发证据，仍有真实误报代价，不能视为比赛提高或未知生成器泛化的证明。', '',
                  '|种子|原图BA变化(pp)|压力AUC变化(pp)|宽尺度AUC变化(pp)|几何AUC变化(pp)|', '|---|---:|---:|---:|---:|'])
    for seed, row in seeds['seed_means'].items():
        lines.append(f"|{seed}|{row['native_balanced_accuracy_change']*100:+.2f}|{row['pressure_auc_change']*100:+.2f}|{row['wide_auc_change']*100:+.2f}|{row['geometry_auc_change']*100:+.2f}|")
    lines.extend(['', '两种子比较使用同种子R0−M固定点差值，压力使用256图，其余使用600图；全部ID配对。两个种子仍不足以估计可靠训练方差，方向相反的结果保留。', '',
                  '## 3. 普通权重收尾与测试稳定性', '', '低学习率收尾减少原图开发相邻改判，但R_mid末段BA下降约2.89pp、AI召回下降7.5pp，故没有继续把它叠到R0上；该组合继续线修订发生在新测试预测之前，详见repairs/tail_processing_gate_002。', '',
                  '|轨迹|诊断权重点数|预测AI最少/最多|平均相邻改判|最大相邻改判|', '|---|---:|---:|---:|---:|'])
    for row in distributions:
        lines.append(f"|{row['name']}|{row['states']}|{row['min_predicted_AI']}/{row['max_predicted_AI']}|{row['mean_adjacent_flips']:.2f}|{row['max_adjacent_flips']}|")
    lines.extend(['', '相邻统计只取块间隔为1的比较；低改判不能证明正确率更高。逐图分数、双向改判与排序相关已保存，禁止按测试预测数调阈值或融合。', '',
                  '## 4. 冻结交付', '', '|模型|块|系统|预测AI|格式/阈值/哈希核验|', '|---|---:|---|---:|---|'])
    for row in submissions:
        lines.append(f"|{row['name']}|{row['block']}|{row['system']}|{row['predicted_AI']}|通过|")
    lines.extend(['', 'R0固定40与原图BCE代表36及固定B0等概率融合均按方案交付，即使本地有明显代价，也不隐去探索结果。END_LOW50作为稳定性诊断交付，其处理回退同时披露。未读取本轮新比赛分数，未自动上传。', '',
                  '## 5. 完整性与未执行分支', '',
                  '每块轻量普通检查点、训练/验证原值、曝光和几何日志、候选独立FP32回放及失败记录均保留。全部候选回放误差为0，训练/开发ID隔离、target排除、普通权重类型、源代码与提交算术通过独立核查。', '',
                  '历史路线触发了代理迁移与成对seed29，因此本轮未运行条件算子N0/N1；它们保持未知。没有新增EMA/SWA、外部训练图、测试训练或阈值/融合权重搜索。未使用完的预算不强行消耗。', '',
                  '正式更新预算59500；预检共12次丢弃更新、吞吐一致性核验4次丢弃更新另列，启动接口/Windows路径别名修复及重启开销保留，不算成新模型胜负。', '',
                  '主入口：scripts/history_v17/entry.py；训练合同contract.json、分析合同analysis_contract.json及补充收尾脚本哈希均随核验保存。', '',
                  '核心启示：改变处理历史确实能改变排序和边界，但当前实现有显著类别代价；下一步是否改善比赛必须由冻结文件真实反馈判断。原图开发最佳、处理AUC和输出均衡均不能替代比赛正确性。'])
    shared.old.write_text(shared.STATE / '独立收尾与完整对照.md', '\n'.join(lines) + '\n')


def main():
    shared.require((shared.STATE / 'completion.json').exists(), 'Queue has not completed')
    training = training_audit()
    seeds = seed_pair()
    submissions = submission_audit()
    distributions = [stability(row['name']) for row in training if not shared.specification(row['name'])['transfer']]
    shared.table(shared.STATE / 'synthesis/test_stability_by_run.csv', distributions)
    distribution_figure(distributions)
    report(training, seeds, submissions, distributions)
    receipt = {'passed': True, 'at': shared.timestamp(), 'runs': len(training), 'formal_updates': sum(row['updates'] for row in training),
               'test_training': False, 'EMA_created': False, 'candidate_replays_exact': True, 'submissions': submissions,
               'postprocessor_sha256': shared.digest(Path(__file__)), 'test_used_for_training_choices': False}
    shared.save(shared.STATE / 'final_independent_audit.json', receipt)
    print(json.dumps({'passed': True, 'runs': len(training), 'formal_updates': receipt['formal_updates'], 'submission_files': len(submissions)}, ensure_ascii=False))


if __name__ == '__main__':
    main()

from collections import defaultdict
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import numpy as np

from hypotheses_v16 import common as shared
from hypotheses_v16.review import candidates, NAMESPACE
from processing_bridge_v2_review import independent_metrics
from pyramid_v14.review import fuse


DESTINATION = shared.STATE / 'finalization'
MAIN = ('F_S', 'F_B', 'N_D1', 'G1', 'G2')


def calibrated_diagnostics():
    for variant in MAIN:
        item = next(row for row in candidates(variant) if 'native_BCE_best' in row['roles'])
        shared.event('final_calibration_started', variant=variant, block=item['block'], deployed_to_test=False)
        NAMESPACE['calibrate'](variant, item['block'])


def final_audit():
    template = [row['image_id'] for row in shared.read_rows(shared.base.bridge.current.DATA / 'sample_submission.csv')]
    results = []
    for state, prefix in ((shared.previous.STATE, 'V15'), (shared.STATE, 'V16')):
        for selection in sorted((state / 'delivery').glob('*/selection_freeze.json')):
            if selection.parent.name.startswith('T_'):
                continue
            for item in shared.load(selection)['candidates']:
                folder = selection.parent / f"raw_block{item['block']:03d}"
                values = shared.numeric(shared.read_rows(folder / 'dev1200.csv'))
                direct = independent_metrics(values)
                expected = shared.metrics(values)
                shared.require(all(abs(value - expected['AI_recall' if key == 'fake_recall' else key]) < 1e-12 for key, value in direct.items()), 'Final independent development metrics mismatch')
                results.append({'path': str(folder.relative_to(ROOT)), 'development_metrics': True})
        for path in sorted(state.rglob(f'submission_{prefix}_*.csv')):
            rows = shared.read_rows(path)
            shared.require(len(rows) == 1000 and len({row['image_id'] for row in rows}) == 1000 and
                           [row['image_id'] for row in rows] == template and set(rows[0]) == {'image_id', 'label'} and
                           all(row['label'] in ('0', '1') for row in rows), 'Final official CSV audit mismatch')
            results.append({'path': str(path.relative_to(ROOT)), 'sha256': shared.digest(path), 'format_passed': True,
                            'predicted_AI': sum(int(row['label']) for row in rows)})
    freeze = shared.load(shared.STATE / 'combination/freeze.json')
    first = shared.numeric(shared.read_rows(shared.previous.STATE / f"delivery/B1/raw_block{freeze['B1_block']:03d}/test_predictions.csv"))
    second = shared.numeric(shared.read_rows(shared.STATE / f"delivery/F_B/raw_block{freeze['F_B_block']:03d}/test_predictions.csv"))
    combined = {row['image_id']: row for row in fuse(first, second)}
    path = shared.STATE / 'combination/submission_V16_B1_F_B_equal_s17.csv'
    shared.require(all(int(row['label']) == int(combined[row['image_id']]['probability'] >= .5) for row in shared.read_rows(path)), 'Combined submission arithmetic mismatch')
    shared.save(DESTINATION / 'final_audit.json', {'passed': True, 'records': results, 'automatic_upload': False,
                'V16_independent_prediction_audit': shared.digest(shared.STATE / 'independent_CSV_audit.json'),
                'new_EMA_directories': [str(path) for path in (ROOT / 'runs').glob('V16_*/checkpoints/*') if 'ema' in path.name.lower()]})


def figures():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot
    from matplotlib.backends.backend_pdf import PdfPages
    destination = DESTINATION / 'figures'
    destination.mkdir(parents=True, exist_ok=True)
    inputs = []
    with pyplot.rc_context({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42}):
        with PdfPages(destination / 'all_training_curves.pdf') as document:
            for folder in sorted((ROOT / 'runs').glob('V16_*_s17')):
                path = folder / 'history.json'
                history = shared.load(path)
                inputs.append(path)
                figure, axes = pyplot.subplots(1, 3, figsize=(12, 3.6), layout='constrained')
                blocks = [row['block'] for row in history]
                for axis, key in zip(axes, ('bce', 'accuracy', 'auc')):
                    axis.plot(blocks, [row['selection'][key] for row in history], color='#0072B2', label='Raw select600')
                    axis.set(xlabel='175-update block', title=key)
                axes[0].plot(blocks, [row['train_BCE'] for row in history], '--', color='#555555', label='Augmented train hard BCE')
                axes[1].plot(blocks, [row['train_accuracy'] for row in history], '--', color='#555555', label='Augmented train')
                axes[1].set_ylim(0, 1)
                axes[2].set_ylim(0, 1)
                for axis in axes:
                    axis.legend()
                figure.suptitle(folder.name + '; seed17 ordinary weights; unsmoothed; train/evaluation inputs differ')
                document.savefig(figure)
                pyplot.close(figure)
        values = shared.read_rows(shared.STATE / 'synthesis/frozen_test_distributions.csv')
        figure, axes = pyplot.subplots(2, 3, figsize=(12, 7), layout='constrained', sharey=True)
        for axis, variant in zip(axes.flat, MAIN):
            rows = sorted([row for row in values if row['variant'] == variant], key=lambda row: int(row['block']))
            blocks = [int(row['block']) for row in rows]
            counts = [int(row['predicted_AI']) for row in rows]
            axis.scatter(blocks, counts, color='#0072B2', marker='o')
            for block, count in zip(blocks, counts):
                axis.annotate(str(count), (block, count), xytext=(0, 6), textcoords='offset points', ha='center')
            axis.set(title=variant, xlabel='Frozen candidate block', ylabel='Predicted AI out of 1000', ylim=(0, 1000))
            axis.grid(axis='y', alpha=.2)
        axes.flat[-1].axis('off')
        axes.flat[-1].text(0, .8, 'Only frozen candidates shown.\nUnobserved blocks are not connected.\nCounts do not measure accuracy.\nThreshold = 0.5; no test labels.', va='top')
        figure.savefig(destination / 'frozen_test_distribution.png', dpi=160)
        figure.savefig(destination / 'frozen_test_distribution.pdf')
        pyplot.close(figure)
    inputs.append(shared.STATE / 'synthesis/frozen_test_distributions.csv')
    shared.save(destination / 'provenance.json', {'sources': {str(path.relative_to(ROOT)): shared.digest(path) for path in inputs},
                'smoothing': None, 'interpolation': None, 'test_data': 'Frozen candidates only; no per-block test sweep',
                'scientific_claim': 'Descriptive single-seed figures, no independent training replicates'})


def report():
    fixed = []
    for variant in ('T_B1', 'T_G1', 'T_G2', 'T_F_S', 'T_F_B'):
        state = shared.previous.STATE if variant == 'T_B1' else shared.STATE
        rows = shared.read_rows(state / f'transfer/{variant}/comparison.csv')
        fixed.extend({**row, 'variant': variant} for row in rows if row['block'] in ('35', '40') and row['condition'] in ('A_raw', 'A_pre420', 'A_mid420'))
    shared.table(DESTINATION / 'target_fixed35_40.csv', fixed)
    paths = [shared.previous.STATE / 'delivery/B1/raw_block039/submission_V15_B1_raw_block039_FR18_equal_s17.csv',
             shared.previous.STATE / 'delivery/B1/raw_block039/submission_V15_B1_raw_block039_single_s17.csv',
             shared.STATE / 'delivery/F_B/raw_block030/submission_V16_F_B_raw_block030_B0_equal_s17.csv']
    reasons = ['原计划首要处理链比赛检验，冻结39块原图BCE角色', '同一B1权重的单模型归因参照', '容量主实验的冻结原图BCE角色，固定B0伙伴；留出并无全面改善']
    priorities = [{'priority': index, 'submission': str(path.relative_to(ROOT)), 'sha256': shared.digest(path),
                   'predicted_AI': sum(int(row['label']) for row in shared.read_rows(path)), 'reason': reason,
                   'competition_accuracy': None, 'new_selection_from_test_counts': False}
                  for index, (path, reason) in enumerate(zip(paths, reasons), 1)]
    shared.table(DESTINATION / 'submission_priority.csv', priorities)
    lines = ['# V15收尾与V16完整执行结果', '',
             'V15暂停部分全部完成；V16完成5条主轨迹与4条隔离轨迹，每条7000更新，共63000正式更新。未创建EMA、未全8000重训、未自动上传。', '',
             '## 本轮认识', '',
             '|对照|结果|本轮判断|', '|---|---|---|',
             '|B1处理链对B0|固定35/40处理AUC平均+4.59个百分点，原图BA约-0.08个百分点|保留处理配方，比赛作用仍需手动提交确认|',
             '|Ferret-B对S|主开发处理AUC约+1.12个百分点，bootstrap区间跨零；隔离后40块pre/mid AUC约+2.26/+3.88个百分点|有处理排序线索，未解决未见AI漏检，容量不是全面突破|',
             '|延后一次下采样|处理AUC+2.90个百分点且两点区间均高于零，但原图BA-1.25个百分点、最差类召回下降超过预定上限|保留这一权衡结果，本轮不扩展；不能说完全无效|',
             '|余弦头G1对B1|主处理AUC约-0.07个百分点；隔离原图AUC近似不变，40块召回变化伴随真实误报变化|没有整体改善证据|',
             '|间隔监督G2对G1|主处理AUC约-2.26个百分点；目标原图有小幅收益，40块pre/mid AUC约-1.93/-2.93个百分点|当前固定间隔配方不继续扩展，不能据此否定所有真实中心方法|', '',
             '## 实现修复与成本', '',
             '首次Ferret-S发现单类BN微批：32图批内原顺序为16真实再16AI，分成8图微批后BN只见单类，导致训练拟合而开发接近随机。停止并完整归档失败轨迹，修复为批内真假交错，返回logit恢复原ID顺序。S/B均从零训练；所有图像、增强配额与优化更新保持匹配。',
             '失败归档：research/hypotheses_v16_classwise_BN_failure_20261203_033705。其已完成2975更新，观测到至少3086更新，另有最多9步未被最近状态捕获；失败预检15步及修复后预检15步独立记账。失败结果不纳入容量表。',
             '此问题只证明本次新实现存在缺陷，尚未对历史BN模型逐一审计，不能直接解释所有历史波动。', '',
             '## 固定进度的目标组结果', '',
             '所有T模型均排除target627训练（427真实、200AI）。以下指标来自重复使用的开发诊断，不是独立外部验证。', '',
             '|模型|块|条件|AUC|BA|真实召回|AI召回|AI召回@FPR10|', '|---|---:|---|---:|---:|---:|---:|---:|']
    lines += [f"|{row['variant']}|{row['block']}|{row['condition']}|{float(row['auc']):.4f}|{float(row['balanced_accuracy']):.2%}|{float(row['real_recall']):.2%}|{float(row['AI_recall']):.2%}|{float(row['AI_recall_at_FPR10']):.2%}|" for row in fixed]
    lines += ['', '## 交付与提交次序', '',
              '文件均已生成，阈值0.5、官方模板1000行。优先级延续事前B1比较，再考虑新Ferret的冻结角色；不按接近500/500改选。', '',
              '|次序|系统|测试预测真实/AI|比赛成绩|', '|---|---|---:|---|']
    names = ['B1普通39+FR18等概率', 'B1普通39单模型', 'Ferret-B普通30+B0普通40等概率']
    lines += [f"|{row['priority']}|{name}|{1000-row['predicted_AI']}/{row['predicted_AI']}|UNKNOWN|" for row, name in zip(priorities, names)]
    lines += ['', '另外保留事前登记的B1普通39+Ferret-B普通30等概率方案；其开发准确率98.00%、测试预测AI331张。该文件已冻结，未据此比例调整融合或检查点，不以开发准确率宣称它超过S784。',
              '历史最好实际比赛成绩仍为S784=0.784；本轮所有新文件成绩未知。', '',
              '## 核验与产物', '',
              '- 所有候选和末点均独立FP32回放；CSV用独立稳定BCE/并列秩AUC实现重算。',
              '- final_audit.json和independent_CSV_audit.json保存身份、格式、阈值及融合校验。',
              '- finalization/figures/all_training_curves.pdf含9条未平滑训练/验证曲线。',
              '- finalization/figures/frozen_test_distribution.pdf及synthesis/frozen_test_distributions.csv仅含冻结候选，未推理所有40块。',
              '- synthesis/historical_theme_groups.csv通过已有图像对应迁移历史主题标签；未知保留，单类只报告该类召回。',
              '- calibration/只作冻结后的诊断，其偏置不部署到测试。',
              '- synthesis/resource_costs.csv记录参数、显存和块内耗时；相同更新不代表相同算力。', '',
              '本轮最明确的进展仍是处理链覆盖，其余结构存在条件收益而没有统一解决未见AI与处理历史叠加的瓶颈。下一步先获得B1的真实比赛反馈，不追加无依据的新训练或扫相邻检查点。']
    shared.write_text(DESTINATION / '完整实验复盘与交付.md', '\n'.join(lines) + '\n')


def main():
    shared.require(shared.load(shared.STATE / 'completion.json')['completed'], 'Queue incomplete')
    shared.verify_stage()
    shared.freeze(DESTINATION / 'contract.json', {'script_sha256': shared.digest(Path(__file__)),
                  'ordinary_candidates_already_frozen': True, 'calibration_deployed': False})
    calibrated_diagnostics()
    final_audit()
    figures()
    report()
    shared.status('completed', runs=9, formal_updates=63000, EMA=False, supplemental_finalization=True)
    shared.save(DESTINATION / 'completion.json', {'completed': True, 'at': shared.timestamp(), 'new_training_updates': 0,
                'calibration_diagnostics': 5, 'test_predictions_changed': False, 'new_competition_score': None})
    shared.event('finalization_complete', runs=9, EMA=False)


if __name__ == '__main__':
    main()

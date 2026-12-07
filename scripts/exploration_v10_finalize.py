from datetime import datetime
import json
from pathlib import Path
import shutil

from PIL import Image

import exploration_v10 as experiment
import exploration_v10_common as common


ROOT, STATE = common.ROOT, common.STATE


def main():
    completed = common.load(STATE / 'core_completion.json')
    conditional = common.load(STATE / 'conditional_decision.json')
    common.require(completed['completed'] and all(conditional[name].startswith('not_started') for name in ('combination_C0', 'proxy_holdout_D_pair')),
                   'Conditional work remains eligible; do not finalize before resolving it')
    common.require(experiment.sources() == common.load(STATE / 'contract.json')['source_hashes'], 'Frozen training source changed')
    variants = completed['variants']
    ledger, summaries, curve_rows = [], [], []
    for variant in variants:
        target = common.RUNS[variant]
        delivery = common.load(STATE / f'delivery/{variant}/verification.json')
        coverage = common.load(STATE / f'independent/{variant}/coverage.json')
        common.require(delivery['passed'] and coverage['passed'] and coverage['unique_originals'] == 6800
                       and coverage['total_original_exposures'] == 224000 and coverage['checkpoints_verified'] == 80, 'Incomplete model verification')
        records = experiment.bridge.read_metrics(target / 'metrics.jsonl')
        ledger.append({'variant': variant, 'updates': records[-1]['global_step'], 'original_exposures': coverage['total_original_exposures'],
                       'unique_training_images': coverage['unique_originals'], 'elapsed_training_evaluation_seconds': records[-1]['wall_seconds'],
                       'training_step_seconds': sum(row['training_seconds'] for row in records),
                       'independent_selected_and_final_replay': True, 'passed_saved_states': 80, 'competition_accuracy': None})
        curve_rows.extend({**row, 'variant': variant} for row in common.read_rows(target / 'test_epoch_distribution.csv'))
        for candidate in delivery['candidates']:
            for system in ('single_model', 'FR18_system'):
                entry = candidate[system]
                path = ROOT / entry['submission']
                common.require(common.digest(path) == entry['submission_sha256'], 'Delivered submission changed')
                rows = common.read_rows(path)
                template = common.read_rows(common.DATA / 'sample_submission.csv')
                common.require(len(rows) == 1000 and list(rows[0]) == ['image_id', 'label']
                               and [row['image_id'] for row in rows] == [row['image_id'] for row in template]
                               and all(row['label'] in ('0', '1') for row in rows), 'Submission file format changed')
                summaries.append({'variant': variant, 'kind': candidate['kind'], 'block': candidate['block'], 'system': system,
                                  'candidate_roles': '|'.join(candidate['roles']), 'submission': str(path.relative_to(ROOT)),
                                  'submission_sha256': common.digest(path), 'predicted_AI': sum(int(row['label']) for row in rows),
                                  'competition_accuracy': None})
        for extension in ('png', 'pdf'):
            common.require((STATE / f'figures/{variant}.{extension}').exists(), 'Missing figure artifact')
        with Image.open(STATE / f'figures/{variant}.png') as figure:
            common.require(figure.width > 800 and figure.height > 500, 'Figure export dimensions unexpectedly small')
    common.table(STATE / 'attempt_ledger.csv', ledger)
    common.table(STATE / 'test_distribution_all_models.csv', curve_rows)
    common.table(STATE / 'verified_submission_catalog.csv', summaries)
    events = [json.loads(line) for line in (STATE / 'events.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    first = next(row for row in events if row['event'] == 'training_started')
    last = next(row for row in reversed(events) if row['event'] == 'core_completed')
    elapsed_hours = (datetime.fromisoformat(last['at']) - datetime.fromisoformat(first['at'])).total_seconds() / 3600
    common.save(STATE / 'resource_and_failure_accounting.json', {'core_trainings': 7, 'formal_updates': sum(row['updates'] for row in ledger),
                'original_exposures': sum(row['original_exposures'] for row in ledger), 'discarded_preflight_optimizer_updates': 21,
                'core_training_queue_wall_hours': elapsed_hours,
                'training_evaluation_seconds_sum': sum(row['elapsed_training_evaluation_seconds'] for row in ledger),
                'core_training_restarts': 0, 'conditional_trainings': 0,
                'synthesis_first_attempt_failure': 'B0block35had been moved to manual-cleanup archive; read archived exact hash, no training replay',
                'optimizer_updates_for_archive_recovery': 0, 'automatic_uploads': 0,
                'GPU_competition_accuracy_not_measured': True})
    for source in sorted((ROOT / 'scripts').glob('exploration_v10*.py')):
        destination = STATE / 'final_source' / source.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    common.save(STATE / 'final_source/manifest.json', common.source_hashes(sorted((ROOT / 'scripts').glob('exploration_v10*.py'))))
    selected = common.read_rows(STATE / 'primary_submission_summary.csv')
    short = [row for row in selected if row['variant'] in ('X0', 'X1', 'X2')]
    lines = ['# 本轮优先比较的提交文件', '', '这些文件已冻结且核验通过，未知比赛成绩，不保证超过0.784。全部阈值0.5，不搜索融合权重。', '',
             '优先比较X1与同输入/同容量X0，随后根据该差异决定是否用X2验证正确对应的价值；不要密集提交同模型相邻块。', '',
             '|模型|权重/块|单模型测试真实/AI|用途|单模型文件|固定FR18系统文件|', '|---|---|---:|---|---|---|']
    for row in short:
        purpose = {'X0': '两尺度容量参照', 'X1': '正确空间对应', 'X2': '错位对应控制'}[row['variant']]
        single, system = ROOT / row['single_model'], ROOT / row['fixed_FR18_system']
        lines.append(f"|{row['variant']}|{row['kind']}/{row['block']}|{1000-int(row['predicted_AI'])}/{row['predicted_AI']}|{purpose}|[CSV]({single.as_posix()}:1)|[CSV]({system.as_posix()}:1)|")
    lines.extend(['', 'X1原图开发优于X0/X2，但最差代理组召回和处理条件未全面占优；X3共同置换控制也未形成一致优势，因此没有追加组合或代理域留出重训。',
                  '单模型主候选约只预测260—280张AI，有明显偏真实风险；固定FR18系统约预测320—335张AI，也没有消除这一风险。预测比例不是成绩，不能据此改阈值。',
                  'H1/H2/H3既有文件位于initial_submissions/。G0/G1/G2及所有有效机制候选保留在delivery/，并非被判定为比赛失败。',
                  '普通/EMA需分别确认文件；EMA降低相邻权重波动，不保证更高准确率。具体训练曲线、组对照与同图改判见结果分析与提交.md和原始表。'])
    (STATE / '优先提交文件.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    supplement = [
        '', '## 本轮结论与停止原因', '',
        'G1真实组动态加权未在目标的最差代理组或处理上形成一致收益；G线当前实现不继续搜索组数/损失系数。',
        'X1有值得比赛比较的开发信号：35/40块普通EMA平均原图Acc相对X0约+0.75点、相对X2约+0.52点；BCE也降低。但相对X2的处理Acc和最差组召回退步，X3相对X2没有一致的BCE/AUC优势。',
        '所以不能把X1收益直接归结为正确跨尺度关系，也不能称测试落差已解决。本轮不追加C组合或D留出重训；这属于必要控制后的停止决定，不是未完成核心。',
        f'正式核心队列耗时{elapsed_hours:.2f}小时（含块内训练/评价/保存及逐模型回放），49000更新；预检、分组和最终综合另计。',
        '补B0第35块共同处理时发现原权重已在用户手动清理归档中；按搬移清单SHA读取原权重完成评价，没有重放训练、移动或删除归档。',
        '保留全部本轮逐块权重与固定控制，避免当前研究再次丢失早期点；主候选每模型2—4份已明确，未自动删除文件。',
        '下一项最有信息量的工作是手动比较已冻结的X1/X0代表，或已有H2/H3响应参照；不继续本地堆模块。比赛超过0.784前，最好系统不更新。', '']
    report = STATE / '结果分析与提交.md'
    content = report.read_text(encoding='utf-8')
    if '## 本轮结论与停止原因' not in content:
        report.write_text(content + '\n'.join(supplement), encoding='utf-8')
    (STATE / 'HANDOFF.md').write_text('\n'.join([
        '# V10已完成，无待续训练', '',
        '截至北京时间2026-11-30，七项G0/G1/G2/X0/X1/X2/X3全部完成，各7000更新。统一exec72696正常结束，不恢复队列。',
        '560份普通/EMA状态及全部开发/测试CSV核验；所有6800图参与、共1568000原图曝光；21次预检更新丢弃。',
        '结果分析与提交.md为主报告；优先提交文件.md为有限比较建议；primary_submission_summary.csv为14个普通EMA主候选，all_submission_files.csv含50份单模型/系统文件。',
        '曲线figures/，测试分布汇总test_distribution_all_models.csv，同块matched_blocks_20_35_40.csv，处理比较common_processing_effects.csv，同图改判paired_prediction_changes.csv，作用图mechanism_effect_map.csv。',
        'conditional_decision.json取消C与D：G线没有必要控制支持，X1虽有原图开发收益但处理/共同置换控制取舍未形成一致机制证据。没有条件训练在跑。',
        '当前已报最好仍S7840.784，新v10候选全部比赛未知。无自动上传、测试训练/BN、外部预训练、阈值/融合搜索或全8000重训。',
        '所有核心源contract.json/source/冻结，分析源final_source/另存。旧B0block35已归档到E:/tmp/PJ3_待手动清理权重_20261129_1512，baseline/archive_reads.jsonl记录只读SHA；未重训旧轨迹。',
        '后续应先有限手动提交X1与X0/必要X2，或已有H2/H3，不能把缺比赛反馈当作开发成功或失败。不要未经新任务重新开跑。', '']), encoding='utf-8')
    common.save(STATE / 'completion.json', {'completed': True, 'core_variants': variants, 'formal_core_updates': 49000,
                'independently_verified_states': 560, 'verified_submission_files': len(summaries),
                'conditional_additions': 0, 'conditional_status': 'cancelled_after_control_review',
                'competition_accuracy': None, 'known_best_competition_accuracy': .784, 'automatic_upload': False,
                'pending_training': False, 'queue_wall_hours': elapsed_hours, 'finished_at': common.timestamp(),
                'report_sha256': common.digest(report), 'source_sha256': common.digest(Path(__file__))})
    common.status('completed', pending_training=False, report='research/exploration_v10_20261129/结果分析与提交.md', known_best=.784)
    common.event('v10_finalized', formal_updates=49000, states_verified=560, conditional_additions=0)
    print({'completed': True, 'variants': variants, 'queue_hours': elapsed_hours, 'submission_files': len(summaries)})


if __name__ == '__main__':
    main()

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import torch

import mechanism_v8 as experiment
import mechanism_v8_post as post
import mechanism_v8_review as review


ROOT, STATE = experiment.ROOT, experiment.STATE


def main():
    experiment.require(experiment.bridge.load_json(STATE / 'status.json')['phase'] == 'requested_batch_completed',
                       'Formal queue or geometry diagnostics not complete')
    contract = experiment.bridge.load_json(STATE / 'contract.json')
    experiment.require(experiment.sources() == contract['source_hashes'], 'Frozen training sources changed')
    experiment.require(experiment.bridge.load_json(STATE / 'geometry/verification.json')['passed'], 'Feature geometry audit missing')
    experiment.require(experiment.bridge.load_json(STATE / 'matched_sample_order_audit.json')['passed'], 'Matched sample-order audit failed')
    experiment.require((STATE / 'conditional_decision.json').exists(), 'Conditional experiment decision missing')
    finished, primary, matched = [], [], []
    checkpoints, exposures, replay_images = 0, 0, 0
    for variant in experiment.VARIANTS:
        run = experiment.RUNS[variant]
        if not (run / 'result.json').exists():
            continue
        verification = experiment.bridge.load_json(STATE / f'independent/{variant}/verification.json')
        coverage = experiment.bridge.load_json(STATE / f'actual_coverage_{variant}.json')
        experiment.require(verification['passed'] and coverage['passed'], 'Final verification missing')
        experiment.require(coverage['unique_originals_trained'] == 6800 and coverage['new_audit_originals_trained'] == 1200
                           and coverage['development_test_images_trained'] == 0, 'Final data role audit failed')
        finished.append(variant)
        checkpoints += 80
        exposures += coverage['total_original_exposures']
        if variant == 'FRB68':
            experiment.require(experiment.bridge.load_json(STATE / 'BN_protocol_audit.json')['states_checked'] == 160,
                               'BN-only state audit missing')
            checkpoints += 80
        freeze = experiment.bridge.load_json(STATE / f'primary_pairs/{variant}/selection_freeze.json')
        additional = []
        preliminary = experiment.bridge.load_json(STATE / f'delivery/{variant}/verification.json')['candidates']
        for candidate in freeze['candidates']:
            experiment.require(review.digest(ROOT / candidate['submission']) == candidate['submission_sha256'], 'Primary CSV changed')
            experiment.require(review.digest(ROOT / candidate['checkpoint']) == candidate['checkpoint_sha256'], 'Primary checkpoint changed')
            if not candidate['full_FP32_replay_already_passed']:
                model, receipt = post.replay(variant, candidate['kind'], candidate['evaluation_block'], full=True)
                _, panel = experiment.bridge.panels()
                conditions = ('raw', 'JPEG75', 'JPEG85', 'resize_half_restore', experiment.shared.BOUNDARIES[1],
                              'JPEG70', 'JPEG80', 'resize0625_JPEG80_restore', 'JPEG80_resize0625_restore')
                diagnostic_loader = experiment.loader(experiment.shared.LabeledEvaluation([(image, condition) for condition in conditions for image in panel]))
                diagnostics = experiment.predict(model, diagnostic_loader)
                experiment.table(STATE / f'primary_pairs/{variant}/{candidate["kind"]}_block{candidate["evaluation_block"]:03d}_processing.csv', diagnostics)
                receipt['processing_conditions'] = {condition: experiment.shared.independent_metrics([image for image in diagnostics if image['condition'] == condition])
                                                    for condition in conditions}
                additional.append({'kind': candidate['kind'], 'block': candidate['evaluation_block'], **receipt})
                replay_images += receipt['dev_replayed_images'] + receipt['test_replayed_images']
                del model, diagnostic_loader
                torch.cuda.empty_cache()
            row = dict(candidate)
            row['final_full_FP32_replay_passed'] = True
            matching = [value for value in preliminary if value['kind'] == row['kind'] and value['epoch'] == row['evaluation_block']]
            row['posthoc_common_processing_BCE'] = None
            if matching:
                conditions = matching[0]['processing_conditions']
                row['posthoc_common_processing_BCE'] = sum(conditions[name]['bce'] for name in experiment.shared.BOUNDARIES) / 2
            elif additional:
                conditions = additional[-1]['processing_conditions']
                row['posthoc_common_processing_BCE'] = sum(conditions[name]['bce'] for name in experiment.shared.BOUNDARIES) / 2
            primary.append(row)
        if additional:
            experiment.save_json(STATE / f'primary_pairs/{variant}/additional_full_replay.json', {'passed': True, 'checks': additional})
        records = experiment.bridge.read_metrics(run / 'metrics.jsonl')
        parent = 'F1' if variant in ('FRB68', 'FGN_FN', 'FGN_AN') else 'B0'
        reference_records = experiment.bridge.read_metrics(experiment.pool.RUNS[parent] / 'metrics.jsonl')
        kinds = ('raw', 'ema', 'raw_originalBN', 'ema_originalBN') if variant == 'FRB68' else ('raw', 'ema')
        for block in (10, 20, 34, 40):
            for kind in kinds:
                reference_kind = 'ema' if kind.startswith('ema') else 'raw'
                current = experiment.shared.numeric(experiment.read_csv(run / f'dev/{kind}/epoch{block:03d}.csv'))
                reference = experiment.shared.numeric(experiment.read_csv(experiment.pool.RUNS[parent] / f'dev/{reference_kind}/epoch{block:03d}.csv'))
                experiment.require([(row['image_id'], row['label']) for row in current] == [(row['image_id'], row['label']) for row in reference],
                                   'Matched final development identity changed')
                errors = {row['image_id'] for row in current if row['prediction'] != row['label']}
                old_errors = {row['image_id'] for row in reference if row['prediction'] != row['label']}
                matched.append({'variant': variant, 'kind': kind, 'block': block, 'global_step': block * 175,
                                'parent': f'P68_{parent}', 'parent_kind': reference_kind,
                                **records[block - 1]['weights'][kind]['dev'],
                                'parent_accuracy': reference_records[block - 1]['weights'][reference_kind]['dev']['accuracy'],
                                'parent_BCE': reference_records[block - 1]['weights'][reference_kind]['dev']['bce'],
                                'common_errors': len(errors & old_errors), 'corrected_development_errors': len(old_errors - errors),
                                'new_development_errors': len(errors - old_errors),
                                'strict_normalization_control': variant == 'FRB68' and kind == 'raw_originalBN'})
    experiment.require(all(name in finished for name in ('FRB68', 'FN68', 'AN68')), 'Core experiment incomplete')
    experiment.table(STATE / 'primary_submission_summary.csv', primary)
    experiment.table(STATE / 'matched_parent_comparison.csv', matched)
    fusion = experiment.bridge.load_json(STATE / 'fixed_fusion/selection_freeze.json')
    for candidate in fusion['candidates']:
        experiment.require(review.digest(ROOT / candidate['submission']) == candidate['submission_sha256'], 'Fixed fusion changed')
    post.report()
    now = datetime.now(timezone.utc)
    budget = experiment.bridge.load_json(STATE / 'budget.json')
    seconds = (now - datetime.fromisoformat(budget['start_UTC'])).total_seconds()
    final = {'passed': True, 'completed_variants': finished, 'formal_training_updates': len(finished) * 7000,
             'original_training_exposures': exposures, 'independently_verified_checkpoints': checkpoints,
             'primary_submission_count': len(primary), 'fixed_fusion_count': len(fusion['candidates']),
             'all6800_and_added1200_used_in_every_model': True, 'dev_test_images_trained': 0,
             'preflight_updates_discarded': 15, 'additional_primary_replay_images': replay_images,
             'wall_hours_including_implementation': seconds / 3600,
             'within8hour_budget': now <= datetime.fromisoformat(budget['deadline_UTC']),
             'finished_UTC': now.isoformat(), 'competition_accuracy': None,
             'automatic_upload': False, 'full8000_training': False,
             'frozen_sources_unchanged': True,
             'analysis_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    experiment.save_json(STATE / 'completion_verification.json', final)
    lines = ['# V8完成结果与主提交', '',
             f'完成{len(finished)}项训练，共{len(finished) * 7000}次更新；实际耗时{seconds / 3600:.2f}小时，含实施、诊断、预检、逐块评价及最终核验。',
             f'{checkpoints}份检查点核验通过，每项6800张、新增1200张全部参与，开发和测试进入训练为0。',
             '新比赛成绩未知；历史最好F0=0.776保持不变。普通和EMA来自同一训练；不同选点不能当成同块EMA因果比较。', '',
             '| 模型 | 权重/评价块 | 开发Acc/BCE | 测试真实/AI | 主提交 |', '|---|---|---|---|---|']
    for row in primary:
        lines.append(f'| {row["variant"]} | {row["kind"]}/{row["evaluation_block"]} | {row["accuracy"]:.2%}/{row["bce"]:.4f} | '
                     f'{row["predicted_real"]}/{row["predicted_AI"]} | [CSV]({(ROOT / row["submission"]).as_posix()}) |')
    lines += ['', '## 预登记固定融合', '', '| 配方 | 测试真实/AI | 文件 |', '|---|---|---|']
    for row in fusion['candidates']:
        lines.append(f'| GJ34 + FRB68 {row["kind"]}/{row["FRB68_block"]}，等概率均值 | '
                     f'{row["predicted_real"]}/{row["predicted_AI"]} | [CSV]({(ROOT / row["submission"]).as_posix()}) |')
    lines += ['', '## 图表与核验', '',
              '- 逐块测试分布：test_distribution_all_models.csv；FRB68的EMA协议正确标识详见FRB68_test_distribution_BN_protocols.csv。',
              '- 统一后期窗口：late_window_summary.csv；同更新位置对照：matched_parent_comparison.csv。',
              '- D0有符号分解及幅度/方向：D0/；新模型特征几何：geometry/。',
              '- BN重估前后仅缓冲区变化：BN_protocol_audit.csv及对应JSON。',
              '- 每项源合同、恢复点、逐图结果、候选角色、完整回放和哈希全部保留。']
    for variant in finished:
        lines.append(f'- {variant}曲线：[PDF]({(STATE / f"figures/{variant}_training_and_test.pdf").as_posix()})。')
    lines += ['', '源配置中的epoch兼容字段是每175更新评价块，并非完整6800数据轮；40块相当于约32.94次原图曝光遍历。',
              'BN主协议只用fit512重估；原始BN轨迹为归一化比较参照。处理诊断和测试输出稳定性均不是测试准确率。',
              '这里列的是冻结后的主提交，原开发规则预选仍保留在结果与提交索引.md。']
    (STATE / '完成结果与提交.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(final, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

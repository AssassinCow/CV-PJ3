import argparse
from collections import Counter
import gc
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import torch

import architecture_methods_v1 as architecture
from audit_competition_update import read_csv, require, save_json, write_csv
from canonical95 import run_lock
from processing_bridge_v2_distribution import numeric, validate_predictions
from processing_bridge_v2_review import independent_metrics
from src.data import file_sha256


OUTPUT = ROOT / 'research/checkpoint_reselection_20261127'
EPOCHS = (13, 18, 21, 22, 34)


def status(phase, **values):
    save_json(OUTPUT / 'status.json', {'at': architecture.bridge.timestamp(), 'phase': phase, **values})


def evaluate():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    bridge = architecture.bridge
    target = architecture.folder('FR')
    config = bridge.load_json(target / 'config.json')
    require(config == architecture.config_for('FR', config['microbatch']), 'Frozen architecture configuration differs')
    contract = {
        'implementation_version': 'R1_ID_aligned_numeric_archived_raw_records',
        'authorization': 'User requests revised checkpoint choices and deliverable weights/submissions',
        'goal': 'Explore existing checkpoints against reported incumbent GJ34Accuracy0.759',
        'method': 'FR', 'new_development_evaluation_epochs': list(EPOCHS),
        'selection_role': 'early useful13/18 plus low nativeBCE alternatives21/22/34; global nativebest20 retained as counterexample',
        'development_conditions': list(bridge.CONDITIONS[1:]), 'images_per_condition': 256,
        'new_training_updates': 0, 'new_test_inference': False,
        'test_predictions': 'Reuse verified all40 saved outputs; no threshold or probability adjustment',
        'precision': 'FP32', 'threshold': 0.5,
        'original_protocol_unchanged': True, 'new_selection': 'posthoc exploratory; no leaderboard score promise',
    }
    contract_path = OUTPUT / 'contract.json'
    require(not contract_path.exists() or bridge.load_json(contract_path) == contract, 'Reselection contract changed')
    save_json(contract_path, contract)
    bridge.current.setup()
    development, selected = bridge.panels()
    expected_ids = [row['image_id'] for row in selected]
    manifest = read_csv(architecture.STATE / 'checkpoint_manifest_FR.csv')
    requests = [(row, condition) for condition in bridge.CONDITIONS[1:] for row in selected]
    batches = bridge.loader(bridge.full.FullEvaluation(requests))
    probe_loader = bridge.loader(bridge.full.FullEvaluation([(row, 'raw') for row in development[:8]]), batch_size=8)
    records = {row['epoch']: row for row in bridge.read_metrics(target / 'metrics.jsonl')}
    summaries = []
    with run_lock(OUTPUT):
        for epoch in EPOCHS:
            status('development_evaluation', method='FR', epoch=epoch)
            entry = next(row for row in manifest if int(row['epoch']) == epoch)
            source = ROOT / entry['path']
            require(file_sha256(source) == entry['sha256'], 'Checkpoint hash differs')
            folder = OUTPUT / 'FR' / f'epoch{epoch:03d}'
            receipt_path = folder / 'verification.json'
            if receipt_path.exists():
                receipt = bridge.load_json(receipt_path)
                require(receipt['checkpoint_sha256'] == entry['sha256'], 'Existing evaluation identity differs')
                require(file_sha256(folder / 'development_diagnostics.csv') == receipt['predictions_sha256'],
                        'Saved diagnostic changed')
                summaries.append(receipt)
                continue
            saved = torch.load(source, map_location='cpu', weights_only=False)
            require(saved['epoch'] == epoch and saved['global_step'] == epoch * 175, 'Snapshot step differs')
            require(bridge.digest(saved['model']) == entry['model_state_sha256'], 'Tensor hash differs')
            model = architecture.models.build_model('FR').cuda()
            model.load_state_dict(saved['model'], strict=True)
            raw = numeric(read_csv(target / f'dev/epoch{epoch:03d}.csv'))
            expected_by_id = {row['image_id']: row for row in raw}
            probe = bridge.predict(model, probe_loader, forward_batch=4)
            difference = max(abs(row['logit'] - float(expected_by_id[row['image_id']]['logit'])) for row in probe)
            require(difference <= 1e-4, 'Development FP32 replay differs')
            processed = bridge.predict(model, batches)
            panel = [expected_by_id[identity] for identity in expected_ids] + processed
            conditions = bridge.history.summarize(panel)
            for condition in bridge.CONDITIONS:
                chosen = [row for row in panel if row['condition'] == condition]
                require([row['image_id'] for row in chosen] == expected_ids, 'Diagnostic ID order differs')
                require(Counter(int(row['label']) for row in chosen) == {0: 128, 1: 128}, 'Diagnostic class count differs')
                for name, value in independent_metrics(chosen).items():
                    require(abs(conditions[condition][name] - value) <= 1e-10, 'Independent diagnostic metric differs')
            for name, value in independent_metrics(raw).items():
                require(abs(records[epoch]['dev'][name] - value) <= 1e-10, 'Archived native metric differs')
            write_csv(folder / 'development_diagnostics.csv', panel)
            receipt = {'passed': True, 'method': 'FR', 'epoch': epoch,
                       'checkpoint': entry['path'], 'checkpoint_sha256': entry['sha256'],
                       'model_state_sha256': entry['model_state_sha256'], 'native_dev': independent_metrics(raw),
                       'conditions': conditions,
                       'boundary_bce': sum(conditions[name]['bce'] for name in bridge.history.BOUNDARIES) / 2,
                       'development_probe_max_difference': difference,
                       'new_development_images': len(processed) + len(probe),
                       'new_training_updates': 0, 'new_test_inference': False,
                       'predictions_sha256': file_sha256(folder / 'development_diagnostics.csv')}
            save_json(receipt_path, receipt)
            summaries.append(receipt)
            print(json.dumps({'epoch': epoch, 'raw_bce': receipt['native_dev']['bce'],
                              'boundary_bce': receipt['boundary_bce'],
                              'JPEG75_auc': conditions['JPEG75']['auc'],
                              'resize_boundary_auc': conditions['resize_075_then_JPEG85_then_restore']['auc']}, ensure_ascii=False), flush=True)
            del saved, model
            gc.collect()
            torch.cuda.empty_cache()
    summary_rows = []
    distribution = read_csv(architecture.STATE / 'test_distribution_all_epochs/distribution_FR.csv')
    for epoch in (10, 13, 15, 18, 20, 21, 22, 34):
        stored = next((row for row in summaries if row['epoch'] == epoch), None)
        row = records[epoch]
        conditions = stored['conditions'] if stored else row['conditions']
        counts = next(item for item in distribution if int(item['epoch']) == epoch)
        summary_rows.append({'method': 'FR', 'epoch': epoch, 'train_accuracy': row['train_accuracy'],
                             'dev_accuracy': row['dev']['accuracy'], 'dev_bce': row['dev']['bce'],
                             'boundary_bce': sum(conditions[name]['bce'] for name in bridge.history.BOUNDARIES) / 2,
                             'JPEG75_accuracy': conditions['JPEG75']['accuracy'], 'JPEG75_auc': conditions['JPEG75']['auc'],
                             'resize_boundary_accuracy': conditions['resize_075_then_JPEG85_then_restore']['accuracy'],
                             'resize_boundary_auc': conditions['resize_075_then_JPEG85_then_restore']['auc'],
                             'predicted_real': int(counts['predicted_real']), 'predicted_AI': int(counts['predicted_AI']),
                             'conditional_count_upper': 1 - abs(int(counts['predicted_AI']) - 500) / 1000,
                             'competition_accuracy': 0.739 if epoch == 10 else ''})
    write_csv(OUTPUT / 'FR_common_evaluation.csv', summary_rows)
    save_json(OUTPUT / 'development_review.json', {'passed': True, 'new_checkpoints_evaluated': len(summaries),
              'new_training_updates': 0, 'new_test_inference': False, 'same_frozen_development_panel': True,
              'independent_metric_recount_and_native_probe_replay': True})
    status('development_review_completed', new_checkpoints=len(summaries))


def export():
    bridge = architecture.bridge
    require(bridge.load_json(OUTPUT / 'development_review.json')['passed'], 'Common evaluation required')
    choices = [('FR', 18, 1, 'early_native_and_processing_evidence'),
               ('LJ', 10, 2, 'earlier_lowLR_checkpoint_with_better_boundaryBCE_than20'),
               ('FR', 22, 3, 'later_lower_nativeBCE_alternative_with_processing_tradeoff')]
    selection = {
        'scope': 'User-requested alternative checkpoint files; incumbent GJ34Accuracy0.759 retained',
        'choices': [{'method': method, 'epoch': epoch, 'priority': priority, 'role': role}
                    for method, epoch, priority, role in choices],
        'basis': 'Raw curves, newly matched dev256 processing evaluation and existing unlabeled test distributions',
        'original_registered_selections_preserved': True, 'posthoc_exploratory': True,
        'new_training_updates': 0, 'new_test_inference': False, 'threshold': 0.5,
        'no_automatic_upload': True, 'count_bounds_assumption': 'all1000 scored and exactly500real500AI; unverified public scope',
        'candidate_scores_unknown': True, 'does_not_replace_known_scores_without_feedback': True,
    }
    freeze_path = OUTPUT / 'reselection_freeze.json'
    require(not freeze_path.exists() or bridge.load_json(freeze_path) == selection, 'Frozen choices differ')
    save_json(freeze_path, selection)
    template = read_csv(architecture.DATA / 'sample_submission.csv')
    summaries = []
    predictions_by_id = {}
    actual_scores = {'FR': (10, 0.739), 'LJ': (20, 0.731)}
    for method, epoch, priority, role in choices:
        if method == 'FR':
            target = architecture.folder(method)
            manifest = read_csv(architecture.STATE / 'checkpoint_manifest_FR.csv')
            base = architecture.STATE / 'test_distribution_all_epochs/FR' / f'epoch{epoch:03d}'
            evidence = bridge.load_json(OUTPUT / 'FR' / f'epoch{epoch:03d}' / 'verification.json')
            native = evidence['native_dev']
            conditions = evidence['conditions']
        else:
            target = ROOT / 'runs/NX3_LJ_nprBN_native512_J0_earlyLR_s17'
            manifest = read_csv(ROOT / 'research/next_round_v3_20261126/checkpoint_manifest_LJ.csv')
            base = ROOT / 'research/next_round_v3_20261126/delivery/LJ/all_epochs' / f'epoch{epoch:03d}'
            record = next(row for row in bridge.read_metrics(target / 'metrics.jsonl') if row['epoch'] == epoch)
            native, conditions = record['dev'], record['conditions']
        entry = next(row for row in manifest if int(row['epoch']) == epoch)
        checkpoint = ROOT / entry['path']
        require(file_sha256(checkpoint) == entry['sha256'], 'Export checkpoint file changed')
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        require(saved['epoch'] == epoch and saved['global_step'] == epoch * 175, 'Export snapshot step differs')
        require(bridge.digest(saved['model']) == entry['model_state_sha256'], 'Export snapshot state changed')
        require(all(bool(torch.isfinite(value).all()) for value in saved['model'].values()), 'Nonfinite snapshot')
        receipt = bridge.load_json(base / 'verification.json')
        prediction_path = base / 'test_predictions.csv'
        require(file_sha256(prediction_path) == receipt['predictions_sha256'], 'Existing test predictions changed')
        require(receipt['checkpoint_sha256'] == entry['sha256'], 'Existing prediction checkpoint differs')
        rows = numeric(read_csv(prediction_path))
        validate_predictions(rows, template)
        submission = OUTPUT / f'submission_{method}_reselected_epoch{epoch:03d}_s17.csv'
        write_csv(submission, [{'image_id': row['image_id'], 'label': row['prediction']} for row in rows])
        exported = read_csv(submission)
        require(len(exported) == 1000 and list(exported[0]) == ['image_id', 'label'], 'Export schema differs')
        require([(row['image_id'], int(row['label'])) for row in exported] ==
                [(row['image_id'], row['prediction']) for row in rows], 'Export labels differ')
        count = sum(row['prediction'] for row in rows)
        reference_epoch, known_score = actual_scores[method]
        if method == 'FR':
            reference = architecture.STATE / 'delivery/FR/primary/test_predictions.csv'
        else:
            reference = ROOT / 'research/next_round_v3_20261126/delivery/LJ/fixed020/test_predictions.csv'
        previous = numeric(read_csv(reference))
        require([row['image_id'] for row in previous] == [row['image_id'] for row in rows], 'Reference order differs')
        result = {
            'priority': priority, 'method': method, 'epoch': epoch, 'role': role,
            'dev_accuracy': native['accuracy'], 'dev_bce': native['bce'], 'dev_auc': native['auc'],
            'dev_real_recall': native['real_recall'], 'dev_AI_recall': native['fake_recall'],
            'boundary_bce': sum(conditions[name]['bce'] for name in bridge.history.BOUNDARIES) / 2,
            'JPEG75_accuracy': conditions['JPEG75']['accuracy'], 'JPEG75_auc': conditions['JPEG75']['auc'],
            'resize_boundary_accuracy': conditions['resize_075_then_JPEG85_then_restore']['accuracy'],
            'resize_boundary_auc': conditions['resize_075_then_JPEG85_then_restore']['auc'],
            'predicted_real': 1000 - count, 'predicted_AI': count,
            'conditional_count_upper': 1 - abs(count - 500) / 1000,
            'reference_epoch': reference_epoch, 'reference_competition_accuracy': known_score,
            'test_disagreements_vs_reference': sum(row['prediction'] != old['prediction'] for row, old in zip(rows, previous)),
            'checkpoint': entry['path'], 'checkpoint_sha256': entry['sha256'],
            'model_state_sha256': entry['model_state_sha256'],
            'submission': str(submission.relative_to(ROOT)), 'submission_sha256': file_sha256(submission),
            'predictions_source': str(prediction_path.relative_to(ROOT)),
            'predictions_sha256': receipt['predictions_sha256'], 'competition_accuracy': '',
        }
        summaries.append(result)
        predictions_by_id[f'{method}{epoch}'] = rows
        save_json(OUTPUT / f'verification_{method}_epoch{epoch:03d}.json', {'passed': True, **result,
                  'threshold': 0.5, 'precision': 'FP32_from_verified_saved_outputs',
                  'new_training_updates': 0, 'new_test_inference': False, 'automatic_upload': False})
        del saved
    write_csv(OUTPUT / 'selected_candidates.csv', summaries)
    by_key = {(row['method'], row['epoch']): row for row in summaries}
    lines = ['# 根据最新比赛反馈重新选择的测试候选', '',
             '当前已报告最好为GJ34=0.759，继续保留。以下是用户要求的探索性改选候选，'
             '原FR10=0.739、LJ20=0.731仍保留为已测参照，不能把未测候选直接称为更好的模型。', '',
             '## 提交优先级', '',
             '| 优先级 | 候选 | 原图开发Accuracy | 原图BCE | 两边界BCE | 预测真实/AI | 条件理论上限 |',
             '|---:|---|---:|---:|---:|---|---:|']
    for row in summaries:
        lines.append(f'| {row["priority"]} | {row["method"]}{row["epoch"]} | {row["dev_accuracy"]:.2%} | '
                     f'{row["dev_bce"]:.4f} | {row["boundary_bce"]:.4f} | '
                     f'{row["predicted_real"]}/{row["predicted_AI"]} | {row["conditional_count_upper"]:.1%} |')
    lines += ['', '上限仅在1000张全量计分、真假精确各500时适用；不是预计得分，也不按上限或均衡排序。'
              '全部新候选无比赛反馈，不自动提交。', '',
              '## 1. FR18：本批首选', '',
              '比已测FR10原图开发BCE由0.1628降到0.1182，Accuracy由93.75%到95.42%；'
              'JPEG75 AUC由0.9395到0.9810，0.75缩放压缩边界AUC由0.8357到0.8669。'
              '两边界平均BCE由0.4362到0.4424，几乎相近但没有改善，所以不称所有指标占优。', '',
              '预测567真实/433AI，与10轮571/429很接近。这次选它主要是更好的原图和部分处理证据，'
              '不是数量更平衡。18轮和10轮仍有较多逐图分歧，FR在17—20轮波动明显，不能保证超过10轮或当前最好。'
              '0.5缩小恢复下AUC仍仅0.4750且几乎全AI，尺度弱点没有解决。', '',
              '## 2. LJ10：提前停止的独立对照', '',
              '已测LJ20原图BCE0.1368优于10轮0.1491，但10轮两边界BCE0.3537优于20轮0.4388，'
              '0.75缩放压缩边界AUC0.8748也略优于0.8633。它是更早的、已经有效学习的权重，'
              '用于检验继续拟合同源数据是否降低测试迁移；不与最低原图BCE规则混为一谈。', '',
              'LJ25原图和边界BCE都最低，但756/244的条件理论上限0.744，不能挑战当前0.759。'
              'LJ10的649/351保留足够理论空间，但不能据此承诺更高。0.5缩放弱点和跨轮波动仍存在。', '',
              '## 3. FR22：后期低原图损失的备选', '',
              '原图BCE0.0965进一步低于18轮0.1182，开发Accuracy96.33%；JPEG75 AUC0.9791，'
              '0.75缩放压缩AUC0.8772。代价是两边界BCE0.5561差于18轮0.4424、边界Accuracy也较低。'
              '这是多目标冲突下的备用候选，不是已证明更优。', '',
              '预测685/315在完整500/500假设下要达到76.0%，需至少288张AI预测正确，precision约91.4%，'
              '要求较高，故不放首位。它与18轮来自不同拟合阶段，提供早期/后期选择对照。', '',
              '## 不再追加的点', '',
              '- FR13原图BCE0.1265、两边界BCE0.4809，JPEG75与0.75边界AUC均不及18轮；保留评价，暂不消耗配额。',
              '- FR20虽然全程原图BCE最低，但782/218条件上限71.8%，低于已测FR10和当前GJ34。',
              '- FR21原图BCE0.0852，但两边界BCE0.6770、723/277条件上限77.7%，冲击当前最好空间很窄。',
              '- FR34原图BCE0.0907，但边界BCE0.6487、0.75边界AUC0.8398，不把同样34轮数字当作GJ经验可迁移。',
              '- GJ保持已测34，不继续自动扫描其相邻轮次；J0、MR、SJ、R0不为了凑数量强行改选。', '',
              '## 权重和提交文件', '']
    for row in summaries:
        checkpoint = ROOT / row['checkpoint']
        submission = ROOT / row['submission']
        lines += [f'### {row["method"]} 第{row["epoch"]}轮', '',
                  f'- [模型权重]({checkpoint.as_posix()})',
                  f'- [Kaggle提交CSV]({submission.as_posix()}:1)', '']
    lines += ['## 本次实际工作', '',
              '只对FR13/18/21/22/34补相同固定dev256面板：4处理条件各256张，再用8张原图回放，'
              '有效开发评价5160张。初次脚本对齐失败额外评价1032张，失败与修复记录保留在attempt_initial；'
              '原图CSV数值转换和ID顺序对齐修正后，逐图回放及独立指标重算全部通过。', '',
              '测试使用已有保存输出，未新增测试推理；三份CSV按官方1000个唯一ID和顺序、0.5阈值、权重／预测／CSV哈希核验。'
              '没有重训、恢复训练、阈值搜索、融合或自动提交。权重链接指向原始已训练检查点，没有复制多份。', '',
              '本次使用临时pj3-checkpoint-selection-temp技能。若后续额度只有一次，优先FR18；'
              '有第二次可测LJ10；FR22在仍需要解释后期选择差异时使用，不强制三份全提交。']
    (OUTPUT / '改选结果与提交说明.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    save_json(OUTPUT / 'final_review.json', {'passed': True, 'new_candidate_files': len(summaries),
              'valid_new_development_evaluation_images': 5160, 'failed_attempt_development_images': 1032,
              'new_training_updates': 0, 'new_test_inference_passes': 0,
              'incumbent_retained': {'method': 'GJ', 'epoch': 34, 'competition_accuracy': 0.759},
              'new_candidate_scores_known': False, 'automatic_upload': False,
              'selection_script_sha256': file_sha256(Path(__file__))})
    status('exported_verified', candidates=[f'{method}{epoch}' for method, epoch, _, _ in choices])
    print(json.dumps({'passed': True, 'ordered_candidates': [f'{method}{epoch}' for method, epoch, _, _ in choices],
                      'incumbent': 0.759, 'new_training_updates': 0, 'new_test_inference_passes': 0}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('evaluate', 'export'))
    arguments = parser.parse_args()
    evaluate() if arguments.command == 'evaluate' else export()

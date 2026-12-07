import csv
import gc
import hashlib
import json

import numpy as np
import torch
from torch.nn import functional

from complementary_residual_v23 import common as shared
from complementary_residual_v23.data import CachedImages, loader
from complementary_residual_v23.evaluation import evaluate_saved, rows_for, stability, summary_rows
from complementary_residual_v23.models import forward, load_run


def mechanism(role='select600'):
    destination = shared.STATE / 'mechanism' / (role + '.json')
    if destination.exists():
        return shared.load(destination)
    members = shared.role(role)
    positions = []
    for label in (0, 1):
        eligible = [index for index, row in enumerate(members) if int(row['label']) == label]
        positions.extend(sorted(eligible, key=lambda index: hashlib.sha256(
            ('V23-mechanism|' + members[index]['image_id']).encode()).hexdigest())[:32])
    records = []
    with shared.preserve_rng(), torch.inference_mode():
        for name in ('V23_C_DUP_s17', 'V23_C_COMP_s17'):
            model, config = load_run(name)
            weights = model.cbr1[0].weight
            for condition in ('P0_RAW', 'P3_MID384', 'U2'):
                dataset = CachedImages(role, condition)
                for start in range(0, 64, 8):
                    selected = positions[start:start + 8]
                    items = [dataset[index] for index in selected]
                    images = torch.stack([item['images'] for item in items]).cuda()
                    normalized = shared.normalized(images)
                    residuals = model.residual_input(normalized)
                    first, second = residuals[:, :3], residuals[:, 3:]
                    contribution_first = functional.conv2d(first, weights[:, :3], padding=1)
                    contribution_second = functional.conv2d(second, weights[:, 3:], padding=1)
                    centered_first = first.flatten(1) - first.flatten(1).mean(1, keepdim=True)
                    centered_second = second.flatten(1) - second.flatten(1).mean(1, keepdim=True)
                    correlation = (centered_first * centered_second).sum(1) / (
                        centered_first.square().sum(1).sqrt() * centered_second.square().sum(1).sqrt()).clamp_min(1e-12)
                    normal_logits = forward(model, images).cpu().tolist()
                    model.zero_second_input = True
                    zero_logits = forward(model, images).cpu().tolist()
                    model.zero_second_input = False
                    measures = {'first_residual_RMS': first.square().mean((1, 2, 3)).sqrt().cpu().tolist(),
                                'second_residual_RMS': second.square().mean((1, 2, 3)).sqrt().cpu().tolist(),
                                'correlation': correlation.cpu().tolist(),
                                'first_conv_contribution_RMS': contribution_first.square().mean((1, 2, 3)).sqrt().cpu().tolist(),
                                'second_conv_contribution_RMS': contribution_second.square().mean((1, 2, 3)).sqrt().cpu().tolist()}
                    records.extend({'run': name, 'image_id': item['image_id'], 'label': item['label'], 'condition': condition,
                                    'normal_logit': normal_logits[offset], 'zero_second_logit': zero_logits[offset],
                                    **{key: values[offset] for key, values in measures.items()}}
                                   for offset, item in enumerate(items))
            del model
            gc.collect()
            torch.cuda.empty_cache()
    shared.table(shared.STATE / 'mechanism' / (role + '.csv'), records)
    report = {'role': role, 'images_per_class': 32, 'conditions': ['P0_RAW', 'P3_MID384', 'U2'],
              'records': len(records), 'selection_salt': 'V23-mechanism|image_id',
              'ablation_changes_input_distribution': True, 'independent_causal_proof': False,
              'test_used': False, 'used_for_reselection': False}
    shared.freeze(destination, report)
    return report


def freeze_final(report17, confirmation, cal_report):
    path = shared.STATE / 'decisions/final_before_test.json'
    candidates = []
    for run in shared.load(shared.QUEUE)['runs']:
        if run['tier'] != 'core':
            continue
        checkpoint = shared.run_path(run['id']) / 'checkpoints/raw/block040.pt'
        candidates.append({'run': run['id'], 'block': 40, 'seed': 17, 'checkpoint_sha256': shared.digest(checkpoint),
                           'role': 'full_data_refit' if run['model'] == 'F_S' else 'matched_control' if run['model'] == 'C_DUP'
                           else 'local_replicated_candidate' if cal_report['local_replicated_candidate'] else 'diagnostic_only'})
    value = {'protocol': 'PJ3-V23.2', 'candidates': candidates, 'fixed_threshold': .5,
             'seed17_decision': report17['status'], 'seed17_signal': report17['signal'],
             'seed29_confirmation': confirmation, 'delayed_review': cal_report,
             'ensemble': False, 'TTA': False, 'EMA': False, 'test_outputs_used': False,
             'plan_sha256': shared.digest(shared.PLAN), 'queue_sha256': shared.digest(shared.QUEUE)}
    shared.freeze(path, value)
    return value


def export(final):
    template = shared.read_rows(shared.ROOT / 'data/versions/ai_detection_20261125/sample_submission.csv')
    identities = [row['image_id'] for row in template]
    shared.require(len(identities) == 1000 and len(set(identities)) == 1000, 'Invalid official submission template')
    catalog = []
    for candidate in final['candidates']:
        name = candidate['run']
        model, config = load_run(name)
        evaluate_saved(model, shared.run_path(name), 40, role='test1000', conditions=('P0_RAW',))
        rows = rows_for(name, 40, 'test1000')
        lookup = {row['image_id']: row for row in rows}
        shared.require(len(rows) == 1000 and set(lookup) == set(identities), 'Test prediction IDs differ')
        output = [{'image_id': identity, 'label': int(lookup[identity]['logit'] >= 0)} for identity in identities]
        filename = f"submission_{name}_b40_single_{candidate['role']}.csv"
        path = shared.STATE / 'official_submissions' / filename
        shared.table(path, output)
        saved = shared.read_rows(path)
        shared.require(list(saved[0]) == list(template[0]) and [row['image_id'] for row in saved] == identities,
                       'Submission columns or order differ')
        shared.require(all(int(row['label']) == int(lookup[row['image_id']]['logit'] >= 0) for row in saved),
                       'Submission differs from frozen FP32 decision')
        catalog.append({**candidate, 'file': str(path.relative_to(shared.ROOT)), 'file_sha256': shared.digest(path),
                        'images': 1000, 'predicted_AI': sum(row['label'] for row in output),
                        'reported_external_score': None, 'uploaded': False})
        del model
        gc.collect()
        torch.cuda.empty_cache()
    shared.table(shared.STATE / 'submission_catalog.csv', catalog)
    shared.freeze(shared.STATE / 'official_submissions/audit.json', {'passed': True, 'files': catalog,
                  'template_sha256': shared.digest(shared.ROOT / 'data/versions/ai_detection_20261125/sample_submission.csv'),
                  'counts_used_for_selection': False, 'uploaded': False})
    return catalog


def finish(report17, confirmation, cal_report, catalog, completed_seeds):
    matched = []
    for role in ('select600', 'cal600'):
        for seed in completed_seeds:
            for name in (f'V22_M_OLD_s{seed}', f'V23_C_DUP_s{seed}', f'V23_C_COMP_s{seed}'):
                for block in (35, 40):
                    measured = summary_rows(rows_for(name, block, role), role)
                    matched.append({'role': role, 'run': name, 'seed': seed, 'block': block,
                                    **measured['summary'], 'originals': 600})
    shared.table(shared.STATE / 'matched_results.csv', matched)
    resources = []
    for run in shared.load(shared.QUEUE)['runs']:
        history_path = shared.run_path(run['id']) / 'history.json'
        if not history_path.exists():
            continue
        history = shared.load(history_path)
        resources.append({'run': run['id'], 'updates': history[-1]['global_step'],
                          'block_seconds_including_evaluation': sum(row['seconds'] for row in history),
                          'training_seconds': sum(row['training_seconds'] for row in history),
                          'data_wait_seconds': sum(row['data_wait_seconds'] for row in history),
                          'peak_cuda_bytes': max(row['peak_cuda_bytes'] for row in history)})
        if run['role'] == 'fit6800':
            shared.save(shared.STATE / 'stability' / (run['id'] + '.json'), stability(run['id']))
    shared.table(shared.STATE / 'resource_ledger.csv', resources)
    effects = [{'factor': 'single_backbone_complementary_residual', 'parent': observation['reference'],
                'candidate': report17['candidate'], 'status': report17['status'],
                **observation['b40'], 'confirmed_seed29': bool(confirmation and confirmation['passed']),
                'cal_local_replicated': cal_report['local_replicated_candidate'], 'external_feedback': 'pending'}
               for observation in report17['observations']]
    effects.append({'factor': 'full8000_fixed_compute_refit', 'parent': 'V22_M_OLD_s17',
                    'candidate': 'V23_FS_full8000_s17', 'status': 'external_feedback_pending',
                    'training_images': 8000, 'updates': 7000, 'heldout_development_metric_available': False})
    shared.table(shared.STATE / 'parameter_effect_map.csv', effects)
    frozen = shared.load(shared.ROOT / 'research/history_control_v22_20261206/contracts/training.json')
    old_unchanged = all(shared.digest(shared.ROOT / path) == value for path, value in frozen['source_hashes'].items())
    shared.require(old_unchanged, 'Historical frozen assets were modified')
    shared.verify_contract()
    ledger = shared.budget()
    updates = sum(attempt['completed_updates'] for attempt in ledger['attempts'])
    completion = {'protocol': 'PJ3-V23.2', 'completed': True, 'at': shared.timestamp(),
                  'formal_updates': updates, 'engineering_updates': ledger['engineering_updates'],
                  'maximum_formal_updates': 35000, 'completed_runs': [value['run'] for value in resources],
                  'seed17_status': report17['status'], 'frozen_signal': report17['signal'],
                  'confirmation': confirmation, 'cal_review': cal_report,
                  'submission_files': catalog, 'EMA_created': False, 'uploaded': False,
                  'old_frozen_source_hashes_unchanged': len(frozen['source_hashes']),
                  'no_test_training_or_adaptation': True}
    shared.freeze(shared.STATE / 'completion.json', completion)
    lines = ['# V23.2完成报告', '', '本批次已完成；比赛文件已导出但未上传，外部成绩未知。', '',
             f'- 正式更新：{updates}；工程预检更新：{ledger["engineering_updates"]}；未创建EMA/SWA。',
             f'- seed17结构判断：{report17["status"]}；冻结确认路径：{report17["signal"]}。',
             f'- seed29确认：{confirmation}。',
             f'- 延后开发是否支持初步跨种子复现：{cal_report["local_replicated_candidate"]}。',
             '- 全量8000图没有留出开发指标，不参与6800图结构对照。',
             '- matched_results.csv为开发测量；parameter_effect_map.csv保留全部正负结果；submission_catalog.csv登记固定候选。',
             '', '| 候选 | 对照 | raw BA变化pp | core BA变化pp | U AUC变化pp |', '|---|---|---:|---:|---:|']
    for observation in report17['observations']:
        delta = observation['b40']
        lines.append(f'| C_COMP s17 b40 | {observation["reference"]} | {delta["raw_BA"]:+.3f} | {delta["core_BA"]:+.3f} | {delta["U_AUC"]:+.3f} |')
    lines.extend(['', '## 固定单模型交付', ''])
    lines.extend('- ' + candidate['file'] + '；SHA256=' + candidate['file_sha256'] for candidate in catalog)
    lines.extend(['', '以上开发证据不等于比赛收益；不使用测试预测数量选点，未自动追加新架构全量训练。'])
    (shared.STATE / '完成报告.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    shared.status('completed', formal_updates=updates, completion=str(shared.STATE / 'completion.json'))
    shared.event('queue_complete', formal_updates=updates, submission_files=len(catalog))

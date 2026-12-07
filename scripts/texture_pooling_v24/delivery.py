import gc
import hashlib

import numpy as np
import torch

from complementary_residual_v23 import delivery as source
from texture_pooling_v24.adapt import namespace_for
from texture_pooling_v24 import common as shared
from texture_pooling_v24.data import CachedImages
from texture_pooling_v24.evaluation import evaluate_saved, rows_for, stability, summary_rows
from texture_pooling_v24.models import forward, load_run


export = namespace_for(source, {'shared': shared, 'load_run': load_run, 'evaluate_saved': evaluate_saved, 'rows_for': rows_for})['export']


def mechanism(role):
    destination = shared.STATE / 'mechanism' / (role + '.json')
    if destination.exists():
        return
    members = shared.role(role)
    positions = []
    for label in (0, 1):
        eligible = [index for index, row in enumerate(members) if int(row['label']) == label]
        positions.extend(sorted(eligible, key=lambda index: hashlib.sha256(
            ('V24-mechanism|' + members[index]['image_id']).encode()).hexdigest())[:32])
    records, weights = [], []
    with shared.preserve_rng(), torch.inference_mode():
        for kind in ('RP_RAND', 'RP_CONTRAST'):
            name = f'V24_{kind}_s17'
            model, config = load_run(name)
            weight = model.logit[1].weight
            weights.append({'run': name, 'GAP_weight_norm': float(weight[:, :128].norm()),
                            'difference_weight_norm': float(weight[:, 128:].norm())})
            for condition in ('P0_RAW', 'P3_MID384', 'U2', 'V17_R_mid'):
                dataset = CachedImages(role, condition)
                for start in range(0, 64, 8):
                    items = [dataset[index] for index in positions[start:start + 8]]
                    images = torch.stack([item['images'] for item in items]).cuda()
                    pooled, difference, selected = model.components(shared.normalized(images))
                    base = (pooled * weight[:, :128]).sum(1) + model.logit[1].bias
                    additional = (difference * weight[:, 128:]).sum(1)
                    for offset, item in enumerate(items):
                        records.append({'run': name, 'role': role, 'condition': condition,
                                        'image_id': item['image_id'], 'label': item['label'],
                                        'difference_norm': float(difference[offset].norm()),
                                        'GAP_logit': float(base[offset]), 'difference_logit': float(additional[offset]),
                                        'flat': bool(selected['flat'][offset])})
            del model
            gc.collect()
            torch.cuda.empty_cache()
    shared.table(shared.STATE / 'mechanism' / (role + '.csv'), records)
    shared.freeze(destination, {'images_per_class': 32, 'weights': weights, 'records': len(records),
                  'test_used': False, 'diagnostics_for_reselection': False,
                  'zero_branch_logit_is_sensitivity_not_independent_training_ablation': True})


def freeze_final(report17, confirmation, cal_report):
    candidates = []
    for run in shared.load(shared.QUEUE)['runs']:
        if run['tier'] != 'core':
            continue
        checkpoint = shared.run_path(run['id']) / 'checkpoints/raw/block040.pt'
        candidates.append({'run': run['id'], 'block': 40, 'seed': 17, 'checkpoint_sha256': shared.digest(checkpoint),
                           'role': 'matched_control' if run['model'] == 'RP_RAND'
                           else 'local_replicated_candidate' if cal_report['local_replicated_candidate'] else 'diagnostic_only'})
    result = {'protocol': 'PJ3-V24.1', 'candidates': candidates, 'fixed_threshold': .5,
              'seed17_decision': report17['status'], 'seed17_signal': report17['signal'],
              'confirmation': confirmation, 'cal_review': cal_report, 'test_outputs_used': False,
              'EMA': False, 'TTA': False, 'ensemble': False, 'plan_sha256': shared.digest(shared.PLAN),
              'queue_sha256': shared.digest(shared.QUEUE)}
    shared.freeze(shared.STATE / 'decisions/final_before_test.json', result)
    return result


def finish(report17, confirmation, cal_report, catalog, seeds):
    matched, resources = [], []
    for role in ('select600', 'cal600'):
        for seed in seeds:
            for name in (f'V22_M_OLD_s{seed}', f'V24_RP_RAND_s{seed}', f'V24_RP_CONTRAST_s{seed}'):
                for block in (35, 40):
                    measured = summary_rows(rows_for(name, block, role), role)
                    matched.append({'role': role, 'run': name, 'seed': seed, 'block': block, **measured['summary']})
    shared.table(shared.STATE / 'matched_results.csv', matched)
    for run in shared.load(shared.QUEUE)['runs']:
        path = shared.run_path(run['id']) / 'history.json'
        if not path.exists():
            continue
        history = shared.load(path)
        resources.append({'run': run['id'], 'updates': history[-1]['global_step'],
                          'seconds_including_evaluation': sum(value['seconds'] for value in history),
                          'training_seconds': sum(value['training_seconds'] for value in history),
                          'data_wait_seconds': sum(value['data_wait_seconds'] for value in history),
                          'peak_cuda_bytes': max(value['peak_cuda_bytes'] for value in history)})
        shared.save(shared.STATE / 'stability' / (run['id'] + '.json'), stability(run['id']))
    shared.table(shared.STATE / 'resource_ledger.csv', resources)
    shared.table(shared.STATE / 'parameter_effect_map.csv',
                 [{'factor': 'texture_conditioned_grouping', 'candidate': report17['candidate'],
                   'reference': observation['reference'], 'status': report17['status'], **observation['b40'],
                   'seed29_confirmed': bool(confirmation and confirmation['passed']),
                   'cal_replicated': cal_report['local_replicated_candidate'], 'external_score': 'pending'}
                  for observation in report17['observations']])
    contracts = ('research/history_control_v22_20261206/contracts/training.json',
                 'research/complementary_residual_v23_20261207/contracts/training.json')
    frozen_checks = 0
    for relative in contracts:
        contract = shared.load(shared.ROOT / relative)
        shared.require(all(shared.digest(shared.ROOT / path) == value for path, value in contract['source_hashes'].items()),
                       'Historical source changed')
        frozen_checks += len(contract['source_hashes'])
    shared.verify_contract()
    ledger = shared.budget()
    updates = sum(value['completed_updates'] for value in ledger['attempts'])
    completion = {'protocol': 'PJ3-V24.1', 'completed': True, 'at': shared.timestamp(),
                  'formal_updates': updates, 'engineering_updates': ledger['engineering_updates'],
                  'completed_runs': [value['run'] for value in resources], 'seed17_status': report17['status'],
                  'frozen_signal': report17['signal'], 'confirmation': confirmation, 'cal_review': cal_report,
                  'submission_files': catalog, 'EMA_created': False, 'uploaded': False,
                  'old_frozen_hashes_unchanged': frozen_checks, 'no_automatic_V25': True}
    shared.freeze(shared.STATE / 'completion.json', completion)
    lines = ['# V24.1完成报告', '', f'正式更新{updates}，工程预检{ledger["engineering_updates"]}；无EMA/SWA、融合或自动上传。',
             f'seed17：{report17["status"]}；冻结路径：{report17["signal"]}；seed29：{confirmation}。',
             f'延后开发支持初步跨种子复现：{cal_report["local_replicated_candidate"]}。', '',
             '| 对照 | 原图BA变化pp | P_core BA变化pp | U AUC变化pp | R_mid AUC变化pp |',
             '|---|---:|---:|---:|---:|']
    for observation in report17['observations']:
        delta = observation['b40']
        lines.append(f'| {observation["reference"]} | {delta["raw_BA"]:+.3f} | {delta["core_BA"]:+.3f} | {delta["U_AUC"]:+.3f} | {delta["R_mid_AUC"]:+.3f} |')
    lines.extend(['', '## 已冻结单模型文件', ''])
    lines.extend('- ' + value['file'] + '；SHA256=' + value['file_sha256'] for value in catalog)
    existing = shared.load(shared.QUEUE)['delivery']['existing_full8000_file_read_only']
    lines.extend(['', 'V23已有全量重训文件保持原身份，待用户外部反馈：' + existing,
                  '', '结果范围：历史开发集、单种子或有限双种子，以及固定条件面板；无外部分数前不主张突破0.773。',
                  '纹理分组是V5相关思路在紧凑Median+M模型上的重访，不声称首次提出；本轮结束后不自动铺开新方向。'])
    (shared.STATE / '完成报告.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    shared.status('completed', formal_updates=updates, completion=str(shared.STATE / 'completion.json'))
    shared.event('queue_complete', formal_updates=updates, submission_files=len(catalog))

import hashlib
import math
import copy
import subprocess
import threading

import numpy as np
import torch
from scipy.stats import rankdata

from representation_v18 import common as shared
from representation_v18.runner import train
from representation_v18.review import candidates, compare, complementary_statistics, curves, predictions, review, stability, test_distributions
from representation_v18.diagnostics import fuse


def gpu_telemetry(stop):
    while not stop.is_set():
        try:
            result = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,power.draw', '--format=csv,noheader,nounits'],
                                    capture_output=True, text=True, timeout=8, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            record = {'at': shared.timestamp(), 'GPU_utilization_memoryMiB_powerW': result.stdout.strip(), 'phase': shared.load(shared.STATE / 'status.json')}
            with (shared.STATE / 'gpu_telemetry.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(__import__('json').dumps(record, ensure_ascii=False) + '\n')
        except Exception as error:
            shared.save(shared.STATE / 'telemetry_error.json', {'at': shared.timestamp(), 'error': repr(error)})
        stop.wait(30)


def register(variant, definition):
    path = shared.STATE / 'additional_definitions.json'
    definitions = shared.load(path) if path.exists() else {}
    shared.require(variant not in definitions or definitions[variant] == definition, 'Additional definition changed')
    definitions[variant] = definition
    shared.save(path, definitions)


def stage(name):
    if shared.specification(name)['variant'] not in shared.BASES:
        path = shared.STATE / 'checks' / (name + '_preflight.json')
        if not path.exists():
            shared.setup(shared.specification(name)['seed'])
            config = shared.configuration(name)
            members = shared.role(config['fit_role'])
            keys = next(iter(shared.Sampler(members, config['recipe'], config['seed'])))
            batch = shared.collate([shared.TrainingImages(members, config['recipe'], config['seed'])[key] for key in keys])
            model = shared.model_for(config).cuda()
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
            from representation_v18.runner import train_step
            first = train_step(model, optimizer, batch, 0, config)
            saved = {'model': shared.previous.old.base.bridge.state_cpu(model), 'optimizer': copy.deepcopy(optimizer.state_dict()), 'rng': shared.previous.old.base.bridge.legacy.rng_state()}
            expected = train_step(model, optimizer, batch, 1, config)
            expected_hash = shared.previous.old.base.bridge.legacy.state_hash(model)
            model.load_state_dict(saved['model'])
            optimizer.load_state_dict(saved['optimizer'])
            shared.previous.old.base.bridge.legacy.restore_rng(saved['rng'])
            repeated = train_step(model, optimizer, batch, 1, config)
            shared.require(expected_hash == shared.previous.old.base.bridge.legacy.state_hash(model) and torch.equal(expected['logits'], repeated['logits']), 'Conditional recovery failure')
            shared.save(path, {'passed': True, 'discarded_optimizer_updates': 3, 'loss': first['loss'], 'exact_restore': True})
            del model, optimizer, saved
            torch.cuda.empty_cache()
    train(name)
    review(name)
    shared.event('stage_complete', name=name)


def remaining():
    ledger = shared.load(shared.STATE / 'budget.json')
    return 14 - len(ledger['attempts'])


def supported_transfer(name):
    value = compare(name, 'REF_T_M', 'target627')
    return bool(value['supported']), value


def conditional():
    path = shared.STATE / 'decisions/conditional_route.json'
    if path.exists():
        decision = shared.load(path)
        for name in decision['runs']:
            stage(name)
        return decision
    findings = {variant: compare(variant + '_s17') for variant in shared.BASES if variant != 'A_TS'}
    target_supported, target = supported_transfer('A_TS_s17')
    configurations = []
    lr_ok = findings['B_LR']['supported']
    bn_ok = findings['B_BN32']['supported']
    for variant in ('B_LR', 'B_BN32', 'B_MED8', 'A_NM', 'A_NL', 'C_COV32', 'C_GAP32'):
        if findings[variant]['supported']:
            configurations.append(variant)
    decision = {'at': shared.timestamp(), 'findings': {key: {'supported': value['supported'], 'warnings': len(value['class_warnings']) + len(value['group_warnings'])} for key, value in findings.items()},
                'S0_target_supported': target_supported, 'runs': [], 'primary': None, 'test_used': False, 'reason': ''}
    combination = None
    if lr_ok and bn_ok:
        combination = {'schedule': 'complete', 'microbatch': 32, 'parent': 'B_LR_s17'}
    elif target_supported and (lr_ok or bn_ok):
        combination = {'recipe': 'S0', 'schedule': 'complete' if lr_ok else 'old', 'microbatch': 8 if lr_ok else 32, 'parent': 'REF_S0'}
    elif findings['C_COV32']['supported'] and (lr_ok or bn_ok):
        combination = {'pooling': 'cov32', 'schedule': 'complete' if lr_ok else 'old', 'microbatch': 8 if lr_ok else 32, 'parent': 'C_COV32_s17'}
    if combination is not None:
        register('D_COMB', combination)
        decision['runs'].append('D_COMB_s17')
        stage('D_COMB_s17')
        if compare('D_COMB_s17')['supported']:
            decision['primary'] = 'D_COMB_s17'
    if decision['primary'] is None and configurations:
        decision['primary'] = configurations[0] + '_s17'
    if decision['primary'] is None and target_supported:
        decision['primary'] = 'REF_S0'
    if decision['primary'] is not None and remaining() > 0:
        primary = decision['primary']
        if primary == 'REF_S0':
            transfer_supported = True
            config = {'recipe': 'S0', 'parent': 'REF_M'}
        else:
            config = shared.specification(primary)
            config = {key: config[key] for key in ('operator', 'recipe', 'pooling', 'microbatch', 'schedule', 'parent')}
            register('D_T', {**config, 'transfer': True, 'parent': 'REF_T_M'})
            decision['runs'].append('D_T_s17')
            stage('D_T_s17')
            transfer_supported, transfer = supported_transfer('D_T_s17')
            decision['transfer_supported'] = transfer_supported
        if transfer_supported and remaining() >= 1:
            parent = config['parent']
            if parent == 'REF_M':
                register('D_H', {**config, 'parent': 'REF_M29'})
                decision['runs'].append('D_H_s29')
                stage('D_H_s29')
            elif not parent.startswith('REF_') and remaining() >= 2:
                parent_spec = shared.specification(parent)
                parent_config = {key: parent_spec[key] for key in ('operator', 'recipe', 'pooling', 'microbatch', 'schedule')}
                register('D_P', {**parent_config, 'parent': 'REF_M29'})
                register('D_H', {**config, 'parent': 'D_P_s29'})
                decision['runs'].extend(('D_P_s29', 'D_H_s29'))
                stage('D_P_s29')
                stage('D_H_s29')
    decision['reason'] = 'Single-factor safety and matched transfer govern confirmation; no test predictions used.'
    if remaining() >= 2:
        if decision['primary'] is None:
            extra = ('D_256_s17', 'D_NEAR_s17')
            decision['resolution_probe_reason'] = 'No safety-supported primary; directly test symmetric exact256 versus adjacent-scale exposure.'
        else:
            extra = ('D_FIXED_s17', 'D_BAYAR_s17')
            decision['predictor_probe_reason'] = 'Use remaining conditional budget for a matched fixed/learnable minimal predictor, not a parameter grid.'
        decision['runs'].extend(extra)
        for name in extra:
            stage(name)
    shared.freeze(path, decision)
    return decision


def bootstrap_native(name, parent):
    random = np.random.default_rng(18017)
    intervals = []
    for block in (35, 40):
        first, second = predictions(name, block), predictions(parent, block)
        right = {row['image_id']: row for row in second}
        differences = np.array([int(row['prediction'] == row['label']) - int(right[row['image_id']]['prediction'] == row['label']) for row in first])
        labels = np.array([row['label'] for row in first])
        groups = [np.flatnonzero(labels == label) for label in (0, 1)]
        effects = []
        for iteration in range(2000):
            selected = np.concatenate([random.choice(indices, size=len(indices), replace=True) for indices in groups])
            effects.append(float(differences[selected].mean()))
        families = {'native': ('A_raw',), 'pressure': shared.PRESSURE, 'wide': shared.NEW[:4], 'geometry': shared.NEW[4:]}
        auc_intervals = {}
        identities = [row['image_id'] for row in first]
        samples = np.stack([np.concatenate([random.choice(indices, size=len(indices), replace=True) for indices in groups]) for iteration in range(2000)])
        for family, conditions in families.items():
            estimates = []
            for condition in conditions:
                left = {row['image_id']: row['logit'] for row in predictions(name, block, conditions=(condition,))}
                right_scores = {row['image_id']: row['logit'] for row in predictions(parent, block, conditions=(condition,))}
                left_scores = np.array([left[identity] for identity in identities])
                other_scores = np.array([right_scores[identity] for identity in identities])
                condition_effects = []
                for offset in range(0, 2000, 100):
                    selected = samples[offset:offset + 100]
                    left_ranks = rankdata(left_scores[selected], axis=1)
                    right_ranks = rankdata(other_scores[selected], axis=1)
                    real_count, generated_count = len(groups[0]), len(groups[1])
                    condition_effects.extend(((left_ranks[:, real_count:].sum(1) - right_ranks[:, real_count:].sum(1)) / (real_count * generated_count)).tolist())
                estimates.append(condition_effects)
            distribution = np.mean(estimates, axis=0)
            auc_intervals[family] = [float(value) for value in np.quantile(distribution, [.025, .975])]
        intervals.append({'block': block, 'BA_change': float(differences.mean()), 'BA_change_interval95': [float(value) for value in np.quantile(effects, [.025, .975])],
                          'paired_AUC_change_interval95': auc_intervals, 'resampling_unit': 'original_image_ID_within_class', 'replicates': 2000,
                          'conditions_jointly_resampled': True})
    shared.save(shared.STATE / 'synthesis' / (name + '_native_bootstrap.json'), {'parent': parent, 'states': intervals, 'development_descriptive': True})


def delivery(primary):
    if primary is None or primary.startswith('REF_'):
        shared.save(shared.STATE / 'submission_catalog.json', {'submissions': [], 'reason': 'No new safety-supported primary; preserve incumbent.'})
        return []
    selected = candidates(primary)
    block = next(item['block'] for item in selected if 'native_BCE' in item['roles'])
    blocks = sorted({block, 40})
    partner = shared.numeric(shared.read_rows(shared.ROOT / 'runs/P68_B0_s17/test/raw/epoch040.csv'))
    template = shared.read_rows(shared.ROOT / 'research/competition_update_20261125/source_text/sample_submission.csv')
    catalog = []
    for current in blocks:
        rows = shared.numeric(shared.read_rows(shared.STATE / 'test_distributions' / primary / f'block{current:03d}.csv'))
        for kind, values in (('single', rows), ('B0_equal', fuse(rows, partner))):
            if len(catalog) >= 3:
                break
            mapping = {row['image_id']: row for row in values}
            shared.require(len(mapping) == 1000 and set(mapping) == {row['image_id'] for row in template}, 'Submission ID mismatch')
            destination = shared.STATE / 'delivery/final' / f'submission_V18_{primary}_block{current:03d}_{kind}.csv'
            shared.table(destination, [{'image_id': row['image_id'], 'label': int(mapping[row['image_id']]['probability'] >= .5)} for row in template])
            catalog.append({'name': primary, 'block': current, 'system': kind, 'predicted_AI': sum(row['probability'] >= .5 for row in values),
                            'path': str(destination.relative_to(shared.ROOT)), 'sha256': shared.digest(destination), 'competition_accuracy': None})
    shared.table(shared.STATE / 'submission_catalog.csv', catalog)
    return catalog


def finish():
    completed = sorted(path.parent.name.removeprefix('V18_') for path in (shared.ROOT / 'runs').glob('V18_*/result.json'))
    decision = shared.load(shared.STATE / 'decisions/conditional_route.json')
    primary = decision['primary']
    freeze_path = shared.STATE / 'decisions/final_before_test.json'
    if not freeze_path.exists():
        shared.freeze(freeze_path, {'runs': completed, 'primary': primary, 'at': shared.timestamp(), 'test_predictions_used_for_choice': False})
    else:
        shared.require(shared.load(freeze_path)['runs'] == completed and shared.load(freeze_path)['primary'] == primary, 'Final frozen choices differ')
    effects, costs, all_distribution = [], [], []
    for name in completed:
        config = shared.specification(name)
        finding = compare(name)
        effects.append({'name': name, 'parent': finding['parent_name'], 'supported': finding['supported'], 'class_warnings': len(finding['class_warnings']), 'group_warnings': len(finding['group_warnings']),
                       **{family + '_' + metric: value for family, changes in finding['families'].items() for metric, value in changes.items()}})
        history = shared.load(shared.run_path(name) / 'history.json')
        costs.append({'name': name, 'updates': 7000, 'exposures': 224000, 'training_and_inblock_eval_seconds': sum(row['seconds'] for row in history), 'peak_cuda_bytes': max(row['peak_cuda_bytes'] for row in history)})
        bootstrap_native(name, finding['parent_name'])
        if not config['transfer']:
            all_distribution.extend(test_distributions(name))
    shared.table(shared.STATE / 'synthesis/parameter_effect_map.csv', effects)
    shared.table(shared.STATE / 'synthesis/resource_costs.csv', costs)
    shared.table(shared.STATE / 'synthesis/test_distribution_all.csv', all_distribution)
    catalog = delivery(primary)
    lines = ['# V18实验完成报告', '', '当前已测最好0.791；本轮新文件比赛分数未知。', '',
             f'完成{len(completed)}条7000更新轨迹，共{7000*len(completed)}正式更新；普通权重，无新增EMA。', '',
             '|模型|父参照|开发继续线支持|两类警报|分组警报|', '|---|---|---|---:|---:|']
    lines += [f"|{row['name']}|{row['parent']}|{row['supported']}|{row['class_warnings']}|{row['group_warnings']}|" for row in effects]
    lines += ['', '继续线是预算与部署的工程判断，不是方法显著性；阴性和有权衡候选的原始结果均保留。', '',
              '基础四格对照、T_S0、稳定训练、纯二阶统计及条件路线分别记录，不把目标尺寸代理留出称生成器留出。', '',
              '数据：synthesis/parameter_effect_map.csv、test_distribution_all.csv；曲线：figures/；诊断：diagnostics/；提交：submission_catalog.csv。', '',
              '测试只作冻结后无标签推理；所有分数未知，不按预测比例调整阈值、权重或配方。']
    shared.previous.old.write_text(shared.STATE / '完成报告.md', '\n'.join(lines) + '\n')
    shared.save(shared.STATE / 'completion.json', {'completed': True, 'at': shared.timestamp(), 'runs': completed, 'updates': 7000 * len(completed), 'ordinary_only': True, 'primary': primary, 'submissions': catalog})
    shared.status('completed', runs=len(completed), updates=7000 * len(completed))
    shared.event('queue_complete', runs=len(completed))


def queue():
    from representation_v18.diagnostics import diagnose
    diagnose()
    analysis = [shared.ROOT / 'scripts/representation_v18' / filename for filename in ('diagnostics.py', 'review.py', 'execution.py')]
    contract = shared.STATE / 'analysis_contract.json'
    hashes = {str(path.relative_to(shared.ROOT)): shared.digest(path) for path in analysis}
    if contract.exists():
        shared.require(shared.load(contract)['source_hashes'] == hashes, 'Frozen analysis code changed')
    else:
        shared.freeze(contract, {'at': shared.timestamp(), 'source_hashes': hashes, 'before_formal_training': True})
    stop = threading.Event()
    telemetry = threading.Thread(target=gpu_telemetry, args=(stop,), daemon=True)
    telemetry.start()
    try:
        for variant in shared.BASES:
            stage(variant + '_s17')
        complementary_statistics('C_COV32_s17', 'REF_M')
        complementary_statistics('C_COV32_s17', 'C_GAP32_s17')
        conditional()
        finish()
    finally:
        stop.set()
        telemetry.join(timeout=10)

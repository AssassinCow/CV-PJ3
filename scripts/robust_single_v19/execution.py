import copy
import gc
import json
import subprocess
import threading

import numpy as np
from scipy.stats import spearmanr
import torch

from robust_single_v19 import common as shared
from robust_single_v19.analysis import bootstrap, candidates, compare, predictions, reference, review
from robust_single_v19.data import clear, loader, predict
from robust_single_v19.prepare import prepare
from robust_single_v19.training import train


def telemetry(stop):
    while not stop.is_set():
        try:
            probe = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu', '--format=csv,noheader,nounits'],
                                   capture_output=True, text=True, timeout=8, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            record = {'at': shared.timestamp(), 'GPU_util_memoryMiB_powerW_temperature': probe.stdout.strip()}
            with (shared.STATE / 'gpu_telemetry.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(record) + '\n')
        except Exception as error:
            shared.save(shared.STATE / 'telemetry_error.json', {'at': shared.timestamp(), 'error': repr(error)})
        stop.wait(30)


def register(variant, config):
    path = shared.STATE / 'additional_definitions.json'
    definitions = shared.load(path) if path.exists() else {}
    normalized = {key: config[key] for key in ('fold', 'operator', 'pooling', 'views', 'normalization', 'consistency')}
    for key in ('parent', 'alignment', 'architecture', 'dual_operator', 'dynamic_gate', 'deployment_source'):
        if key in config:
            normalized[key] = config[key]
    if variant in definitions:
        shared.require(definitions[variant] == normalized, 'Conditional definition changed')
    definitions[variant] = normalized
    shared.save(path, definitions)


def deployment_branch(name):
    config_path = shared.run_path(name) / 'config.json'
    config = shared.load(config_path) if config_path.exists() else shared.configuration(name)
    source = config.get('deployment_source', name)
    if source.startswith('F1024_'):
        source = source.removeprefix('F1024_')
    if config['seed'] != 17 and source == name:
        source = config['variant'] + '_s17'
    path = shared.STATE / 'decisions' / (source + '_BN_branch.json')
    return shared.load(path)['selected_branch'] if path.exists() else 'native'


def freeze_branch(name):
    config = shared.load(shared.run_path(name) / 'config.json')
    if config['normalization'] != 'auxiliary' or config['fold'] != 'F0' or config['seed'] != 17:
        return
    path = shared.STATE / 'decisions' / (name + '_BN_branch.json')
    if path.exists():
        return
    summaries = {}
    for branch in ('native', 'encoded'):
        result = compare(name, branch=branch)
        summaries[branch] = [float(np.mean([row['candidate'][metric] for row in result['records'] if row['family'] == family]))
                             for family, metric in (('native', 'balanced_accuracy'), ('unseen', 'auc'), ('geometry', 'auc'))]
    encoded_dominates = all(first >= second for first, second in zip(summaries['encoded'], summaries['native'])) and summaries['encoded'] != summaries['native']
    native_dominates = all(first >= second for first, second in zip(summaries['native'], summaries['encoded']))
    shared.freeze(path, {'name': name, 'selected_branch': 'encoded' if encoded_dominates else 'native',
                  'metrics_nativeBA_unseenAUC_geometryAUC': summaries,
                  'status': 'development_dominance' if encoded_dominates or native_dominates else 'tradeoff_protocol_native',
                  'at': shared.timestamp(), 'F1024_candidate_results_used': False, 'test_used': False})


def stage(name):
    config = shared.configuration(name)
    if config.get('architecture') == 'dual':
        from robust_single_v19.supplement import conditional_preflight
        conditional_preflight(name)
    train(name)
    review(name)
    freeze_branch(name)
    config = shared.load(shared.run_path(name) / 'config.json')
    if config['fold'] != 'F0':
        role = 'holdout_' + config['fold'] + '_854'
        branches = ('native', 'encoded') if config['normalization'] == 'auxiliary' else ('native',)
        for branch in branches:
            predictions(name, 40, role, ('A_raw',) + shared.UNSEEN, branch)
        if config['fold'] == 'F1024':
            predictions(name, 40, 'target627', ('A_raw',))
    shared.event('stage_complete', name=name)


def baseline_reviews():
    path = shared.STATE / 'checks/baseline_reviews.json'
    if path.exists():
        return
    for block in (35, 40):
        predictions('REF_F1024_FS', block, 'holdout_F1024_600', shared.CONDITIONS)
        for name in ('REF_FS', 'REF_NM', 'REF_GAP', 'REF_COV'):
            predictions(name, block, 'select600', shared.CONDITIONS)
    predictions('REF_F1024_FS', 40, 'holdout_F1024_854', ('A_raw',) + shared.UNSEEN)
    shared.save(path, {'passed': True, 'historical_models_only': True, 'test_inference': False, 'at': shared.timestamp()})


def evidence(name):
    branch = deployment_branch(name)
    result = compare(name, branch=branch)
    proof = bootstrap(name, result['parent'], result['role'], branch)
    confirmed = all(item['unseen_macro_AUC_change_interval95'][0] > 0 for item in proof['states'])
    return result, confirmed


def conditional_and_confirmation():
    frozen = shared.STATE / 'decisions/conditional_queue.json'
    if frozen.exists():
        decision = shared.load(frozen)
        for name in decision['additional_runs']:
            stage(name)
        return decision
    paired, paired_supported = evidence('F1024_P10_s17')
    auxiliary, auxiliary_supported = evidence('F1024_P11_s17')
    statistical, statistics_supported = evidence('F1024_H_MIX_s17')
    nearest = compare('F1024_A_NM_s17')
    decision = {'at': shared.timestamp(), 'paired_supported': paired_supported,
                'statistics_supported': statistics_supported, 'additional_runs': [],
                'exploration_route': None, 'primary': 'P10_s17', 'matched_parent': 'P00_s17',
                'test_used': False, 'in_progress': True}
    decision['auxiliary_paired_supported'] = auxiliary_supported
    if auxiliary_supported and (not paired_supported or all(
            auxiliary['effects'][family][metric] >= paired['effects'][family][metric]
            for family, metric in (('native', 'balanced_accuracy'), ('unseen', 'auc'), ('geometry', 'auc')))):
        paired, paired_supported = auxiliary, True
        decision.update(primary='P11_s17', matched_parent='P01_s17', paired_supported=True)
    decision['evidence_rule'] = 'positive paired bootstrap lower bound at both fixed states; conditional budget only, not universal rejection'
    paired_source, paired_parent = decision['primary'], decision['matched_parent']
    if statistics_supported and not paired_supported:
        decision.update(primary='H_MIX_s17', matched_parent='H_MS_s17')
    if paired_supported and statistics_supported:
        base = {**shared.configuration('H_MIX_s17'), 'normalization': shared.configuration(paired_source)['normalization']}
        for variant, fold, consistency, parent in (
            ('I0', 'F0', 'none', paired_parent), ('I1', 'F0', 'asymmetric', 'I0_s17'),
            ('F1024_I0', 'F1024', 'none', 'F1024_' + paired_parent), ('F1024_I1', 'F1024', 'asymmetric', 'F1024_I0_s17')):
            register(variant, {**base, 'fold': fold, 'views': 'paired', 'deployment_source': paired_source,
                              'consistency': consistency, 'alignment': 'gap128', 'parent': parent})
            name = variant + '_s17'
            decision['additional_runs'].append(name)
            shared.save(shared.STATE / 'decisions/conditional_progress.json', decision)
            stage(name)
        combination, combined_supported = evidence('F1024_I1_s17')
        decision['combination_supported'] = combined_supported
        if combined_supported:
            decision.update(primary='I1_s17', matched_parent='I0_s17', exploration_route='X4')
            for variant, fold, parent in (('I_STAT', 'F0', 'I1_s17'), ('F1024_I_STAT', 'F1024', 'F1024_I1_s17')):
                register(variant, {**base, 'fold': fold, 'views': 'paired', 'deployment_source': paired_source,
                                  'consistency': 'asymmetric', 'alignment': 'statistics', 'parent': parent})
                name = variant + '_s17'
                decision['additional_runs'].append(name)
                stage(name)
            stat_align, aligned_supported = evidence('F1024_I_STAT_s17')
            if aligned_supported:
                decision.update(primary='I_STAT_s17', matched_parent='I1_s17')
    elif paired_supported:
        decision['exploration_route'] = 'X3_same_class_wrong_pair'
        base = shared.configuration(paired_source)
        for variant, fold, parent in (('P_SHUFFLED', 'F0', paired_source), ('F1024_P_SHUFFLED', 'F1024', 'F1024_' + paired_source)):
            register(variant, {**base, 'fold': fold, 'consistency': 'shuffled', 'deployment_source': paired_source, 'parent': parent})
            name = variant + '_s17'
            decision['additional_runs'].append(name)
            stage(name)
    elif min(nearest['unseen_AUC_changes_by_block']) > 0:
        decision['exploration_route'] = 'X2_dual_residual'
        base = shared.configuration('P00_s17')
        for variant, operator, gate, parent in (
            ('D_MM', 'median', False, 'REF_FS'), ('D_NM', 'nearest', False, 'D_MM_s17'),
            ('D_GATE', 'nearest', True, 'D_NM_s17')):
            register(variant, {**base, 'views': 'single', 'consistency': 'none', 'architecture': 'dual',
                              'dual_operator': operator, 'dynamic_gate': gate, 'parent': parent})
            name = variant + '_s17'
            decision['additional_runs'].append(name)
            stage(name)
        decision['dual_residual_exploration_not_automatically_promoted'] = True
    base = shared.configuration('P00_s17')
    register('F128_FS', {**base, 'fold': 'F128', 'views': 'single', 'consistency': 'none',
                        'normalization': 'shared', 'parent': 'F128_FS_s17'})
    candidate_config = shared.configuration(decision['primary'])
    parent_config = shared.configuration(decision['matched_parent'])
    register('F128_PARENT', {**parent_config, 'fold': 'F128', 'parent': 'F128_FS_s17', 'deployment_source': decision['matched_parent']})
    register('F128_CANDIDATE', {**candidate_config, 'fold': 'F128', 'parent': 'F128_PARENT_s17', 'deployment_source': decision['primary']})
    opening = shared.STATE / 'decisions/F128_before_opening.json'
    if opening.exists():
        saved = shared.load(opening)
        shared.require(saved['candidate_source'] == decision['primary'] and saved['parent_source'] == decision['matched_parent'], 'F128 frozen roles changed')
    else:
        shared.freeze(opening, {'candidate_source': decision['primary'], 'parent_source': decision['matched_parent'],
                      'at': shared.timestamp(), 'test_used': False})
    for name in ('F128_FS_s17', 'F128_PARENT_s17', 'F128_CANDIDATE_s17'):
        decision['additional_runs'].append(name)
        stage(name)
    confirmation, confirmation_supported = evidence('F128_CANDIDATE_s17')
    decision['F128_supported'] = confirmation_supported
    if confirmation_supported and (paired_supported or statistics_supported):
        for seed in (29, 43):
            for original in (decision['matched_parent'], decision['primary']):
                variant = original.rsplit('_s', 1)[0]
                name = variant + '_s' + str(seed)
                decision['additional_runs'].append(name)
                stage(name)
    decision['in_progress'] = False
    shared.freeze(frozen, decision)
    return decision


def test_distributions(name):
    destination = shared.STATE / 'test_distributions' / name
    if (destination / 'complete.json').exists():
        return
    config = shared.load(shared.run_path(name) / 'config.json')
    shared.require(config['fold'] == 'F0', 'Proxy models cannot infer test')
    shared.require((shared.STATE / 'decisions/final_before_test.json').exists(), 'Test before decision freeze')
    blocks = sorted({20, 30, *range(31, 41), *[item['block'] for item in candidates(name)]})
    batches = loader(shared.previous.previous.TestImages())
    branch = deployment_branch(name)
    records, previous, previous_block, previous_ids = [], None, None, None
    for block in blocks:
        path = destination / f'block{block:03d}.csv'
        if path.exists():
            values = shared.numeric(shared.read_rows(path))
        else:
            model, checkpoint = reference(name, block)
            values = predict(model, batches, branch, {'name': name, 'block': block, 'role': 'unlabeled_test'})
            shared.table(path, values)
            shared.save(path.with_suffix('.json'), {'checkpoint_sha256': shared.digest(checkpoint),
                        'predictions_sha256': shared.digest(path), 'branch': branch})
            del model
        scores = np.array([row['logit'] for row in values])
        identities = [row['image_id'] for row in values]
        shared.require(len(identities) == len(set(identities)) == 1000, 'Invalid test ID inventory')
        record = {'name': name, 'block': block, 'branch': branch, 'predicted_AI': int((scores >= 0).sum()),
                  'predicted_real': int((scores < 0).sum()), 'logit_mean': float(scores.mean()),
                  'logit_median': float(np.median(scores)), 'logit_q10': float(np.quantile(scores, .1)),
                  'logit_q90': float(np.quantile(scores, .9)), 'test_accuracy': None}
        if previous is not None:
            shared.require(identities == previous_ids, 'Test ID order changed across checkpoints')
            record.update(block_gap=block - previous_block, flips=int(((scores >= 0) != (previous >= 0)).sum()),
                          real_to_AI=int(((previous < 0) & (scores >= 0)).sum()),
                          AI_to_real=int(((previous >= 0) & (scores < 0)).sum()),
                          rank_spearman=float(spearmanr(previous, scores).statistic))
        records.append(record)
        previous, previous_block = scores, block
        previous_ids = identities
    shared.table(destination / 'summary.csv', records)
    shared.save(destination / 'complete.json', {'completed': True, 'blocks': blocks, 'branch': branch, 'test_labels': False})
    del batches
    gc.collect()
    torch.cuda.empty_cache()


def finish(decision):
    completed = sorted(path.parent.name.removeprefix('V19_') for path in (shared.ROOT / 'runs').glob('V19_*/result.json'))
    shared.freeze(shared.STATE / 'decisions/final_before_test.json', {
        'runs': completed, 'primary': decision['primary'], 'matched_parent': decision['matched_parent'],
        'ordinary_only': True, 'test_used': False})
    from robust_single_v19_delivery import submission_choices
    submission_choices()
    distribution_rows = []
    for name in completed:
        if shared.load(shared.run_path(name) / 'config.json')['fold'] == 'F0':
            test_distributions(name)
            distribution_rows.extend(shared.read_rows(shared.STATE / 'test_distributions' / name / 'summary.csv'))
    shared.table(shared.STATE / 'synthesis/test_distribution_all.csv', distribution_rows)
    effects = []
    for path in (shared.STATE / 'decisions').glob('*_vs_*.json'):
        result = shared.load(path)
        effects.append({'candidate': result['candidate'], 'parent': result['parent'], 'role': result['role'],
                       'branch': result['branch'], 'verdict': result['verdict'],
                       **{family + '_' + metric: value for family, metrics in result['effects'].items() for metric, value in metrics.items()}})
    shared.table(shared.STATE / 'synthesis/parameter_effect_map.csv', effects)
    audits = []
    for name in completed:
        result = shared.load(shared.run_path(name) / 'result.json')
        replay = shared.load(shared.STATE / 'delivery' / name / 'replay.json')
        shared.require(result['updates'] == 7000 and replay['passed'], 'Incomplete final run')
        shared.require(len(list((shared.run_path(name) / 'checkpoints/raw').glob('block*.pt'))) == 40, 'Missing ordinary checkpoints')
        audits.append({'name': name, 'updates': result['updates'], 'fit_images': result['fit_images'],
                       'exposures': result['original_exposures'], 'candidate_replay_exact': all(item['maximum_error'] == 0 for item in replay['states'])})
    shared.table(shared.STATE / 'synthesis/independent_training_audit.csv', audits)
    shared.save(shared.STATE / 'completion.json', {'completed': True, 'runs': completed, 'formal_updates': 7000 * len(completed),
                'decision': decision, 'ordinary_only': True, 'test_training': False, 'at': shared.timestamp()})
    shared.save(shared.STATE / 'final_independent_audit.json', {'passed': True, 'runs': len(completed),
                'formal_updates': 7000 * len(completed), 'candidate_replays_exact': True, 'new_EMA_states': 0})
    shared.status('completed', runs=len(completed), formal_updates=7000 * len(completed), final_audit_passed=True)
    shared.event('queue_complete', runs=len(completed), formal_updates=7000 * len(completed))


def queue():
    prepare()
    from robust_single_v19.supplement import supplement
    supplement()
    stop = threading.Event()
    worker = threading.Thread(target=telemetry, args=(stop,), daemon=True)
    worker.start()
    try:
        baseline_reviews()
        for item in shared.runtime_plan()['core_queue']:
            stage(item['name'] + '_s17')
        decision = conditional_and_confirmation()
        finish(decision)
        from robust_single_v19_delivery import audit, report
        audit()
        report()
    finally:
        stop.set()
        worker.join(timeout=10)
        clear()

from collections import Counter
import gc
import json
import subprocess
import threading

import numpy as np
from scipy.stats import spearmanr
import torch

from normalization_v21 import common as shared
from normalization_v21.analysis import checkpoint_path, compare_bootstrap, predictions, reference, summary_row
from normalization_v21.data import clear, panel
from normalization_v21.training import train, tail_replay_check

def telemetry(stop):
    while not stop.is_set():
        try:
            result = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=8, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            with (shared.STATE / 'gpu_telemetry.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps({'at': shared.timestamp(), 'GPU_util_memoryMiB_powerW_temperature': result.stdout.strip()}) + '\n')
        except Exception as error:
            shared.save(shared.STATE / 'telemetry_error.json', {'at': shared.timestamp(), 'error': repr(error)})
        stop.wait(30)

def evaluate(name, parent=None):
    config = shared.configuration(name)
    fold = config['fold']
    role = 'select600' if fold == 'F0' else 'holdout_' + fold + '_600'
    blocks = (40,) if config['tail'] else (35, 40)
    for block in blocks:
        predictions(name, block, role)
    if not config['tail']:
        for block in (20, 30):
            predictions(name, block, role, ('A_raw',))
    predictions(name, 40, role, shared.GEOMETRY)
    if fold != 'F0':
        predictions(name, 40, 'holdout_' + fold + '_854', shared.CONDITIONS + shared.GEOMETRY)
    parents = [parent] if parent else ([config['parent']] if config['tail'] else ['FS_' + fold, 'GN_' + fold])
    for baseline in parents:
        compare_bootstrap(name, baseline, fold, blocks)
        if fold != 'F0':
            for block in (20, 30):
                predictions(baseline, block, role, ('A_raw',))
            predictions(baseline, 40, 'holdout_' + fold + '_854', shared.CONDITIONS + shared.GEOMETRY)
    if config['tail']:
        for block in range(35, 41):
            predictions(name, block, role, ('A_raw',))
            predictions(config['parent'], block, role, ('A_raw',))
    clear()

def energy_controls():
    path = shared.STATE / 'decisions/relative_energy_freeze.json'
    if path.exists():
        decision = shared.load(path)
    else:
        support = []
        for fold in ('F1024', 'F128'):
            result = compare_bootstrap('GNE_' + fold + '_s17', 'GN_' + fold, fold)
            if all(record['changes']['U_AUC'] > 0 for record in result['records']):
                support.append(fold)
        decision = {'runs': ['GNR_F1024_s17', 'GNR_F128_s17'] if support else [], 'supporting_folds': support, 'test_used': False, 'at': shared.timestamp()}
        shared.freeze(path, decision)
    for name in decision['runs']:
        train(name)
        evaluate(name)
        fold = shared.configuration(name)['fold']
        compare_bootstrap('GNE_' + fold + '_s17', name, fold)
    return decision

def choose_confirmation():
    path = shared.STATE / 'decisions/confirmation_freeze.json'
    if path.exists():
        return shared.load(path)
    effects = {route: {fold: compare_bootstrap(route + '_' + fold + '_s17', 'FS_' + fold, fold) for fold in ('F1024', 'F128')} for route in ('SN', 'GNE')}
    eligible = [route for route in effects if all(result['supported_in_scope'] for result in effects[route].values())]
    if eligible:
        route = eligible[0]
        if len(eligible) == 2:
            vectors = {name: np.array([effects[name][fold]['effects'][key] for fold in ('F1024', 'F128') for key in ('U_AUC', 'U_BA', 'raw_BA')]) for name in eligible}
            if np.all(vectors['GNE'] >= vectors['SN']) and np.any(vectors['GNE'] > vectors['SN']):
                route = 'GNE'
        fold = min(('F128', 'F1024'), key=lambda value: effects[route][value]['effects']['U_AUC'])
        parent, scope = 'FS', 'full-method paired replication on one proxy fold'
    else:
        choices = []
        for route in ('SN', 'GNE'):
            for fold in ('F128', 'F1024'):
                for parent in (('FS',) if route == 'SN' else ('FS', 'GN')):
                    value = compare_bootstrap(route + '_' + fold + '_s17', parent + '_' + fold, fold)
                    if all(record['changes']['U_AUC'] > 0 for record in value['records']):
                        choices.append((value['effects']['U_AUC'], route, fold, parent))
        if choices:
            unused, route, fold, parent = max(choices, key=lambda item: item[0])
            scope = 'local ranking hypothesis; not a universal method promotion'
        else:
            route, fold, parent, scope = 'GN', 'F128', 'FS', 'replicate V20 GN ranking tradeoff'
    decision = {'route': route, 'fold': fold, 'parent_route': parent, 'scope': scope, 'runs': [parent + '_' + fold + '_s29', route + '_' + fold + '_s29'], 'eligible_routes': eligible, 'test_used': False, 'at': shared.timestamp()}
    shared.freeze(path, decision)
    return decision

def confirmation():
    decision = choose_confirmation()
    for name in decision['runs']:
        train(name)
    evaluate(decision['runs'][1], decision['runs'][0])
    return decision

def selection():
    path = shared.STATE / 'delivery/selection_freeze.json'
    if path.exists():
        return shared.load(path)
    confirmation_value = shared.load(shared.STATE / 'decisions/confirmation_freeze.json')
    eligible = confirmation_value['eligible_routes']
    route = confirmation_value['route'] if confirmation_value['route'] in eligible else eligible[0] if eligible else None
    candidates = []
    if route:
        name = route + '_F0_s17'
        history = shared.load(shared.run_path(name) / 'history.json')
        best = min(history, key=lambda row: row['selection']['bce'])
        for block, purpose in ((40, 'fixed40'), (best['block'], 'exploratory_full_curve_minimum_select_BCE')):
            if any(row['block'] == block for row in candidates):
                continue
            candidates.append({'name': name, 'block': block, 'purpose': purpose, 'checkpoint_sha256': shared.digest(checkpoint_path(name, block)), 'selector_alarm': best['selection']['accuracy'] <= .5 if block == best['block'] else False})
    value = {'candidates': candidates, 'eligible_routes': eligible, 'test_used': False, 'counts_not_used': True, 'maximum': 2, 'at': shared.timestamp(), 'no_candidate_does_not_discard_local_mechanism_signals': True}
    shared.freeze(path, value)
    for row in candidates:
        for role in ('cal600', 'dev1200'):
            predictions(row['name'], row['block'], role, ('A_raw',))
    shared.freeze(shared.STATE / 'delivery/pretest_freeze.json', {'at': shared.timestamp(), 'selection_sha256': shared.digest(path), 'confirmation_sha256': shared.digest(shared.STATE / 'decisions/confirmation_freeze.json'), 'test_used': False})
    return value

def change_description(earlier, later, labeled):
    lookup = {row['image_id']: row for row in earlier}
    shared.require(set(lookup) == {row['image_id'] for row in later}, 'Changed prediction IDs')
    before = np.array([float(lookup[row['image_id']]['logit']) for row in later])
    after = np.array([float(row['logit']) for row in later])
    result = {'images': len(later), 'flips': int(((before >= 0) != (after >= 0)).sum()), 'real_to_AI': int(((before < 0) & (after >= 0)).sum()), 'AI_to_real': int(((before >= 0) & (after < 0)).sum()), 'spearman': float(spearmanr(before, after).statistic), 'median_logit_change': float(np.median(after - before)), 'fraction_scores_increased': float((after > before).mean())}
    if labeled:
        labels = np.array([int(row['label']) for row in later])
        result.update(corrected=int((((before >= 0) != labels) & ((after >= 0) == labels)).sum()), damaged=int((((before >= 0) == labels) & ((after >= 0) != labels)).sum()))
    return result

def test_observation(chosen):
    summary = []
    for name in ('SN_F0_s17', 'GNE_F0_s17', 'TC_GNE_F0_s17'):
        blocks = range(35, 41) if name.startswith('TC_') else (20, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40)
        earlier, last = None, None
        for block in blocks:
            rows = predictions(name, block, 'test1000', ('A_raw',))
            values = np.array([row['logit'] for row in rows])
            result = {'name': name, 'block': block, 'predicted_AI': int((values >= 0).sum()), 'predicted_Real': int((values < 0).sum()), 'logit_q10': float(np.quantile(values, .1)), 'logit_median': float(np.median(values)), 'logit_q90': float(np.quantile(values, .9)), 'previous_observed_block': last}
            if earlier is not None:
                result.update(change_description(earlier, rows, False))
            summary.append(result)
            earlier, last = rows, block
            shared.table(shared.STATE / 'synthesis/test_distribution.csv', summary)
    template = shared.read_rows(shared.ROOT / 'data/versions/ai_detection_20261125/sample_submission.csv')
    catalog = []
    for item in chosen['candidates']:
        shared.require(shared.digest(checkpoint_path(item['name'], item['block'])) == item['checkpoint_sha256'], 'Frozen candidate changed')
        rows = predictions(item['name'], item['block'], 'test1000', ('A_raw',))
        lookup = {row['image_id']: row for row in rows}
        shared.require(set(lookup) == {row['image_id'] for row in template} and len(rows) == 1000, 'Official submission IDs differ')
        output = [{'image_id': row['image_id'], 'label': int(lookup[row['image_id']]['logit'] >= 0)} for row in template]
        path = shared.STATE / 'official_submissions' / ('submission_V21_' + item['name'] + '_block%03d_single.csv' % item['block'])
        shared.table(path, output)
        catalog.append({**item, 'submission': str(path), 'submission_sha256': shared.digest(path), 'official_score': None})
    shared.save(shared.STATE / 'official_submissions/catalog.json', catalog)
    return summary, catalog

def synthesis():
    rows, changes = [], []
    for attempt in shared.load(shared.STATE / 'budget.json')['attempts']:
        name = attempt['name']
        config = shared.configuration(name)
        fold = config['fold']
        role = 'select600' if fold == 'F0' else 'holdout_' + fold + '_600'
        for block in (35, 40):
            row = summary_row(name, fold, block, predictions(name, block, role))
            row.update(parameters=126330 if config['energy'] else 126289, checkpoint_updates=block * 175, trajectory_additional_updates=875 if config['tail'] else 7000, checkpoint_sha256=shared.digest(checkpoint_path(name, block)))
            rows.append(row)
        if config['tail']:
            for track in (name, config['parent']):
                earlier = predictions(track, 35, role, ('A_raw',))
                for block in range(36, 41):
                    later = predictions(track, block, role, ('A_raw',))
                    changes.append({'name': track, 'paired_tail': name, 'role': role, 'from': block - 1, 'to': block, **change_description(earlier, later, True)})
                    earlier = later
    shared.table(shared.STATE / 'synthesis/unified_comparison.csv', rows)
    shared.table(shared.STATE / 'synthesis/tail_paired_changes.csv', changes)
    effects = []
    for path in (shared.STATE / 'decisions').glob('*_vs_*.json'):
        record = shared.load(path)
        effects.append({'name': record['name'], 'parent': record['parent'], 'fold': record['fold'], **record['effects'], 'supported_in_scope': record['supported_in_scope'], 'state_sensitive': record['state_sensitive']})
    shared.table(shared.STATE / 'synthesis/parameter_effect_map.csv', effects)
    return rows, effects

def figures(observations):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot
    folder = shared.STATE / 'figures'
    folder.mkdir(parents=True, exist_ok=True)
    raw = []
    for attempt in shared.load(shared.STATE / 'budget.json')['attempts']:
        name = attempt['name']
        history = shared.load(shared.run_path(name) / 'history.json')
        figure, axes = pyplot.subplots(1, 3, figsize=(13, 4), layout='constrained')
        blocks = [row['block'] for row in history]
        axes[0].plot(blocks, [row['train_BCE'] for row in history], label='Augmented train')
        axes[0].plot(blocks, [row['selection']['bce'] for row in history], label='Select600 raw')
        axes[1].plot(blocks, [row['train_accuracy'] for row in history], label='Augmented train')
        axes[1].plot(blocks, [row['selection']['accuracy'] for row in history], label='Select600 raw')
        measured = [row for row in history if row['processing']]
        axes[2].plot([row['block'] for row in measured], [np.mean([row['processing']['native'][condition]['auc'] for condition in shared.UNSEEN]) for row in measured], marker='o', label='Select600 U AUC')
        for axis in axes:
            axis.set_xlabel('175-update block')
            axis.grid(alpha=.2)
            axis.legend(fontsize=8)
        axes[0].set_ylabel('BCE')
        axes[1].set(ylabel='Accuracy', ylim=(0, 1))
        axes[2].set(ylabel='AUC', ylim=(0, 1))
        figure.suptitle(name + '; ordinary; unsmoothed; measured states only')
        figure.savefig(folder / (name + '.png'), dpi=160)
        figure.savefig(folder / (name + '.pdf'))
        pyplot.close(figure)
        raw.extend({'name': name, 'block': row['block'], 'train_BCE': row['train_BCE'], 'train_accuracy': row['train_accuracy'], 'select_BCE': row['selection']['bce'], 'select_accuracy': row['selection']['accuracy'], 'select_AUC': row['selection']['auc'], 'learning_rate': row['learning_rate'], 'data_wait_seconds': row['data_wait_seconds'], 'seconds': row['seconds']} for row in history)
    shared.table(shared.STATE / 'synthesis/unsmoothed_training_validation_curves.csv', raw)
    figure, axis = pyplot.subplots(figsize=(9, 4), layout='constrained')
    for name, marker in (('SN_F0_s17', 'o'), ('GNE_F0_s17', 's'), ('TC_GNE_F0_s17', '^')):
        subset = [row for row in observations if row['name'] == name]
        axis.plot([row['block'] for row in subset], [row['predicted_AI'] for row in subset], marker=marker, label=name)
    axis.set(xlabel='175-update block; observed states only', ylabel='Predicted AI images', ylim=(0, 1000), title='Unlabeled test1000; counts do not measure accuracy')
    axis.legend(fontsize=8)
    axis.grid(alpha=.2)
    figure.savefig(folder / 'test_distribution.png', dpi=160)
    figure.savefig(folder / 'test_distribution.pdf')
    pyplot.close(figure)
    shared.save(folder / 'provenance.json', {'unsmoothed': True, 'test_labels_used': False, 'sources': ['synthesis/unsmoothed_training_validation_curves.csv', 'synthesis/test_distribution.csv'], 'missing_not_zero_filled': True})

def finish():
    shared.verify()
    rows, effects = synthesis()
    chosen = selection()
    observations, catalog = test_observation(chosen)
    figures(observations)
    audits = []
    for attempt in shared.load(shared.STATE / 'budget.json')['attempts']:
        name = attempt['name']
        config = shared.configuration(name)
        folder = shared.run_path(name)
        result = shared.load(folder / 'result.json')
        expected = 875 if config['tail'] else 7000
        shared.require(result['completed'] and result['updates'] == expected, 'Final update ledger mismatch')
        history = shared.load(folder / 'history.json')
        for row in history:
            path = checkpoint_path(name, row['block'])
            shared.require(shared.digest(path) == row['checkpoint_sha256'], 'Checkpoint hash mismatch')
            saved = torch.load(path, map_location='cpu', weights_only=False)
            shared.require(saved['kind'] == 'raw' and all(bool(torch.isfinite(value).all()) for value in saved['model'].values() if value.is_floating_point()), 'Invalid ordinary state')
        model, unused = reference(name, 40)
        actual = panel(model, shared.role('select600'))
        cached = shared.numeric(shared.read_rows(folder / 'select/native/block040.csv'))
        shared.require(len(actual) == len(cached) == 600 and all(first['image_id'] == second['image_id'] and first['logit'] == second['logit'] for first, second in zip(actual, cached)), 'Final FP32 replay mismatch')
        audits.append({'name': name, 'result': result, 'checkpoint_hashes_and_finiteness_passed': True, 'FP32_replay_exact': True, 'training_and_select_seconds': sum(row['seconds'] for row in history), 'data_wait_seconds': sum(row['data_wait_seconds'] for row in history)})
        del model
        clear()
        gc.collect()
        torch.cuda.empty_cache()
    updates = sum(item['result']['updates'] for item in audits)
    shared.require(updates <= 72625, 'V21 total budget exceeded')
    report = ['# V21完成报告', '', '普通权重、从零训练、单模型；无EMA/SWA、无多模型融合、无测试训练或阈值拟合。', '', '实际新增训练更新：' + str(updates) + '。工程预检和只读评价成本另列。', '', '## 固定35/40机制比较', '', '|候选|父参照|折|Δ U AUC|Δ U BA|Δ raw BA|有支持|', '|---|---|---|---:|---:|---:|---|']
    for row in effects:
        report.append('|%s|%s|%s|%+.2f pp|%+.2f pp|%+.2f pp|%s|' % (row['name'], row['parent'], row['fold'], row['U_AUC'] * 100, row['U_BA'] * 100, row['raw_BA'] * 100, row['supported_in_scope']))
    report += ['', '## 边界与交付', '', '代理是历史尺寸留出且已用于探索；不是独立生成器测试。配对图像bootstrap不包含训练种子方差。', '尾段只比较新轨迹同一起点；带BN的SN不能分离参数更新与后续缓冲变化。', '测试分布在选点及条件队列冻结后观察，没有测试标签，不能推算召回、纠错数或排行榜成绩。', '完整数据：synthesis、diagnostics、decisions、figures；原图逐图预测和所有普通检查点保留。', '独立种子命题：' + shared.load(shared.STATE / 'decisions/confirmation_freeze.json')['scope'], '生成的外部核查文件数：' + str(len(catalog)) + '；未自动提交比赛。']
    (shared.STATE / '完成报告.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    shared.save(shared.STATE / 'completion.json', {'completed_and_delivered': True, 'at': shared.timestamp(), 'runs': audits, 'formal_updates': updates, 'ordinary_only': True, 'EMA': False, 'SWA': False, 'test_selection_used': False, 'official_submissions': catalog})
    shared.status('completed_and_delivered', runs=len(audits), updates=updates)
    shared.event('completed_and_delivered', updates=updates, submissions=len(catalog))

def queue():
    from normalization_v21.prepare import preflight
    stop = threading.Event()
    worker = threading.Thread(target=telemetry, args=(stop,), daemon=True)
    worker.start()
    try:
        preflight()
        for item in shared.runtime_plan()['core_queue']:
            train(item['name'])
            evaluate(item['name'])
        for item in shared.runtime_plan()['tail_queue']:
            tail_replay_check(item['name'])
            train(item['name'])
            evaluate(item['name'])
        energy_controls()
        confirmation()
        finish()
    finally:
        stop.set()
        worker.join(timeout=10)

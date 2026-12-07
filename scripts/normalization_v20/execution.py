from collections import Counter
import gc
import json
import subprocess
import threading
import time

import numpy as np
from scipy.stats import spearmanr
import torch

from normalization_v20 import common as shared
from normalization_v20.analysis import branch_for, checkpoint_path, compare_bootstrap, evaluate_route, predictions, reference, summary_row
from normalization_v20.data import clear, panel
from normalization_v20.training import train

def telemetry(stop):
    while not stop.is_set():
        try:
            result = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu', '--format=csv,noheader,nounits'],
                                    capture_output=True, text=True, timeout=8, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            with (shared.STATE / 'gpu_telemetry.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps({'at': shared.timestamp(), 'GPU_util_memoryMiB_powerW_temperature': result.stdout.strip()}) + '\n')
        except Exception as error:
            shared.save(shared.STATE / 'telemetry_error.json', {'at': shared.timestamp(), 'error': repr(error)})
        stop.wait(30)

def confirmation():
    path = shared.STATE / 'decisions/confirmation_freeze.json'
    if path.exists():
        choice = shared.load(path)
    else:
        eligible = []
        for route in ('GN', 'AE'):
            results = []
            for fold in ('F1024', 'F128'):
                name = route + '_' + fold + ('_s17' if route == 'GN' or fold == 'F128' else '')
                results.append(compare_bootstrap(name, 'FS_' + fold, fold))
            if all(item['supported_in_scope'] for item in results):
                eligible.append(route)
        route = eligible[0] if eligible else None
        choice = {'route': route, 'fold': 'F128', 'seed': 29, 'test_used': False,
                  'eligible_routes': eligible, 'priority_if_both_supported': 'GN lower training view cost',
                  'runs': [] if route is None else [route + '_F128_s29', ('FS' if route == 'GN' else 'P00') + '_F128_s29'],
                  'at': shared.timestamp()}
        shared.freeze(path, choice)
    for name in choice['runs']:
        train(name)
        role = 'holdout_F128_600'
        for block in (35, 40):
            predictions(name, block, role)
        predictions(name, 39, role, ('A_raw',))
        predictions(name, 40, 'holdout_F128_854')
    if choice['route']:
        compare_bootstrap(choice['runs'][0], choice['runs'][1], 'F128')
    return choice

def table_rows():
    rows = []
    for fold in ('F0', 'F1024', 'F128'):
        role = 'select600' if fold == 'F0' else 'holdout_' + fold + '_600'
        names = ['FS_' + fold, 'P00_' + fold, 'AE_' + fold + ('_s17' if fold == 'F128' else ''), 'GN_' + fold + '_s17',
                 'FS_' + fold + '_R_M', 'FS_' + fold + '_R_E']
        if fold == 'F1024':
            names += ['P00_F1024_R_E']
        for name in names:
            for block in (35, 40):
                checkpoint = checkpoint_path(name, block)
                if not checkpoint.exists():
                    rows.append({'name': name, 'fold': fold, 'block': block, 'branch': branch_for(name), 'missing': True})
                    continue
                records = predictions(name, block, role)
                row = summary_row(name, fold, block, records)
                geometry = shared.condition_metrics(predictions(name, block, role, shared.GEOMETRY)) if block == 40 else {}
                for condition, values in geometry.items():
                    row[condition + '_AUC'] = values['auc']
                    row[condition + '_BA'] = values['balanced_accuracy']
                calibrated = '_R_' in name
                calibration_seconds = 0.
                if calibrated:
                    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
                    calibration_seconds = saved['calibration']['seconds']
                model, unused = reference(name, block)
                row.update(parameters=sum(value.numel() for value in model.parameters()), original_exposures=224000,
                           view_exposures=448000 if name.startswith(('AE_', 'P00_')) else 224000,
                           optimizer_updates=7000, calibration_applied='_R_' in name,
                           calibration_seconds=calibration_seconds,
                           checkpoint_sha256=shared.digest(checkpoint), missing=False)
                del model
                gc.collect()
                torch.cuda.empty_cache()
                rows.append(row)
    shared.table(shared.STATE / 'synthesis/three_route_comparison.csv', rows)
    return rows

def freeze_candidates():
    path = shared.STATE / 'delivery/selection_freeze.json'
    if path.exists():
        return shared.load(path)
    eligible = []
    for route in ('GN', 'AE'):
        names = {fold: route + '_' + fold + ('_s17' if route == 'GN' or fold == 'F128' else '') for fold in ('F1024', 'F128')}
        results = [compare_bootstrap(names[fold], 'FS_' + fold, fold) for fold in names]
        if all(item['supported_in_scope'] for item in results):
            eligible.append({'name': route + '_F0' + ('_s17' if route == 'GN' else ''), 'block': 40,
                             'branch': 'encoded' if route == 'AE' else 'native', 'purpose': 'fixed40_supported_on_both_proxy_folds'})
    for recipe in ('R_M', 'R_E'):
        results = [compare_bootstrap('FS_' + fold + '_' + recipe, 'FS_' + fold, fold, (40,)) for fold in ('F1024', 'F128')]
        if all(item['supported_in_scope'] for item in results):
            eligible.append({'name': 'FS_F0_' + recipe, 'block': 40, 'branch': 'native', 'purpose': 'calibration_supported_at40_only'})
    choices = eligible[:2]
    for item in choices:
        item['checkpoint_sha256'] = shared.digest(checkpoint_path(item['name'], item['block']))
        predictions(item['name'], item['block'], 'cal600', ('A_raw',))
    value = {'candidates': choices, 'eligible': eligible, 'maximum': 2,
             'test_used': False, 'counts_not_used': True, 'at': shared.timestamp(),
             'order': 'GN then AE then R_M then R_E; no fitted aggregate score'}
    shared.freeze(path, value)
    return value

def test_observation(selection):
    template = shared.read_rows(shared.ROOT / 'data/versions/ai_detection_20261125/sample_submission.csv')
    test = [{'image_id': row['image_id'], 'label': '-1'} for row in template]
    test_path = shared.STATE / 'roles/test1000.csv'
    if not test_path.exists():
        shared.table(test_path, test)
    summary = []
    for name in ('GN_F0_s17', 'AE_F0'):
        previous = None
        for block in (20, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40):
            rows = predictions(name, block, 'test1000', ('A_raw',))
            summary.append({'name': name, 'block': block, 'branch': branch_for(name), 'predicted_AI': sum(row['prediction'] for row in rows),
                            'predicted_Real': sum(1 - row['prediction'] for row in rows),
                            'logit_median': float(np.median([row['logit'] for row in rows])),
                            'flips_from_previous_observed_block': None if previous is None else sum(first['prediction'] != second['prediction'] for first, second in zip(rows, previous)),
                            'previous_observed_block': None if previous is None else last_block,
                            'rank_correlation_previous': None if previous is None else float(spearmanr([row['logit'] for row in rows], [row['logit'] for row in previous]).statistic)})
            previous, last_block = rows, block
    calibration_states = {('FS_F0_R_M', 39), ('FS_F0_R_M', 40), ('FS_F0_R_E', 40)}
    continuation = shared.load(shared.STATE / 'decisions/calibration_continuation_freeze.json')
    if continuation['recipe']:
        calibration_states.update(('FS_F0_' + continuation['recipe'], block) for block in (35, 38, 39, 40))
    for name, block in sorted(calibration_states):
        rows = predictions(name, block, 'test1000', ('A_raw',))
        summary.append({'name': name, 'block': block, 'branch': 'native', 'predicted_AI': sum(row['prediction'] for row in rows),
                        'predicted_Real': sum(1 - row['prediction'] for row in rows)})
    shared.table(shared.STATE / 'synthesis/test_distribution_by_branch.csv', summary)
    catalog = []
    for item in selection['candidates']:
        name, block, branch = item['name'], item['block'], item['branch']
        shared.require(shared.digest(checkpoint_path(name, block)) == item['checkpoint_sha256'], 'Frozen submission checkpoint changed')
        rows = predictions(name, block, 'test1000', ('A_raw',), branch)
        lookup = {row['image_id']: row for row in rows}
        shared.require(len(lookup) == 1000 and set(lookup) == {row['image_id'] for row in template}, 'Submission ID mismatch')
        output = [{'image_id': row['image_id'], 'label': int(lookup[row['image_id']]['logit'] >= 0)} for row in template]
        path = shared.STATE / 'official_submissions' / ('submission_V20_' + name + '_block%03d_single.csv' % block)
        shared.table(path, output)
        catalog.append({**item, 'submission': str(path), 'submission_sha256': shared.digest(path), 'predicted_AI': sum(row['label'] for row in output), 'official_score': None})
    shared.save(shared.STATE / 'official_submissions/catalog.json', catalog)
    return summary, catalog

def curves():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot
    folder = shared.STATE / 'figures'
    folder.mkdir(parents=True, exist_ok=True)
    for item in shared.load(shared.STATE / 'budget.json')['attempts']:
        name = item['name']
        history = shared.load(shared.run_path(name) / 'history.json')
        figure, axes = pyplot.subplots(1, 3, figsize=(13, 4), layout='constrained')
        blocks = [row['block'] for row in history]
        axes[0].plot(blocks, [row['train_BCE'] for row in history], label='Augmented train BCE')
        axes[0].plot(blocks, [row['selection']['bce'] for row in history], label='Select600 raw BCE')
        axes[1].plot(blocks, [row['train_accuracy'] for row in history], label='Augmented train accuracy')
        for branch in history[-1]['branches']:
            axes[1].plot(blocks, [row['branches'][branch]['accuracy'] for row in history], label='Select600 ' + branch)
            selected = [row for row in history if row['processing']]
            axes[2].plot([row['block'] for row in selected], [np.mean([row['processing'][branch][condition]['auc'] for condition in shared.UNSEEN]) for row in selected], marker='o', label='Select600 U AUC ' + branch)
        for axis in axes:
            axis.set_xlabel('175-update block')
            axis.legend(fontsize=7)
            axis.grid(alpha=.2)
        figure.suptitle(name + '; ordinary; unsmoothed')
        figure.savefig(folder / (name + '.png'), dpi=160)
        figure.savefig(folder / (name + '.pdf'))
        pyplot.close(figure)

def finish():
    mechanisms = []
    for fold in ('F0', 'F128'):
        cells = {}
        for weights in (39, 40):
            for buffers in (39, 40):
                source = shared.STATE / 'diagnostics/four_cells' / fold / ('W%d_B%d.csv' % (weights, buffers))
                cells[weights, buffers] = shared.numeric(shared.read_rows(source))
        metrics = {key: shared.condition_metrics(value) for key, value in cells.items()}
        for condition in shared.CONDITIONS:
            for metric in ('auc', 'balanced_accuracy', 'real_recall', 'AI_recall', 'bce'):
                values = {key: value[condition][metric] for key, value in metrics.items()}
                mechanisms.append({'fold': fold, 'condition': condition, 'metric': metric,
                                   'buffer_effect_fixed_W39': values[39, 40] - values[39, 39],
                                   'buffer_effect_fixed_W40': values[40, 40] - values[40, 39],
                                   'parameter_effect_fixed_B39': values[40, 39] - values[39, 39],
                                   'parameter_effect_fixed_B40': values[40, 40] - values[39, 40],
                                   'interaction': values[40, 40] - values[40, 39] - values[39, 40] + values[39, 39]})
        for origin, target in (((39, 39), (39, 40)), ((40, 39), (40, 40)), ((39, 39), (40, 39)), ((39, 40), (40, 40))):
            lookup = {(row['image_id'], row['condition']): row for row in cells[origin]}
            for condition in shared.CONDITIONS:
                values = [row for row in cells[target] if row['condition'] == condition]
                mechanisms.append({'fold': fold, 'condition': condition, 'metric': 'classification_flips',
                                   'origin': str(origin), 'target': str(target),
                                   'real_to_AI': sum(lookup[row['image_id'], condition]['prediction'] == 0 and row['prediction'] == 1 for row in values),
                                   'AI_to_real': sum(lookup[row['image_id'], condition]['prediction'] == 1 and row['prediction'] == 0 for row in values),
                                   'corrected': sum(lookup[row['image_id'], condition]['prediction'] != row['label'] and row['prediction'] == row['label'] for row in values),
                                   'damaged': sum(lookup[row['image_id'], condition]['prediction'] == row['label'] and row['prediction'] != row['label'] for row in values)})
    shared.table(shared.STATE / 'synthesis/BN_four_cell_effects.csv', mechanisms)
    rows = table_rows()
    selection = freeze_candidates()
    shared.save(shared.STATE / 'delivery/pretest_freeze.json', {'at': shared.timestamp(), 'table_sha256': shared.digest(shared.STATE / 'synthesis/three_route_comparison.csv'),
                'selection_sha256': shared.digest(shared.STATE / 'delivery/selection_freeze.json'), 'test_used': False})
    observations, catalog = test_observation(selection)
    curves()
    from matplotlib import pyplot
    figure, axis = pyplot.subplots(figsize=(8, 4), layout='constrained')
    for name, marker, style in (('GN_F0_s17', 'o', '-'), ('AE_F0', 's', '--')):
        subset = [row for row in observations if row['name'] == name]
        axis.plot([row['block'] for row in subset], [row['predicted_AI'] for row in subset], marker=marker, linestyle=style, label=name)
    axis.set(xlabel='175-update block (observed states only)', ylabel='Predicted AI images', ylim=(0, 1000), title='Unlabeled test1000; counts do not measure accuracy')
    axis.legend()
    axis.grid(alpha=.2)
    figure.savefig(shared.STATE / 'figures/test_distribution.png', dpi=160)
    figure.savefig(shared.STATE / 'figures/test_distribution.pdf')
    pyplot.close(figure)
    audits = []
    for attempt in shared.load(shared.STATE / 'budget.json')['attempts']:
        name = attempt['name']
        result = shared.load(shared.run_path(name) / 'result.json')
        coverage = shared.read_rows(shared.run_path(name) / 'coverage.csv')
        expected = {row['image_id'] for row in shared.role(shared.configuration(name)['fit_role'])}
        shared.require(result['completed'] and result['updates'] == 7000 and sum(int(row['exposures']) for row in coverage) == 224000 and {row['image_id'] for row in coverage} == expected, 'Final training coverage audit failed')
        model, unused = reference(name, 40)
        cached = shared.numeric(shared.read_rows(shared.run_path(name) / 'select/native/block040.csv'))
        replay = panel(model, shared.role('select600'), branch='native')
        shared.require(all(first['image_id'] == second['image_id'] and first['logit'] == second['logit'] for first, second in zip(cached, replay)), 'Final checkpoint replay mismatch')
        history = shared.load(shared.run_path(name) / 'history.json')
        audits.append({'name': name, 'coverage_passed': True, 'full_FP32_replay_exact': True, 'result': result,
                       'train_and_select_evaluation_seconds': sum(row['seconds'] for row in history),
                       'data_wait_seconds': sum(row['data_wait_seconds'] for row in history),
                       'peak_cuda_bytes': max(row['peak_cuda_bytes'] for row in history)})
        del model
        gc.collect()
        torch.cuda.empty_cache()
    effects = []
    for path in (shared.STATE / 'decisions').glob('*_vs_*.json'):
        value = shared.load(path)
        effects.append({'name': value['name'], 'parent': value['parent'], 'fold': value['fold'],
                        **value['effects'], 'supported_in_scope': value['supported_in_scope'], 'state_sensitive': value['state_sensitive']})
    shared.table(shared.STATE / 'synthesis/parameter_effect_map.csv', effects)
    shared.table(shared.STATE / 'synthesis/resource_ledger.csv', [{key: value for key, value in row.items() if key != 'result'} for row in audits])
    report = ['# V20 完成报告', '', '本轮只使用普通权重，从零训练；未生成EMA/SWA或模型融合。', '',
              '固定35/40块比较；校准主比较仅40块。代理折为历史尺寸留出，不代表已核实的生成器留出，且已参与探索。', '',
              '## 完成范围', '', '核心4条训练已完成；实际训练总更新数：' + str(len(audits) * 7000) + '。9个基础BN校准状态及四格置换已完成。',
              '', '## 两折机制结果', '', '|候选|折|Δ U AUC|Δ U BA|Δ raw BA|有支持|', '|---|---|---:|---:|---:|---|']
    for effect in effects:
        report.append('|%s|%s|%+.4f|%+.4f|%+.4f|%s|' % (effect['name'], effect['fold'], effect['U_AUC'], effect['U_BA'], effect['raw_BA'], effect['supported_in_scope']))
    report.extend(['', '## 单模型候选', '', '未提交比赛前，本地改善不能视为已突破排行榜瓶颈。'])
    if not catalog:
        report.append('按预先规则无充分两折支持的正式候选，本轮不为凑数量生成提交文件。')
    for item in catalog:
        report.append('- ' + item['name'] + '：' + item['submission'])
    report.extend(['', '完整指标：synthesis/three_route_comparison.csv；负结果：synthesis/parameter_effect_map.csv。',
                   '曲线：figures；测试分布仅描述漂移：synthesis/test_distribution_by_branch.csv。',
                   'BN方差采用FP64加权Welford总体方差；仅改运行缓冲，参数哈希不变。事后校准继承原训练成本。',
                   'AE双视图与GN单视图更新数相同，计算与图像前向次数不同；不能当作等计算预算。',
                   '没有测试标签，两类测试召回及逐图纠错数未知。缺失状态保持为空。'])
    (shared.STATE / '完成报告.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    recalibrations = list((shared.STATE / 'derived').glob('*/block*.pt'))
    shared.save(shared.STATE / 'completion.json', {'completed_and_delivered': True, 'at': shared.timestamp(),
                'runs': audits, 'formal_updates': len(audits) * 7000, 'ordinary_only': True,
                'BN_recalibration_states': len(recalibrations), 'official_submissions': catalog, 'test_selection_used': False})
    shared.status('completed_and_delivered', runs=len(audits), updates=len(audits) * 7000)
    shared.event('completed_and_delivered', runs=len(audits), submissions=len(catalog))
    clear()

def queue():
    from normalization_v20.prepare import preflight
    from normalization_v20.analysis import four_cells, calibrations, conditional_calibrations
    preflight()
    stop = threading.Event()
    thread = threading.Thread(target=telemetry, args=(stop,), daemon=True)
    thread.start()
    try:
        shared.setup(17)
        four_cells()
        calibrations()
        conditional_calibrations()
        for name in ('AE_F128_s17', 'GN_F0_s17', 'GN_F1024_s17', 'GN_F128_s17'):
            train(name)
            fold = shared.configuration(name)['fold']
            evaluate_route(name, fold)
            if name.startswith('AE_'):
                compare_bootstrap(name, 'P00_F128', fold)
        for fold in ('F0', 'F1024'):
            evaluate_route('AE_' + fold, fold)
            compare_bootstrap('AE_' + fold, 'P00_' + fold, fold)
        confirmation()
        finish()
    finally:
        stop.set()
        thread.join(timeout=10)


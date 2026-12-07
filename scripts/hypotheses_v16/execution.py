import gc
from pathlib import Path

import numpy as np
import torch

from hypotheses_v16 import common as shared
from hypotheses_v16.prepare import prepare
from hypotheses_v16.review import candidates, compare, deliver, geometry, reference_prediction, review, submission, transfer_report
from hypotheses_v16.runner import train
from pyramid_v14.review import fuse


MAIN = ('F_S', 'F_B', 'N_D1', 'G1', 'G2')


def receipt(stage, **values):
    shared.save(shared.STATE / f'stage_{stage}/result.json', {'completed': True, 'at': shared.timestamp(), **values})
    shared.event('stage_complete', stage=stage, **values)


def v15_supplement():
    path = shared.STATE / 'stage_R/result.json'
    if path.exists():
        return
    shared.require(shared.load(shared.previous.STATE / 'completion.json')['completed'], 'V15 incomplete')
    target = shared.role('target627')
    fit_ids = {row['image_id'] for row in shared.role('fit5946')}
    shared.require(not fit_ids & {row['image_id'] for row in target}, 'Supplement target leakage')
    result = []
    for block in (35, 40):
        for condition in ('A_raw', 'A_pre420', 'A_mid420') + shared.BOUNDARIES[:4]:
            values = {}
            for variant in ('T_B1', 'T_E0', 'T_E1'):
                saved = shared.previous.STATE / f'transfer/{variant}/raw_block{block:03d}/{condition}.csv'
                values[variant] = shared.numeric(shared.read_rows(saved))
            systems = {'T_B1': values['T_B1'], 'T_B1_T_E0_equal': fuse(values['T_B1'], values['T_E0']),
                       'T_B1_T_E1_equal': fuse(values['T_B1'], values['T_E1'])}
            for name, rows in systems.items():
                shared.table(shared.STATE / f'V15_supplement/{name}/block{block:03d}/{condition}.csv', rows)
                result.append({'system': name, 'block': block, 'condition': condition, **shared.metrics(rows)})
    shared.table(shared.STATE / 'V15_supplement/target_fusion_summary.csv', result)
    shared.save(shared.STATE / 'V15_supplement/receipt.json', {'all_components_fit5946': True, 'target_overlap': 0,
                'posthoc_development_analysis': True, 'target_used_for_selection': False, 'test_images_inferred': 0})
    priorities = []
    for system in ('FR18_equal', 'single'):
        path = shared.previous.STATE / f'delivery/B1/raw_block039/submission_V15_B1_raw_block039_{system}_s17.csv'
        shared.require(path.exists(), 'V15 priority submission missing')
        priorities.append({'priority': len(priorities) + 1, 'variant': 'B1', 'block': 39, 'system': system,
                           'submission': str(path.relative_to(shared.ROOT)), 'sha256': shared.digest(path), 'competition_score': None,
                           'selection_frozen_before_new_test': True})
    shared.table(shared.STATE / 'V15_supplement/priority_submissions.csv', priorities)
    receipt('R', V15_completed=True, target_fusion_all_components_isolated=True, EMA=False)


def run_main(variant):
    train(variant)
    review(variant)
    if variant.startswith('G'):
        for block in sorted({35, 40} | {row['block'] for row in candidates(variant)}):
            geometry(variant, block)


def geometry_gate():
    path = shared.STATE / 'decisions/geometry_transfer.json'
    if path.exists():
        return shared.load(path)['start']
    statistics = []
    for variant in ('G1', 'G2'):
        history = shared.load(shared.run_path(variant) / 'history.json')
        selected = [row for row in history if row['block'] in (35, 40)]
        statistics.append({'variant': variant, 'mean_BA': float(np.mean([row['selection']['balanced_accuracy'] for row in selected])),
                           'mean_AUC': float(np.mean([row['selection']['auc'] for row in selected]))})
    start = any(row['mean_BA'] >= .85 or row['mean_AUC'] >= .90 for row in statistics)
    shared.freeze(path, {'start': start, 'work': ['T_G1', 'T_G2'] if start else [], 'stats': statistics,
                  'both_runs_even_if_one_weaker': True, 'test_target_cal_used': False})
    return start


def run_transfer(variant, parent):
    train(variant)
    review(variant)
    transfer_report(variant, parent)
    for block in sorted({35, 40} | {row['block'] for row in candidates(variant)}):
        geometry(variant, block, target=True)


def isolated_architecture_systems(work):
    summaries = []
    for block in (35, 40):
        for variant in work:
            if variant.startswith('T_G'):
                continue
            for condition in ('A_raw', 'A_pre420', 'A_mid420'):
                rows = reference_prediction(variant, block, shared.role('target627'), condition)
                partner = reference_prediction('T_B1', block, shared.role('target627'), condition)
                combined = fuse(rows, partner)
                shared.table(shared.STATE / f'isolated_systems/{variant}/block{block:03d}/{condition}.csv', combined)
                summaries.append({'expert': variant, 'block': block, 'condition': condition, **shared.metrics(combined)})
    if summaries:
        shared.table(shared.STATE / 'isolated_systems/summary.csv', summaries)
    else:
        shared.save(shared.STATE / 'isolated_systems/receipt.json', {'architecture_transfer_triggered': False, 'systems': 0})


def final_delivery():
    if (shared.STATE / 'completion.json').exists():
        return
    shared.freeze(shared.STATE / 'decisions/test_start.json', {'main': list(MAIN), 'all_transfer_choices_frozen': True, 'EMA': False})
    capacity = shared.load(shared.STATE / 'decisions/F_B_vs_F_S.json')
    if capacity['continue']:
        source = shared.STATE / 'combination'
        process_block = 39
        expert_block = next(row['block'] for row in candidates('F_B') if 'native_BCE_best' in row['roles'])
        shared.freeze(source / 'freeze.json', {'B1_block': process_block, 'F_B_block': expert_block, 'weights': [.5, .5], 'threshold': .5,
                      'representative_rule': 'Native BCE role before new test', 'test_used_for_selection': False})
    for variant in MAIN:
        deliver(variant)
    if capacity['continue']:
        summaries = []
        for role, filename in [('dev', 'dev1200.csv'), ('test', 'test_predictions.csv')]:
            first = shared.numeric(shared.read_rows(shared.previous.STATE / f'delivery/B1/raw_block{process_block:03d}/{filename}'))
            second = shared.numeric(shared.read_rows(shared.STATE / f'delivery/F_B/raw_block{expert_block:03d}/{filename}'))
            combined = fuse(first, second)
            shared.table(source / (role + '_predictions.csv'), combined)
            summaries.append({'role': role, **(shared.metrics(combined) if role == 'dev' else submission(source / 'submission_V16_B1_F_B_equal_s17.csv', combined))})
        shared.table(source / 'summary.csv', summaries)
    output = []
    for variant in MAIN:
        for item in candidates(variant):
            folder = shared.STATE / f"delivery/{variant}/raw_block{item['block']:03d}"
            native = shared.numeric(shared.read_rows(folder / 'dev1200.csv'))
            test = shared.numeric(shared.read_rows(folder / 'test_predictions.csv'))
            output.append({'variant': variant, 'block': item['block'], 'roles': ','.join(item['roles']),
                           **shared.metrics(native), 'test_predicted_AI': sum(row['prediction'] for row in test),
                           'checkpoint_sha256': item['checkpoint_sha256'], 'competition_accuracy': None})
    shared.table(shared.STATE / 'selected_candidates.csv', output)
    template = [row['image_id'] for row in shared.read_rows(shared.base.bridge.current.DATA / 'sample_submission.csv')]
    proofs = []
    for path in sorted(shared.STATE.rglob('submission_V16_*.csv')):
        rows = shared.read_rows(path)
        shared.require(len(rows) == 1000 and [row['image_id'] for row in rows] == template and all(row['label'] in ('0', '1') for row in rows), 'Final submission format mismatch')
        proofs.append({'path': str(path.relative_to(shared.ROOT)), 'sha256': shared.digest(path), 'predicted_AI': sum(int(row['label']) for row in rows)})
    shared.save(shared.STATE / 'final_submission_audit.json', {'passed': True, 'files': proofs, 'automatic_upload': False})
    completed = [folder.name for folder in (shared.ROOT / 'runs').glob('V16_*_s17') if (folder / 'result.json').exists()]
    preflight = shared.load(shared.STATE / 'checks/training_preflight.json')
    shared.save(shared.STATE / 'resource_accounting.json', {'formal_updates': 7000 * len(completed), 'completed_runs': completed,
                'discarded_preflight_updates': preflight['discarded_optimizer_updates'], 'EMA_updates': 0,
                'implementation_failure': shared.load(shared.STATE / 'implementation_repair.json'),
                'includes_evaluation_cost': 'Block seconds include train/checkpoint/development; replay/transfer/test separate'})
    lines = ['# V16结果与冻结候选', '', '已测比赛最好仍S784=0.784，本轮未自动上传。全部普通权重。', '',
             '|模型|块|候选角色|dev1200 Accuracy|BCE|测试预测AI|', '|---|---:|---|---:|---:|---:|']
    lines += [f"|{row['variant']}|{row['block']}|{row['roles']}|{row['accuracy']:.2%}|{row['bce']:.5f}|{row['test_predicted_AI']}|" for row in output]
    shared.write_text(shared.STATE / '完整结果与候选.md', '\n'.join(lines) + '\n')
    from hypotheses_v16.reporting import synthesize
    synthesize()
    shared.save(shared.STATE / 'completion.json', {'completed': True, 'at': shared.timestamp(), 'completed_runs': completed,
                'formal_updates': 7000 * len(completed), 'new_competition_score': None, 'known_best': .784, 'EMA_states_created': 0,
                'automatic_upload': False, 'full8000_started': False, 'submission_files': len(proofs)})
    receipt('F', completed_runs=completed, submission_files=len(proofs), EMA=False)


def queue():
    v15_supplement()
    prepare()
    for variant in ('F_S', 'F_B'):
        run_main(variant)
    capacity = compare('F_B', 'F_S')
    receipt('A', capacity_continue=capacity['continue'])
    run_main('N_D1')
    delayed = compare('N_D1', 'B1')
    receipt('B', delayed_continue=delayed['continue'])
    for variant in ('G1', 'G2'):
        run_main(variant)
    compare('G1', 'B1')
    compare('G2', 'G1')
    start_geometry = geometry_gate()
    receipt('C', geometry_transfer=start_geometry)
    work = [('T_G1', 'T_B1'), ('T_G2', 'T_G1')] if start_geometry else []
    if capacity['continue']:
        work.extend([('T_F_S', None), ('T_F_B', 'T_F_S')])
    if delayed['continue']:
        work.append(('T_N_D1', 'T_B1'))
    shared.freeze(shared.STATE / 'decisions/transfer_queue.json', {'work': [{'variant': name, 'parent': parent} for name, parent in work],
                  'selection_before_target_and_test': True})
    for variant, parent in work:
        run_transfer(variant, parent)
    isolated_architecture_systems([name for name, parent in work])
    receipt('E', transfer_runs=[name for name, parent in work])
    final_delivery()

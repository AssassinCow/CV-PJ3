import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from domain_v15 import common as shared
from domain_v15.decisions import choose_processing, compare, smoothing_gate
from domain_v15.diagnostics import stage_a
from domain_v15.prepare import prepare
from domain_v15.review import calibrate, candidates, deliver, reference_prediction, review, submission, transfer_report
from domain_v15.runner import train
from pyramid_v14.review import fuse


def stage_receipt(stage, **values):
    shared.save(shared.STATE / ('stage_' + stage) / 'result.json', {'completed': True, 'at': shared.timestamp(), **values})
    shared.status('stage_complete', stage=stage, **values)
    shared.event('stage_complete', stage=stage, **values)


def stage_b():
    if (shared.STATE / 'stage_B/result.json').exists():
        return
    for variant in ('B1', 'B2'):
        train(variant)
        review(variant)
    if shared.load(shared.STATE / 'decisions/B3_start.json')['start']:
        train('B3')
        review('B3')
        compare('B3', 'B1')
    parent = choose_processing()
    stage_receipt('B', processing_parent=parent, test_predictions_used=False)


def native_candidate(variant):
    return next(row for row in candidates(variant) if 'native_BCE_best' in row['roles'])


def stage_c():
    if (shared.STATE / 'stage_C/result.json').exists():
        return
    parent = shared.processing_parent()
    calibrate('B0', 40)
    for variant in ('B1', 'B2'):
        calibrate(variant, native_candidate(variant)['block'])
    smoothing_started = smoothing_gate(parent)
    if smoothing_started:
        train('C1')
        review('C1')
        compare('C1', parent)
        calibrate('C1', native_candidate('C1')['block'])
    stage_receipt('C', smoothing_started=smoothing_started, calibration_deployed=False)


def stage_d():
    if (shared.STATE / 'stage_D/result.json').exists():
        return
    decisions = []
    for variant, parent in [('E0', shared.processing_parent()), ('E1', 'E0'), ('E2', 'E0')]:
        train(variant)
        review(variant)
        decisions.append(compare(variant, parent, exploration=True))
    supported = {row['candidate']: row for row in decisions if row['continue']}
    priority = ('E1', 'E2', 'E0')
    selected = next((name for name in priority if name in supported and supported[name]['mechanism_supported']), None)
    selected = selected or next((name for name in priority if name in supported), None)
    shared.freeze(shared.STATE / 'decisions/representation_choice.json', {'selected': selected,
                  'priority': list(priority), 'mechanism_before_system': True, 'test_target_cal_used': False,
                  'at': shared.timestamp()})
    stage_receipt('D', selected_representation=selected, test_predictions_used=False)


def stage_e():
    if (shared.STATE / 'stage_E/result.json').exists():
        return
    processing = shared.processing_parent()
    selected = shared.load(shared.STATE / 'decisions/representation_choice.json')['selected']
    work = []
    if processing != 'B0':
        work.append(('T_' + processing, 'D0'))
    if selected == 'E0':
        work.append(('T_E0', 'D0' if processing == 'B0' else 'T_' + processing))
    elif selected:
        work.extend([('T_E0', None), ('T_' + selected, 'T_E0')])
    shared.freeze(shared.STATE / 'decisions/transfer_queue.json', {'work': [{'variant': variant, 'parent': parent} for variant, parent in work],
                  'selection_before_target_and_new_test': True, 'at': shared.timestamp()})
    for variant, parent in work:
        train(variant)
        review(variant)
        transfer_report(variant, parent)
        calibrate(variant, native_candidate(variant)['block'])
    stage_receipt('E', transfer_variants=[variant for variant, parent in work], target_used_for_selection=False)


def combine_representatives():
    processing = shared.processing_parent()
    expert = shared.load(shared.STATE / 'decisions/representation_choice.json')['selected']
    if processing == 'B0' or expert is None:
        shared.freeze(shared.STATE / 'combination/decision.json', {'start': False, 'reason': 'Both processing and representation support required'})
        return
    process_block = native_candidate(processing)['block']
    expert_block = native_candidate(expert)['block']
    shared.freeze(shared.STATE / 'combination/decision.json', {'start': True, 'processing': processing, 'processing_block': process_block,
                  'expert': expert, 'expert_block': expert_block, 'weights': [1 / 3] * 3, 'threshold': .5,
                  'representative_rule': 'Already frozen native selection600 BCE role for each recipe', 'test_used': False})
    from evidence_v9_existing import location
    destination = shared.STATE / 'combination'
    summary = []
    for role in ('dev', 'test'):
        file = 'dev1200.csv' if role == 'dev' else 'test_predictions.csv'
        first = shared.numeric(shared.read_rows(shared.STATE / f'delivery/{processing}/raw_block{process_block:03d}/{file}'))
        second = shared.numeric(shared.read_rows(location('FR18', 'dev' if role == 'dev' else 'test')))
        third = shared.numeric(shared.read_rows(shared.STATE / f'delivery/{expert}/raw_block{expert_block:03d}/{file}'))
        combined = fuse(third, fuse(first, second), 1 / 3)
        shared.table(destination / (role + '_predictions.csv'), combined)
        if role == 'dev':
            summary.append({'role': role, **shared.metrics(combined)})
        else:
            proof = submission(destination / 'submission_V15_processing_FR18_expert_equal_s17.csv', combined)
            summary.append({'role': role, **proof})
    shared.table(destination / 'summary.csv', summary)


def stage_f():
    if (shared.STATE / 'completion.json').exists():
        return
    shared.verify_stage('training')
    main = [name for name in ('B1', 'B2', 'B3', 'C1', 'E0', 'E1', 'E2') if (shared.run_path(name) / 'result.json').exists()]
    shared.freeze(shared.STATE / 'decisions/test_delivery_start.json', {'main_variants': main,
                  'all_training_and_target_choices_completed': True, 'at': shared.timestamp(), 'EMA': False})
    for variant in main:
        deliver(variant)
    combine_representatives()
    completed = [path.parent.name for path in (shared.ROOT / 'runs').glob('V15_*/result.json')]
    catalog = shared.read_rows(shared.STATE / 'submission_catalog.csv')
    official = [row['image_id'] for row in shared.read_rows(shared.base.bridge.current.DATA / 'sample_submission.csv')]
    for row in catalog:
        path = shared.ROOT / row['submission']
        values = shared.read_rows(path)
        shared.require(shared.digest(path) == row['sha256'] and len(values) == 1000 and [item['image_id'] for item in values] == official
                       and set(item['label'] for item in values) <= {'0', '1'}, 'Final submission format/hash mismatch')
    selected = []
    for variant in main:
        for item in candidates(variant):
            folder = shared.STATE / f"delivery/{variant}/raw_block{item['block']:03d}"
            native = shared.numeric(shared.read_rows(folder / 'dev1200.csv'))
            values = shared.numeric(shared.read_rows(folder / 'test_predictions.csv'))
            selected.append({'variant': variant, 'block': item['block'], 'roles': ','.join(item['roles']),
                             **shared.metrics(native), 'test_predicted_AI': sum(row['prediction'] for row in values),
                             'checkpoint_sha256': item['checkpoint_sha256'], 'competition_accuracy': None})
    shared.table(shared.STATE / 'selected_candidates.csv', selected)
    formal = 7000 * len(completed)
    accounting = shared.load(shared.STATE / 'resource_accounting.json')
    accounting.update(formal_updates=formal, completed_variants=completed, ordinary_weights_only=True, EMA_updates=0)
    shared.save(shared.STATE / 'resource_accounting.json', accounting)
    lines = ['# V15阶段执行完成', '', '比赛参照仍S784=0.784，本轮未自动上传，未知比赛成绩不记为0。', '',
             '|模型|块|候选角色|原图Accuracy|BCE|测试预测AI|', '|---|---:|---|---:|---:|---:|']
    lines += [f"|{row['variant']}|{row['block']}|{row['roles']}|{row['accuracy']:.2%}|{row['bce']:.5f}|{row['test_predicted_AI']}|" for row in selected]
    lines += ['', '处理父配方：' + shared.processing_parent(),
              '表征代表：' + str(shared.load(shared.STATE / 'decisions/representation_choice.json')['selected']),
              '', '全部普通权重，无EMA；目标/校准不参与选点，测试推理在训练追加与迁移对象确定后进行。',
              '阶段A因素表、条件决定、校准诊断、留出×处理结果与逐图文件均保留。']
    shared.write_text(shared.STATE / '完整结果与候选.md', '\n'.join(lines) + '\n')
    result = {'completed': True, 'at': shared.timestamp(), 'completed_runs': completed, 'formal_updates': formal,
              'main_variants': main, 'submission_files': len(catalog), 'EMA_states_created': 0, 'new_competition_score': None,
              'known_best_score': .784, 'automatic_upload': False, 'full8000_training_started': False}
    shared.save(shared.STATE / 'completion.json', result)
    stage_receipt('F', **{key: value for key, value in result.items() if key not in ('completed', 'at')})


def queue():
    stage_a()
    prepare()
    stage_b()
    stage_c()
    stage_d()
    stage_e()
    stage_f()

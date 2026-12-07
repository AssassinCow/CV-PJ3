import gc
import time

import torch

from history_control_v22 import common as shared
from history_control_v22 import decisions
from history_control_v22.bootstrap import contrast
from history_control_v22.preflight import freeze_training, run as preflight
from history_control_v22.prepare import stage_a
from history_control_v22.training import tail_replay, train


def full(identity, name, recipe, schedule, seed):
    shared.mark_task(identity, 'running', name=name)
    train(shared.configuration(name, recipe, schedule, seed))
    shared.mark_task(identity, 'completed', name=name)


def execute(preflight_only=False):
    stage_a()
    preflight()
    from history_control_v22 import delivery
    freeze_training()
    execution_plan = shared.load(shared.QUEUE)
    execution_plan.update(status='authorized_running', runner_implemented=True, scope='authorized_execution',
                          authorized_at=shared.timestamp())
    if not (shared.STATE / 'execution_plan.json').exists():
        shared.save(shared.STATE / 'execution_plan.json', execution_plan)
    if preflight_only:
        return
    for seed in (17, 29):
        parent = f'V22_M_OLD_s{seed}'
        name = f'V22_M_TC_s{seed}'
        full(f'B_OLD{seed}', parent, 'M', 'OLD', seed)
        tail_replay(parent)
        shared.mark_task(f'B_TC{seed}', 'running', name=name)
        train(shared.configuration(name, 'M', 'TC', seed, parent))
        shared.mark_task(f'B_TC{seed}', 'completed', name=name)
    schedule = decisions.select_schedule()['selected']
    parent = f'V22_M_{schedule}_s17'
    reports = []
    for recipe in ('NR', 'GE'):
        name = f'V22_{recipe}_s17'
        full(f'C_{recipe}17', name, recipe, schedule, 17)
        report = decisions.compare(name, parent, recipe)
        shared.freeze(shared.STATE / 'decisions' / (recipe + '.json'), report)
        contrast([name, parent], [1, -1], shared.STATE / 'confirmation' / (recipe + '_paired_bootstrap.csv'))
        reports.append(report)
        shared.event('processing_evaluated', recipe=recipe, eligible=report['eligible'], scope=report['scope'],
                     core_BA_delta=report['delta']['core_BA'], guards=report['guards'])
    if all(report['eligible'] for report in reports):
        independent = decisions.ranking(reports)
        shared.freeze(shared.STATE / 'decisions/combination_parent.json', independent)
        name = 'V22_NR_GE_s17'
        full('D_COMB17', name, 'NR_GE', schedule, 17)
        report = decisions.compare(name, independent['candidate'], 'NR_GE')
        vs_m = decisions.compare(name, parent, 'NR_GE')
        report['M_protection_report'] = vs_m
        report['eligible'] = report['eligible'] and vs_m['protected']
        if not report['eligible']:
            report['scope'] = 'not_eligible'
        shared.freeze(shared.STATE / 'decisions/NR_GE.json', report)
        reports.append(report)
        contrast([name, independent['candidate']], [1, -1], shared.STATE / 'confirmation/NR_GE_vs_best_paired_bootstrap.csv')
        contrast([name, 'V22_NR_s17', 'V22_GE_s17', parent], [1, -1, -1, 1],
                 shared.STATE / 'confirmation/interaction_paired_bootstrap.csv')
    else:
        shared.mark_task('D_COMB17', 'skipped', reason='NR and GE did not both meet registered continuation rules')
    winner = decisions.ranking(reports)
    shared.freeze(shared.STATE / 'decisions/processing_winner.json', {'winner': winner, 'reports': reports,
                  'selected_before_seed29_and_cal': True, 'test_predictions_used': False})
    confirmation = None
    if winner:
        recipe = winner['recipe']
        name = f'V22_{recipe}_s29'
        shared.freeze(shared.STATE / 'confirmation/seed29_frozen_protocol.json', {'candidate': name, 'recipe': recipe,
                      'schedule': schedule, 'path': winner['scope'], 'improving_targets': winner['improving_targets'],
                      'comparator': f'V22_M_{schedule}_s29', 'seed17_is_deployment_seed': True})
        full('D_CONFIRM29', name, recipe, schedule, 29)
        confirmation = decisions.confirm_seed29(winner, name, f'V22_M_{schedule}_s29')
    else:
        shared.mark_task('D_CONFIRM29', 'skipped', reason='No eligible processing candidate')
    shared.mark_task('E', 'running')
    delivery.deliver(schedule, parent, winner, confirmation, reports)
    shared.mark_task('E', 'completed')
    shared.status('completed', completion=str(shared.STATE / 'completion.json'))
    shared.event('queue_complete', completion=str(shared.STATE / 'completion.json'))

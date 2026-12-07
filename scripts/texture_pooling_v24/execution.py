import gc

import torch

from texture_pooling_v24 import common as shared
from texture_pooling_v24 import decisions, delivery, diagnostics, preflight
from texture_pooling_v24.evaluation import evaluate_saved, paired_bootstrap, reference_predictions
from texture_pooling_v24.models import load_run
from texture_pooling_v24.training import train


def evaluated_report(seed, role='select600'):
    reference_predictions(seed, role)
    path = shared.STATE / 'decisions' / role / f'seed{seed}.json'
    if path.exists():
        return shared.load(path)
    report = decisions.compare(seed, role)
    shared.freeze(path, report)
    for observation in report['observations']:
        paired_bootstrap(report['candidate'], observation['reference'], role)
    shared.event('candidate_evaluated', seed=seed, role=role, status=report['status'], signal=report['signal'])
    return report


def execute(command='queue'):
    result = diagnostics.run()
    if command == 'diagnostics':
        shared.status('diagnostics_complete', passed=result['passed'])
        return
    if not result['passed']:
        shared.freeze(shared.STATE / 'completion.json', {'protocol': 'PJ3-V24.1', 'completed': True,
                      'stop_reason': 'pre_registered_texture_diagnostic_failed', 'formal_updates': 0,
                      'engineering_updates': shared.budget()['engineering_updates'], 'at': shared.timestamp(),
                      'EMA_created': False, 'training_started': False, 'automatic_retuning': False})
        shared.status('completed', stop_reason='texture_diagnostic_failed', formal_updates=0)
        return
    preflight.run()
    shared.freeze_training()
    if command == 'preflight':
        shared.status('preflight_complete')
        return
    if not (shared.STATE / 'execution_plan.json').exists():
        shared.freeze(shared.STATE / 'execution_plan.json', {**shared.load(shared.QUEUE), 'status': 'authorized_running',
                      'runner_implemented': True, 'authorized_at': shared.timestamp()})
    runs = shared.load(shared.QUEUE)['runs']
    for run in runs:
        if run['tier'] == 'core':
            shared.task(run['id'], 'running')
            train(run)
            shared.task(run['id'], 'completed')
    report17 = evaluated_report(17)
    seeds = [17]
    confirmation = None
    if report17['eligible']:
        shared.freeze(shared.STATE / 'confirmation/seed29_frozen_protocol.json',
                      {'signal': report17['signal'], 'both_or_neither': True, 'before_cal_and_test': True})
        for run in runs:
            if run['tier'] == 'conditional_pair':
                shared.task(run['id'], 'running')
                train(run)
                shared.task(run['id'], 'completed')
        confirmation = decisions.confirmation(report17, evaluated_report(29))
        seeds.append(29)
    else:
        for run in runs:
            if run['tier'] == 'conditional_pair':
                shared.task(run['id'], 'skipped', reason='seed17_protection_or_signal_not_satisfied')
    shared.freeze(shared.STATE / 'decisions/confirmation_complete.json', {'completed_seeds': seeds,
                  'confirmation': confirmation, 'frozen_signal': report17['signal']})
    cal_reports = []
    for seed in seeds:
        for kind in ('RP_RAND', 'RP_CONTRAST'):
            for block in (35, 40):
                shared.check_pause()
                name = f'V24_{kind}_s{seed}'
                model, config = load_run(name, block)
                evaluate_saved(model, shared.run_path(name), block, role='cal600')
                del model
                gc.collect()
                torch.cuda.empty_cache()
        cal_reports.append(evaluated_report(seed, 'cal600'))
    cal_report = decisions.delayed_review(report17, confirmation, cal_reports)
    shared.freeze(shared.STATE / 'decisions/cal600_review.json', cal_report)
    for role in ('select600', 'cal600'):
        delivery.mechanism(role)
    final = delivery.freeze_final(report17, confirmation, cal_report)
    catalog = delivery.export(final)
    delivery.finish(report17, confirmation, cal_report, catalog, seeds)

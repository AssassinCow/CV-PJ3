import gc

import torch

from complementary_residual_v23 import common as shared
from complementary_residual_v23 import decisions, delivery
from complementary_residual_v23.evaluation import evaluate_saved, paired_bootstrap, reference_predictions
from complementary_residual_v23.models import load_run
from complementary_residual_v23.preflight import run as preflight
from complementary_residual_v23.training import train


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


def execute():
    preflight()
    shared.freeze_training()
    if not (shared.STATE / 'execution_plan.json').exists():
        snapshot = shared.load(shared.QUEUE)
        snapshot.update(status='authorized_running', scope='authorized_execution', runner_implemented=True,
                        authorized_at=shared.timestamp(), source_queue_sha256=shared.digest(shared.QUEUE))
        shared.save(shared.STATE / 'execution_plan.json', snapshot)
    runs = shared.load(shared.QUEUE)['runs']
    for run in runs:
        if run['tier'] != 'core':
            continue
        shared.task(run['id'], 'running')
        train(run)
        shared.task(run['id'], 'completed')
    report17 = evaluated_report(17)
    confirmation = None
    completed_seeds = [17]
    if report17['eligible']:
        shared.freeze(shared.STATE / 'confirmation/seed29_frozen_protocol.json',
                      {'signal': report17['signal'], 'both_or_neither': True, 'before_cal_and_test': True})
        for run in runs:
            if run['tier'] == 'conditional_pair':
                shared.task(run['id'], 'running')
                train(run)
                shared.task(run['id'], 'completed')
        report29 = evaluated_report(29)
        confirmation = decisions.confirmation(report17, report29)
        completed_seeds.append(29)
    else:
        for run in runs:
            if run['tier'] == 'conditional_pair':
                shared.task(run['id'], 'skipped', reason='seed17 continuation criteria not satisfied')
    shared.freeze(shared.STATE / 'decisions/confirmation_complete.json',
                  {'completed_seeds': completed_seeds, 'confirmation': confirmation, 'seed17_signal': report17['signal']})
    cal_reports = []
    for seed in completed_seeds:
        for kind in ('C_DUP', 'C_COMP'):
            name = f'V23_{kind}_s{seed}'
            for block in (35, 40):
                shared.check_pause()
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
    delivery.finish(report17, confirmation, cal_report, catalog, completed_seeds)

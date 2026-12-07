from collections import Counter
import gc
import json
from pathlib import Path
import shutil
import time

import numpy as np
from scipy.stats import kendalltau, spearmanr
import torch

from history_control_v22 import common as shared
from history_control_v22.evaluation import evaluate_saved
from history_control_v22.models import historical


ASSETS = (
    ('FS40', .773, 'V16_F_S_s17', 40, 'ferret', 'native', 'median_BN'),
    ('B0_40', .766, 'P68_B0_s17', 40, 'npr', 'native', 'NPR_GN'),
    ('P3_34', .766, 'V11_P3_s17', 34, 'p3', 'native', 'NPR_GN'),
    ('P00_40', .752, 'V19_P00_s17', 40, 'v19', 'native', 'paired_BN'),
    ('AE_E40', .750, 'V19_P01_s17', 40, 'v19', 'encoded', 'paired_BN'),
    ('SN40', .749, 'V21_SN_F0_s17', 40, 'v21', 'native', 'split'),
    ('COV40', .740, 'V18_C_COV32_s17', 40, 'v18', 'native', 'statistical'),
    ('NM40', .740, 'V18_A_NM_s17', 40, 'v18', 'native', 'nearest_BN'),
    ('HMIX40', .736, 'V19_H_MIX_s17', 40, 'v19', 'native', 'statistical'),
    ('B1_39', .733, 'V15_B1_s17', 39, 'npr', 'native', 'NPR_GN'),
    ('FR18', .729, 'AM1R1_FR_ferretnet_S_median3_native512_J0_s17', 18, 'ferret', 'native', 'median_BN'),
    ('P10_38', .712, 'V19_P10_s17', 38, 'v19', 'native', 'paired_BN'),
    ('GN40', .702, 'V20_GN_F0_s17', 40, 'v20', 'native', 'group'),
    ('R0_40', None, 'V17_R0_s17', 40, 'ferret', 'native', 'geometry_reference'),
    ('BLR40', None, 'V18_B_LR_s17', 40, 'v18', 'native', 'schedule_reference'),
)


def asset_registry():
    result = []
    for name, score, run, block, family, branch, group in ASSETS:
        folder = shared.ROOT / 'runs' / run
        candidates = [folder / f'checkpoints/raw/block{block:03d}.pt',
                      folder / f'checkpoints/raw/epoch{block:03d}.pt',
                      folder / f'checkpoints/epoch{block:03d}.pt']
        existing = next((path for path in candidates if path.exists()), None)
        result.append({'name': name, 'reported_score': score, 'score_source': 'user-provided historical feedback',
                       'score_independently_fetched': False, 'run': 'runs/' + run, 'block': block,
                       'family': family, 'branch': branch, 'comparison_family': group,
                       'training_images': 5600 if name == 'FR18' else 6800,
                       'same_single_factor_cohort_claimed': False, 'include_correlation': score is not None,
                       'checkpoint': str(existing.relative_to(shared.ROOT)).replace('\\', '/') if existing else None,
                       'checkpoint_sha256': shared.digest(existing) if existing else None,
                       'status': 'available' if existing else 'missing_evidence',
                       'evaluation_batch_size': 4 if name == 'FR18' else 8})
    return result


def roles_and_contract():
    source = shared.ROOT / shared.load(shared.QUEUE)['roles']['source']
    rows_by_name = {}
    for name in ('fit6800', 'select600', 'cal600', 'dev1200', 'test1000'):
        origin = source / (name + '.csv')
        destination = shared.STATE / 'roles' / origin.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            shared.require(shared.digest(origin) == shared.digest(destination), 'Role identity differs')
        else:
            shutil.copyfile(origin, destination)
        rows_by_name[name] = shared.role(name)
    expected = {'fit6800': 6800, 'select600': 600, 'cal600': 600, 'dev1200': 1200, 'test1000': 1000}
    for name, count in expected.items():
        rows = rows_by_name[name]
        shared.require(len(rows) == len({row['image_id'] for row in rows}) == count, 'Role count mismatch')
        if name != 'test1000':
            shared.require(Counter(row['label'] for row in rows) == {'0': count // 2, '1': count // 2}, 'Role class balance')
    for first, second in (('fit6800', 'dev1200'), ('select600', 'cal600')):
        for field in ('image_id', 'pixel_sha256', 'group_id'):
            left = {row[field] for row in rows_by_name[first] if row.get(field)}
            right = {row[field] for row in rows_by_name[second] if row.get(field)}
            shared.require(not left & right, 'Role overlap on ' + field)
    shared.require({row['image_id'] for row in rows_by_name['dev1200']} ==
                   {row['image_id'] for row in rows_by_name['select600'] + rows_by_name['cal600']}, 'Development union differs')
    paths = [shared.PLAN, shared.QUEUE] + sorted((shared.STATE / 'roles').glob('*.csv'))
    paths += [Path(__file__).with_name(name + '.py') for name in ('common', 'data', 'evaluation', 'models', 'prepare')]
    contract_path = shared.STATE / 'contracts/stage_A.json'
    contract = {'protocol': 'PJ3-V22.2', 'freeze_before_new_inference': True,
                   'source_hashes': {str(path.relative_to(shared.ROOT)): shared.digest(path) for path in paths},
                   'evaluation_core': list(shared.CORE), 'evaluation_targets': {key: list(value) for key, value in shared.TARGETS.items()},
                   'no_leaderboard_fitting': True}
    if contract_path.exists() and shared.load(contract_path) != contract:
        old_contract = shared.load(contract_path)
        changed = [name for name, value in contract['source_hashes'].items()
                   if old_contract['source_hashes'].get(name) != value]
        inferred = bool(list((shared.STATE / 'historical').glob('*/predictions/*/*.csv')))
        shared.require(not inferred or changed == [str(Path(__file__).relative_to(shared.ROOT))],
                       'Cannot amend frozen inference or panel sources')
        shared.freeze(shared.STATE / 'contracts/stage_A_revisions' / (shared.digest(contract_path) + '.json'),
                      shared.load(contract_path))
        shared.save(contract_path, contract)
        shared.event('engineering_metadata_repair', changed_sources=changed,
                     reason='reference branch filtering; inference/model/pixel sources unchanged' if inferred else 'logging keyword collision',
                     formal_training_updates=0)
    else:
        shared.freeze(contract_path, contract)
    registry = asset_registry()
    shared.freeze(shared.STATE / 'historical_feedback_registry.json', registry)
    shared.table(shared.STATE / 'historical_feedback_registry.csv', registry)
    shared.mark_task('A0', 'completed', available=sum(row['status'] == 'available' for row in registry), total=len(registry))
    return registry


def reference_predictions(asset):
    folder = shared.ROOT / asset['run']
    block = asset['block']
    patterns = [f'**/block{block:03d}.csv', f'**/epoch{block:03d}.csv']
    paths = [path for pattern in patterns for path in folder.glob(pattern)
             if any(part in ('select', 'dev') for part in path.relative_to(folder).parts)]
    references = {}
    for path in sorted(paths):
        branch_parts = set(path.relative_to(folder).parts) & {'native', 'encoded'}
        if branch_parts and asset['branch'] not in branch_parts:
            continue
        values = shared.read_rows(path)
        if not values or 'logit' not in values[0] or 'image_id' not in values[0]:
            continue
        for row in values:
            if row.get('condition', 'raw') in ('raw', 'A_raw', 'P0_RAW', 'native'):
                references[row['image_id']] = {'logit': float(row['logit']), 'source': str(path.relative_to(shared.ROOT))}
    return references


def replay_identity(asset, folder):
    rows = shared.numeric(shared.read_rows(folder / 'predictions/select600' / ('block%03d.csv' % asset['block'])))
    raw = [row for row in rows if row['condition'] == 'P0_RAW']
    reference = reference_predictions(asset)
    matched = [row for row in raw if row['image_id'] in reference]
    shared.require(len(matched) >= 64, 'Historical raw replay reference missing: ' + asset['name'])
    differences = [abs(row['logit'] - reference[row['image_id']]['logit']) for row in matched]
    flips = [row for row in matched if (row['logit'] >= 0) != (reference[row['image_id']]['logit'] >= 0)]
    boundary = [row['image_id'] for row in flips if max(abs(row['logit']), abs(reference[row['image_id']]['logit'])) <= 1e-4]
    report = {'images': len(matched), 'max_abs_logit_error': max(differences),
              'changed_predictions': len(flips), 'boundary_flip_ids': boundary,
              'source_files': sorted({reference[row['image_id']]['source'] for row in matched}),
              'passed': max(differences) <= 2e-4 and len(flips) == len(boundary)}
    shared.save(folder / 'raw_replay_identity.json', report)
    shared.require(report['passed'], 'Historical FP32 replay mismatch: ' + asset['name'])
    return report


def correlations(registry):
    records = []
    for asset in registry:
        summary_path = shared.STATE / 'historical' / asset['name'] / 'summary.json'
        if not summary_path.exists():
            continue
        values = shared.load(summary_path)['conditions']
        row = {'name': asset['name'], 'reported_score': asset['reported_score'],
               'comparison_family': asset['comparison_family'], 'include_correlation': asset['include_correlation']}
        for field in ('balanced_accuracy', 'auc', 'bce', 'real_recall', 'AI_recall'):
            row['core_' + field] = shared.macro(values, shared.CORE, field)
            row['rank_' + field] = shared.macro(values, shared.RANK, field)
            row['raw_' + field] = values['P0_RAW'][field]
            for condition in ('P1_J75', 'V17_R_mid'):
                row[condition + '_' + field] = values[condition][field]
        records.append(row)
    shared.table(shared.STATE / 'retrospective_panel_audit.csv', records)
    selected = [row for row in records if row['include_correlation']]
    statistics = []
    families = sorted({row['comparison_family'] for row in selected})
    for dropped in [None] + families:
        subset = [row for row in selected if row['comparison_family'] != dropped]
        for field in [key for key in selected[0] if key not in ('name', 'reported_score', 'comparison_family', 'include_correlation')]:
            values = [row[field] for row in subset]
            scores = [row['reported_score'] for row in subset]
            if len(subset) >= 3 and len(set(values)) > 1:
                rho = spearmanr(values, scores)
                tau = kendalltau(values, scores)
                statistics.append({'field': field, 'dropped_family': dropped, 'models': len(subset),
                                   'spearman': float(rho.statistic), 'spearman_p_descriptive': float(rho.pvalue),
                                   'kendall': float(tau.statistic), 'known_feedback_retrospective': True})
    shared.table(shared.STATE / 'retrospective_correlations.csv', statistics)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for axis, field in zip(axes, ('core_balanced_accuracy', 'core_auc')):
        for row in selected:
            axis.scatter(row[field], row['reported_score'], s=25)
            axis.annotate(row['name'], (row[field], row['reported_score']), fontsize=7)
        axis.set(xlabel=field, ylabel='Reported external accuracy', title='Retrospective; recipe fixed before replay')
        axis.grid(alpha=.2)
    figure.tight_layout()
    (shared.STATE / 'figures').mkdir(parents=True, exist_ok=True)
    for suffix in ('png', 'pdf'):
        figure.savefig(shared.STATE / 'figures' / ('historical_panel_scatter.' + suffix), dpi=180)
    plt.close(figure)
    return records


def stage_a():
    shared.check_pause()
    shared.setup(17)
    registry = roles_and_contract()
    shared.mark_task('A1', 'running')
    for asset in registry:
        shared.check_pause()
        if asset['status'] != 'available':
            continue
        folder = shared.STATE / 'historical' / asset['name']
        if (folder / 'summary.json').exists():
            continue
        shared.event('historical_replay_started', name=asset['name'], checkpoint=asset['checkpoint'])
        model, config = historical(asset)
        conditions = ('P0_RAW',) + shared.RANK
        if asset['name'] == 'R0_40':
            conditions += ('V17_C_mid',)
        started = time.perf_counter()
        values = evaluate_saved(model, folder, asset['block'], conditions=conditions,
                                branch=asset['branch'], batch_size=asset['evaluation_batch_size'])
        replay = replay_identity(asset, folder)
        shared.save(folder / 'summary.json', {'asset': asset, 'conditions': values, 'replay': replay,
                                            'seconds': time.perf_counter() - started})
        del model
        gc.collect()
        torch.cuda.empty_cache()
        shared.event('historical_replay_complete', name=asset['name'], core_BA=shared.macro(values, shared.CORE, 'balanced_accuracy'),
                     core_AUC=shared.macro(values, shared.CORE, 'auc'))
    records = correlations(registry)
    shared.mark_task('A1', 'completed', historical_models=len(records), training_updates=0,
                     correlation_is_not_a_training_gate=True)
    shared.event('stage_A_complete', historical_models=len(records))

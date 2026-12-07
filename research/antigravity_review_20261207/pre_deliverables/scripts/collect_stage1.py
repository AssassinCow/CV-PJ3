from collections import Counter
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path

os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')

from PIL import Image
from scipy.stats import spearmanr
import torch


ROOT = Path(__file__).resolve().parents[4]
DESTINATION = Path(__file__).resolve().parents[1]
EVIDENCE = DESTINATION / 'evidence'
SOURCES = {}


def tracked(relative, purpose):
    path = ROOT / relative
    if not path.exists():
        return path
    key = str(path.relative_to(ROOT)).replace('\\', '/')
    with path.open('rb') as stream:
        checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
    SOURCES[key] = {'path': key, 'sha256': checksum, 'bytes': path.stat().st_size,
                    'purpose': purpose, 'modified_in_stage1': False}
    return path


def read_json(relative, purpose='structured evidence'):
    return json.loads(tracked(relative, purpose).read_text(encoding='utf-8'))


def read_csv(relative, purpose='saved table'):
    with tracked(relative, purpose).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(filename, records):
    fields = list(dict.fromkeys(field for record in records for field in record))
    with (EVIDENCE / filename).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def checkpoint_metadata(relative, expected=None):
    path = tracked(relative, 'CPU checkpoint metadata and state tensor shapes; no model construction')
    if not path.exists():
        return {'checkpoint_exists': False, 'checkpoint_expected_sha256': expected or ''}
    saved = torch.load(path, map_location='cpu', weights_only=False)
    state = saved.get('model', saved.get('state_dict', {}))
    parameter_count = sum(value.numel() for name, value in state.items()
                          if isinstance(value, torch.Tensor)
                          and not name.endswith(('running_mean', 'running_var', 'num_batches_tracked')))
    current = SOURCES[str(path.relative_to(ROOT)).replace('\\', '/')]['sha256']
    result = {'checkpoint_exists': True, 'checkpoint_sha256': current,
              'checkpoint_hash_matches_registry': current == expected if expected else '',
              'checkpoint_kind': saved.get('kind', 'ordinary_model_state; kind absent'),
              'state_parameter_elements_excluding_BN_buffers': parameter_count,
              'saved_block': saved.get('block', saved.get('epoch', '')),
              'saved_global_step': saved.get('global_step', saved.get('step', '')),
              'checkpoint_metadata_keys': '|'.join(saved), 'selected_state_key': 'model' if 'model' in saved else 'state_dict'}
    del saved
    return result


def main():
    torch.set_num_threads(1)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    registry = read_csv('research/history_control_v22_20261206/historical_feedback_registry.csv')
    model_rows = []
    for entry in registry:
        if entry['include_correlation'] != 'True':
            continue
        name = entry['name']
        config_path = entry['run'] + '/config.json'
        config = read_json(config_path, 'training configuration')
        model_rows.append({'model_id': name, 'run': entry['run'].removeprefix('runs/'),
            'model_scope': 'single', 'training_images': int(entry['training_images']), 'seed': config.get('seed', 17),
            'block_or_epoch': int(entry['block']), 'branch': entry['branch'], 'threshold': config.get('threshold', 0.5),
            'reported_external_accuracy': float(entry['reported_score']), 'external_score_status': 'reported_not_live_verified',
            'external_score_source': 'research/history_control_v22_20261206/historical_feedback_registry.csv',
            'source_kind': entry['score_source'], 'checkpoint': entry['checkpoint'], 'config_path': config_path,
            'comparison_scope': 'to_be_classified_in_claim_map',
            'historical_training_config_contains_EMA': bool(config.get('EMA', False)),
            **checkpoint_metadata(entry['checkpoint'], entry['checkpoint_sha256'])})
    feedback = read_csv('research/v23_independent_review_20261207/new3_feedback_identity.csv')
    for entry in feedback:
        run = entry['run']
        config_path = f'runs/{run}/config.json'
        config = read_json(config_path, 'paired tail or processing configuration')
        checkpoint = f'runs/{run}/checkpoints/raw/block040.pt'
        submission = tracked(entry['submission'], 'frozen submitted labels; no test image access')
        predictions = read_csv(entry['submission'])
        model_rows.append({'model_id': entry['name'] + '40', 'run': run, 'model_scope': 'single',
            'training_images': 6800, 'seed': config['seed'], 'block_or_epoch': 40, 'branch': 'native', 'threshold': .5,
            'reported_external_accuracy': float(entry['reported_accuracy']), 'external_score_status': 'reported_not_live_verified',
            'external_score_source': entry['score_source'], 'source_kind': entry['score_source_kind'],
            'checkpoint': checkpoint, 'config_path': config_path, 'predicted_AI': sum(int(row['label']) for row in predictions),
            'submission': entry['submission'], 'submission_hash_verified': hashlib.sha256(submission.read_bytes()).hexdigest() == entry['submission_sha256'],
            'comparison_scope': 'paired_tail_fork' if entry['name'] == 'TC' else 'matched_processing_factor',
            'historical_training_config_contains_EMA': bool(config.get('EMA', False)),
            **checkpoint_metadata(checkpoint, entry['checkpoint_sha256'])})
    review = read_json('research/v24_direction_review_20261207/复核证据.json')
    for version in ('complementary_residual_v23_20261207', 'texture_pooling_v24_20261207'):
        completion = read_json(f'research/{version}/completion.json')
        for entry in completion['submission_files']:
            run = entry['run']
            config_path = f'runs/{run}/config.json'
            config = read_json(config_path, 'final candidate configuration')
            checkpoint = f'runs/{run}/checkpoints/raw/block040.pt'
            score = next((item['reported_score'] for item in review['new_feedback'] if item['run'] == run), None)
            submitted = read_csv(entry['file'])
            current = hashlib.sha256((ROOT / entry['file']).read_bytes()).hexdigest()
            model_rows.append({'model_id': run.removeprefix('V23_').removeprefix('V24_'), 'run': run, 'model_scope': 'single',
                'training_images': 8000 if 'full8000' in run else 6800, 'seed': 17, 'block_or_epoch': 40,
                'branch': 'native', 'threshold': .5, 'reported_external_accuracy': '' if score is None else score,
                'external_score_status': 'pending' if score is None else 'reported_not_live_verified',
                'external_score_source': 'research/v24_direction_review_20261207/复核证据.json' if score is not None else '',
                'source_kind': 'user supplied Gemini summary' if score is not None else 'no score recorded',
                'predicted_AI': sum(int(row['label']) for row in submitted), 'submission': entry['file'],
                'submission_hash_verified': current == entry['file_sha256'], 'checkpoint': checkpoint, 'config_path': config_path,
                'comparison_scope': entry['role'], 'historical_training_config_contains_EMA': bool(config.get('EMA', False)),
                **checkpoint_metadata(checkpoint, entry['checkpoint_sha256'])})
    hc = read_json('research/history_control_v1/competition_feedback_20261125.json')
    config_path = 'runs/HC1_npr_history_s17/config.json'
    read_json(config_path)
    read_csv(hc['submission'])
    model_rows.append({'model_id': 'HC1', 'run': hc['run'], 'model_scope': 'single', 'training_images': 5600,
        'seed': 17, 'block_or_epoch': 150, 'branch': 'native_5crop_logit_mean', 'threshold': .5,
        'reported_external_accuracy': hc['user_reported_accuracy'], 'external_score_status': 'reported_not_live_verified',
        'external_score_source': 'research/history_control_v1/competition_feedback_20261125.json',
        'source_kind': hc['score_provenance'], 'checkpoint': hc['checkpoint'], 'config_path': config_path,
        'submission': hc['submission'], 'predicted_AI': hc['predicted_AI'],
        'submission_hash_verified': hashlib.sha256((ROOT / hc['submission']).read_bytes()).hexdigest() == hc['submission_sha256'],
        'comparison_scope': 'historical_milestone_not_strict_single_factor', **checkpoint_metadata(hc['checkpoint'], hc['checkpoint_sha256'])})
    fi_audit = read_json('research/checkpoint_selection_v1_20261126/audit_results.json')
    fi_hash = next(row['checkpoint_sha256'] for row in fi_audit['epoch_summaries'] if row['epoch'] == 31)
    fi_candidates = [ROOT / 'research/full512_epoch_comparison_20261125/checkpoints/epoch031_replay.pt',
                     ROOT / 'runs/FI1R1_continue031_040_s17/checkpoints/epoch031.pt',
                     ROOT / 'runs/FI1R1_early015_030_s17/checkpoints/epoch031.pt',
                     ROOT / 'runs/FI1R1_npr_full512_history_s17/checkpoints/epoch031.pt']
    fi_checkpoint = next((path for path in fi_candidates if path.exists()), fi_candidates[0])
    fi_verification = read_json('research/full512_epoch_comparison_20261125/epoch031/verification.json')
    fi_labels = read_csv(fi_verification['submission'])
    model_rows.append({'model_id': 'FI1_e31', 'run': 'FI1R1_npr_full512_history_s17 lineage', 'model_scope': 'single',
        'training_images': 5600, 'seed': 17, 'block_or_epoch': 31, 'branch': 'native_full', 'threshold': .5,
        'reported_external_accuracy': .669, 'external_score_status': 'reported_not_live_verified',
        'external_score_source': 'research/checkpoint_selection_v1_20261126/权重选择复核与修订.md',
        'source_kind': 'user feedback documented in checkpoint review', 'checkpoint': str(fi_checkpoint.relative_to(ROOT)),
        'submission': fi_verification['submission'], 'predicted_AI': sum(int(row['label']) for row in fi_labels),
        'submission_hash_verified': hashlib.sha256((ROOT / fi_verification['submission']).read_bytes()).hexdigest() == fi_verification['submission_sha256'],
        'comparison_scope': 'historical_milestone_feedback_selected_epoch',
        **checkpoint_metadata(str(fi_checkpoint.relative_to(ROOT)), fi_hash)})
    v16_catalog = read_csv('research/hypotheses_v16_20261202/submission_catalog.csv')
    fs_catalog = [row for row in v16_catalog if row['variant'] == 'F_S' and row['block'] == '40' and row['kind'] == 'raw']
    for item in fs_catalog:
        values = read_csv(item['submission'])
        actual = hashlib.sha256((ROOT / item['submission']).read_bytes()).hexdigest()
        if item['system'] == 'single':
            entry = next(row for row in model_rows if row['model_id'] == 'FS40')
            entry.update(submission=item['submission'], predicted_AI=sum(int(row['label']) for row in values),
                         submission_hash_verified=actual == item['sha256'])
        if item['system'] == 'B0_equal':
            model_rows.append({'model_id': 'FS40_B0_equal', 'run': 'V16_F_S_s17 + P68_B0_s17', 'model_scope': 'two_model_system',
                'training_images': 6800, 'seed': 17, 'block_or_epoch': 40, 'branch': 'equal_probability_mean', 'threshold': .5,
                'reported_external_accuracy': .791, 'external_score_status': 'reported_not_live_verified',
                'external_score_source': 'research/v23_independent_review_20261207/existing_system_complementarity.json',
                'source_kind': 'historical reported feedback; saved two-model identity', 'submission': item['submission'],
                'predicted_AI': sum(int(row['label']) for row in values), 'submission_hash_verified': actual == item['sha256'],
                'comparison_scope': 'system_complementarity_not_single_model_innovation'})
    verification = read_json('research/competition_update_20261125/delivery/verification.json')
    new1 = read_csv(verification['submission'])
    model_rows.append({'model_id': 'NEW1_e132', 'run': 'NEW1_npr_raw_s17', 'model_scope': 'single', 'training_images': 5600,
        'seed': 17, 'block_or_epoch': 132, 'branch': 'native_5crop_logit_mean', 'threshold': .5,
        'reported_external_accuracy': '', 'external_score_status': 'not_reported_conditional_ceiling_only',
        'external_score_source': 'research/competition_update_20261125/delivery/verification.json',
        'source_kind': 'no external score recorded', 'predicted_AI': sum(int(row['label']) for row in new1),
        'submission': verification['submission'], 'checkpoint': 'runs/NEW1_npr_raw_s17/best.pt',
        'submission_hash_verified': hashlib.sha256((ROOT / verification['submission']).read_bytes()).hexdigest() == verification['submission_sha256'],
        'comparison_scope': 'conditional_ceiling_is_not_observed_accuracy',
        **checkpoint_metadata('runs/NEW1_npr_raw_s17/best.pt', verification['checkpoint_sha256'])})
    model_rows.append({'model_id': 'ALL_REAL', 'run': 'constant predictor', 'model_scope': 'constant_baseline',
        'training_images': 0, 'block_or_epoch': '', 'threshold': '', 'deployment_parameter_elements': 0,
        'reported_external_accuracy': hc['all_real_constant_baseline_user_reported_accuracy'],
        'external_score_status': 'reported_not_live_verified', 'source_kind': 'user reported baseline in HC1 feedback',
        'external_score_source': 'research/history_control_v1/competition_feedback_20261125.json',
        'predicted_AI': 0})
    for entry in model_rows:
        score = entry['reported_external_accuracy']
        entry['delta_external_vs_FS_pp'] = '' if score == '' else 100 * (score - .773)
        if 'predicted_AI' in entry:
            entry['test_images'] = 1000
            entry['prediction_count_used_for_selection'] = False
        entry['checkpoint_saved_parameter_elements'] = entry.get('state_parameter_elements_excluding_BN_buffers', '')
        entry['deployment_parameter_elements'] = 126289 if entry['model_id'] == 'AE_E40' else entry.get('state_parameter_elements_excluding_BN_buffers', entry.get('deployment_parameter_elements', ''))
        entry['score_independently_fetched_this_stage'] = False
    comparison_scopes = {
        'FS40': ('reference', 'Self', 'Ordinary b40; historical selected best is not a population optimum'),
        'NM40': ('matched_operator', 'FS40', 'Same Ferret-S/M/b40; residual replacement implementation only'),
        'COV40': ('head_bundle', 'FS40; C_GAP32 local control', 'Projection, statistic and head differ; C_GAP32 has no recorded external score here'),
        'HMIX40': ('head_bundle', 'FS40; COV40', 'Projection and pooled representation change; not pure covariance attribution'),
        'SN40': ('normalization_factor', 'FS40', 'Specific SplitNorm implementation; single seed external result'),
        'GN40': ('normalization_factor', 'FS40', 'Specific GN configuration; endpoint proxies must be reported separately'),
        'P00_40': ('paired_view_protocol', 'FS40', 'Two views double view exposure and change BN momentum/loss weighting'),
        'AE_E40': ('matched_normalization_protocol', 'P00_40', 'Encoded branch deployment; training checkpoint retains two BN parameter sets'),
        'P10_38': ('different_checkpoint_and_protocol', 'P00 b38 needed for isolation', 'Relative to FS b40 changes views, BN protocol, loss and endpoint'),
        'B0_40': ('heterogeneous_reference', 'FS40', 'Backbone, residual, normalization and processing all differ'),
        'P3_34': ('different_checkpoint_and_head', 'B0 b34 needed for isolation', 'Query head and block34; not a matched capacity ablation'),
        'B1_39': ('different_checkpoint_and_processing', 'B0 b39 needed for isolation', 'B1 b39 vs B0 b40 is not a fixed-endpoint external comparison'),
        'FR18': ('historical_milestone', 'FS40', '5600 vs6800 plus J0/M and training duration differences'),
        'NR40': ('matched_processing_factor', 'V22_M_OLD_s17 b40', '6 raw become direct JPEG; direct/pre/mid changes 4/3/3 to10/3/3'),
        'TC40': ('exact_tail_fork', 'V22_M_OLD_s17 same b35', 'Last875 steps only; minimumLR1e-6; inherited6125 step prefix'),
        'GE40': ('matched_processing_factor', 'V22_M_OLD_s17 b40', 'Specific rectangle export and center-square geometry recipe'),
        'C_DUP_s17': ('matched_parameterization_control', 'FS40', 'Duplicate residual channels add432 parameters and alter effective optimization'),
        'C_COMP_s17': ('matched_same_parameter_control', 'C_DUP_s17; FS40', 'Specific concatenated residual implementation, not all dual residual models'),
        'RP_RAND_s17': ('same_support_random_control', 'FS40', 'Random grouping uses the same2048 extreme texture positions'),
        'RP_CONTRAST_s17': ('matched_same_parameter_control', 'RP_RAND_s17; FS40', 'Single seed; same support controls grouping, not arbitrary spatial sampling'),
        'FS_full8000_s17': ('full_data_refit', 'FS40', '8000 training images and fixed7000 updates; no independent dev metric'),
        'HC1': ('historical_milestone', 'NEW1_e132', 'Processing differs but epoch/selection differs; whole-system external comparison'),
        'FI1_e31': ('historical_milestone', 'HC1', 'Field of view and feedback-selected endpoint differ'),
        'NEW1_e132': ('diagnostic_baseline', 'HC1', '99.83dev and99.33confirmation are different sets;0.531 is conditional ceiling'),
        'FS40_B0_equal': ('two_model_system', 'FS40; B0_40', 'Reported+1.8pp is single observed system gain, not single-model contribution'),
        'ALL_REAL': ('constant_reference', 'Self', 'A constant reference is not a mathematical lower bound for all classifiers')}
    comparison_rows = []
    for entry in model_rows:
        category, parent, limitation = comparison_scopes[entry['model_id']]
        entry['comparison_scope'] = category
        entry['comparison_parent'] = parent
        entry['interpretation_limit'] = limitation
        comparison_rows.append({'model_id': entry['model_id'], 'category': category, 'comparison_parent': parent,
                                'interpretation_limit': limitation})
    b0_predictions = read_csv('runs/P68_B0_s17/test/raw/epoch040.csv')
    b0_entry = next(row for row in model_rows if row['model_id'] == 'B0_40')
    b0_entry.update(predicted_AI=sum(int(float(row['logit']) >= 0) for row in b0_predictions),
                    prediction_file='runs/P68_B0_s17/test/raw/epoch040.csv')
    write_csv('比较关系审计.csv', comparison_rows)
    write_csv('关键指标底账.csv', model_rows)
    panel = read_csv('research/history_control_v22_20261206/retrospective_panel_audit.csv')
    included = [row for row in panel if row['include_correlation'] == 'True']
    correlations = {field: float(spearmanr([float(row[field]) for row in included],
                                        [float(row['reported_score']) for row in included]).statistic)
                    for field in ('core_balanced_accuracy', 'core_auc')}
    audit = read_json('research/competition_update_20261125/dataset_audit.json')
    roles = {role: read_csv(f'research/texture_pooling_v24_20261207/roles/{role}.csv')
             for role in ('fit6800', 'select600', 'cal600', 'dev1200', 'test1000')}
    role_sets = {name: {row['image_id'] for row in rows} for name, rows in roles.items()}
    splits = {'counts': {name: len(rows) for name, rows in roles.items()},
              'class_counts': {name: dict(Counter(row['label'] for row in rows)) for name, rows in roles.items()},
              'fit_dev_overlap': len(role_sets['fit6800'] & role_sets['dev1200']),
              'select_cal_overlap': len(role_sets['select600'] & role_sets['cal600']),
              'select_union_cal_equals_dev': role_sets['select600'] | role_sets['cal600'] == role_sets['dev1200'],
              'fit_plus_dev': len(role_sets['fit6800'] | role_sets['dev1200']),
              'fit_test_overlap': len(role_sets['fit6800'] & role_sets['test1000'])}
    assets = []
    for relative in ('research/history_control_v22_20261206/figures/historical_panel_scatter.png',
                     'research/normalization_v20_20261205/figures/three_route_fixed40.png',
                     'research/history_control_v22_20261206/figures/training_and_unlabeled_stability.png',
                     'research/history_control_v22_20261206/figures/processing_and_labeled_stability.png'):
        path = tracked(relative, 'existing figure readability and dimensions only')
        with Image.open(path) as picture:
            assets.append({'path': relative, 'format': picture.format, 'width': picture.width, 'height': picture.height})
    tail = read_csv('research/history_control_v22_20261206/paired_tail_comparison.csv')
    tail_summary = {'seed17': tail[0], 'seed29': tail[1],
        'pooled_mean_drift_reduction_percent': 100 * (1 - sum(float(row['TC_drift']) for row in tail) / sum(float(row['OLD_drift']) for row in tail)),
        'two_seed_mean_core_AUC_delta_pp': 100 * sum(float(row['core_AUC']) for row in tail) / len(tail)}
    local_rows = [
        {'id': 'NEW1_DEV', 'model': 'NEW1_e132', 'metric': 'Accuracy', 'value': verification['development_metrics']['accuracy'], 'unit': 'fraction',
         'role': 'original development1200', 'endpoint': 'epoch132', 'source': 'research/competition_update_20261125/delivery/verification.json', 'limit': 'not external'},
        {'id': 'NEW1_CONFIRM', 'model': 'NEW1_e132', 'metric': 'Accuracy', 'value': verification['confirmation_metrics']['accuracy'], 'unit': 'fraction',
         'role': 'separate confirmation1200', 'endpoint': 'epoch132', 'source': 'research/competition_update_20261125/delivery/verification.json', 'limit': 'not replay disagreement'},
        {'id': 'NEW1_BOUND', 'model': 'NEW1_e132', 'metric': 'maximum possible accuracy', 'value': 1 - abs(31 - 500) / 1000, 'unit': 'fraction',
         'role': 'conditional full1000 balanced scoring', 'endpoint': 'epoch132', 'source': verification['submission'], 'limit': 'not observed accuracy;full scoring and500AI assumed'},
        {'id': 'CORE_RHO', 'model': '13 historical candidates', 'metric': 'Spearman coreBA vs reported external', 'value': correlations['core_balanced_accuracy'], 'unit': 'correlation',
         'role': 'retrospective selected model sample n13', 'endpoint': 'mixed registered endpoints', 'source': 'research/history_control_v22_20261206/retrospective_panel_audit.csv', 'limit': 'not proof all local evaluation is useless'},
        {'id': 'CORE_AUC_RHO', 'model': '13 historical candidates', 'metric': 'Spearman coreAUC vs reported external', 'value': correlations['core_auc'], 'unit': 'correlation',
         'role': 'retrospective selected model sample n13', 'endpoint': 'mixed registered endpoints', 'source': 'research/history_control_v22_20261206/retrospective_panel_audit.csv', 'limit': 'no independent selector confirmation'},
        {'id': 'TC17_DRIFT', 'model': 'TC vsOLD', 'metric': 'median drift reduction', 'value': 100 * (1 - float(tail[0]['TC_drift']) / float(tail[0]['OLD_drift'])), 'unit': 'percent reduction',
         'role': 'select600 seed17', 'endpoint': 'registered late adjacent blocks', 'source': 'research/history_control_v22_20261206/paired_tail_comparison.csv', 'limit': 'not test1000 flips'},
        {'id': 'TC_TWOSEED_DRIFT', 'model': 'TC vsOLD', 'metric': 'pooled mean median drift reduction', 'value': tail_summary['pooled_mean_drift_reduction_percent'], 'unit': 'percent reduction',
         'role': 'select600 seed17+29', 'endpoint': 'registered late adjacent blocks', 'source': 'research/history_control_v22_20261206/paired_tail_comparison.csv', 'limit': 'not a seed17 statistic'},
        {'id': 'TC_TWOSEED_AUC', 'model': 'TC vsOLD', 'metric': 'coreAUC delta', 'value': tail_summary['two_seed_mean_core_AUC_delta_pp'], 'unit': 'pp',
         'role': 'select600 seed17+29 mean', 'endpoint': 'b40', 'source': 'research/history_control_v22_20261206/paired_tail_comparison.csv', 'limit': 'seed17 delta separately-0.406pp'}]
    for version in ('normalization_v20_20261205', 'normalization_v21_20261206'):
        effects = read_csv(f'research/{version}/synthesis/parameter_effect_map.csv')
        for item in effects:
            if item['name'].startswith(('GN_F128', 'GN_F1024', 'GNE_F128', 'GNE_F1024')):
                local_rows.append({'id': version + '_' + item['name'] + '_' + item['parent'], 'model': item['name'] + ' vs ' + item['parent'],
                    'metric': 'U AUC delta', 'value': 100 * float(item['U_AUC']), 'unit': 'pp',
                    'role': item['fold'], 'endpoint': 'mean b35,b40; tail entries if any require own protocol',
                    'source': f'research/{version}/synthesis/parameter_effect_map.csv', 'limit': 'endpoint proxy;not external generator generalization'})
    for item in read_csv('research/texture_pooling_v24_20261207/analysis/intervals.csv'):
        if item['endpoint'] == 'b40' and item['reference'] == 'V22_M_OLD_s17' and item['metric'] == 'AUC':
            local_rows.append({'id': 'V24_' + item['role'] + '_' + item['condition'], 'model': 'RP_CONTRAST vsFS', 'metric': item['condition'] + ' AUC delta',
                'value': float(item['delta_pp']), 'unit': 'pp', 'role': item['role'], 'endpoint': 'b40 seed17',
                'source': 'research/texture_pooling_v24_20261207/analysis/intervals.csv', 'limit': '2000paired bootstrap;not seed variance or multiplicity adjusted',
                'lower95_pp': item['lower95_pp'], 'upper95_pp': item['upper95_pp']})
    write_csv('开发与诊断指标底账.csv', local_rows)
    claims_path = EVIDENCE / '主张与证据映射.csv'
    if claims_path.exists():
        with claims_path.open(encoding='utf-8-sig', newline='') as stream:
            claims = list(csv.DictReader(stream))
        for claim in claims:
            for source in claim['evidence_sources'].split(';'):
                tracked(source.split('::', 1)[0], 'claim ' + claim['claim_id'])
    for relative in ('AGENTS.md', 'README.md', 'src/models/PROVENANCE.md',
        'research/antigravity_review_20261207/PJ3_10分钟Pre汇报规划_注意事项与Codex生成PPT讲稿指导文档_20261207.md',
        'research/checkpoint_selection_v1_20261126/权重选择复核与修订.md',
        'research/competition_update_20261125/test_lineage.json', 'research/competition_update_20261125/content_identity.json',
        'research/antigravity_review_20261207/V22收官复盘_全量证据链与V23新架构及全量重训引导_20261207.md',
        'research/antigravity_review_20261207/V23收官与V24最终探索方向深度评估及实施引导_20261207.md',
        'research/v23_independent_review_20261207/existing_system_complementarity.json',
        'scripts/architecture_methods_models_v1.py', 'scripts/domain_v15/common.py', 'scripts/hypotheses_v16/runner.py',
        'scripts/history_control_v22/common.py', 'scripts/history_control_v22/training.py',
        'scripts/representation_v18/models.py', 'scripts/robust_single_v19/models.py', 'scripts/texture_pooling_v24/models.py',
        '实验规划/PJ3_v22_实验队列_20261206.json', 'research/history_control_v22_20261206/checks/seed17_block001_replay.json',
        'research/texture_pooling_v24_20261207/checks/preflight.json', 'research/texture_pooling_v24_20261207/independent_audit.json',
        'research/texture_pooling_v24_20261207/analysis/mechanism.csv', 'research/texture_pooling_v24_20261207/decisions/select600/seed17.json',
        'research/texture_pooling_v24_20261207/decisions/cal600/seed17.json',
        'research/normalization_v20_20261205/synthesis/three_route_comparison.csv',
        'research/normalization_v21_20261206/结果解读与交付索引.md'):
        tracked(relative, 'claim interpretation and static implementation review')
    write_csv('模型身份与元数据.csv', model_rows)
    results = {'at': datetime.now(timezone(timedelta(hours=8))).isoformat(), 'stage': 1,
        'model_records': len(model_rows), 'reported_single_model_records': sum(row['model_scope'] == 'single' and row['reported_external_accuracy'] != '' for row in model_rows),
        'pending_model_records': sum(row['external_score_status'] == 'pending' for row in model_rows),
        'checkpoint_hash_mismatches': [row['model_id'] for row in model_rows if row.get('checkpoint_hash_matches_registry') is False],
        'missing_checkpoints': [row['model_id'] for row in model_rows if row.get('checkpoint_exists') is False],
        'submission_hash_failures': [row['model_id'] for row in model_rows if row.get('submission_hash_verified') is False],
        'parameter_ratio_B0_to_FS': 1437761 / 126289, 'correlations_n': len(included), 'correlations': correlations,
        'dataset': {'revision': audit['revision'], 'new_train': audit['new_train'], 'new_test': audit['new_test'],
                    'old_train': audit['old_train'], 'old_test': audit['old_test']},
        'roles': splits, 'assets': assets, 'NEW1': verification, 'tail': tail_summary,
        'training_steps_executed': 0, 'model_forward_calls': 0, 'test_images_opened': 0, 'checkpoints_read_on_CPU_only': True,
        'external_scores_independently_fetched': False, 'individual_test_labels_inferred': False}
    (EVIDENCE / '阶段1实算记录.json').write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    source_changes = []
    for item in SOURCES.values():
        with (ROOT / item['path']).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != item['sha256']:
                source_changes.append(item['path'])
    results['source_count'] = len(SOURCES)
    results['source_changes_during_collection'] = source_changes
    results['stage1_script_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (EVIDENCE / '阶段1实算记录.json').write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    write_csv('来源与哈希清单.csv', list(SOURCES.values()))
    print(json.dumps({key: value for key, value in results.items() if key not in ('dataset', 'NEW1', 'assets')}, ensure_ascii=False))
    print(json.dumps({'parameters': [{key: row.get(key) for key in ('model_id', 'deployment_parameter_elements', 'checkpoint_kind', 'saved_global_step')}
                                    for row in model_rows]}, ensure_ascii=False))


if __name__ == '__main__':
    main()

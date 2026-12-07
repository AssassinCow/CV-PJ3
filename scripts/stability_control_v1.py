from collections import Counter
from contextlib import redirect_stdout
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr
import torch

import early_checkpoint_scan_v1 as common
from continue_checkpoint_scan_v1 import training_state_digest
from checkpoint_retention_v1 import CheckpointRetention
from audit_competition_update import read_csv, require, save_json, write_csv
from canonical95 import run_lock
from src import train as legacy
from src.data import RGB_MEAN, RGB_STD, collate_images, file_sha256
from src.models import build_model


STATE = ROOT / 'research/stability_control_v1_20261126'
RUN = ROOT / 'runs/ST1R1_lowLR_quarter_from30_s17'
SOURCE = ROOT / 'runs/FI1R1_early015_030_s17'
OLD = ROOT / 'research/continue_checkpoint_scan_v1_20261126'
EPOCHS = (31, 34, 37, 40)
BASE_CHECKPOINT = legacy.atomic_checkpoint
BASE_JSON = legacy.atomic_json
BASE_RATE = legacy.learning_rate
RETENTION = None
DIAGNOSTICS = {}
REQUESTS = []


class RequestedTrainingComplete(Exception):
    pass


def status(phase, **values):
    common.status(phase, **values)


def checkpoint(epoch):
    return OLD / f'checkpoints/epoch{epoch:03d}.pt'


def metrics(predictions):
    return common.runtime.experiment.parent.summarize(predictions)


def summary(values):
    boundaries = common.runtime.experiment.parent.BOUNDARIES
    return {'raw_accuracy': values['raw']['accuracy'], 'raw_bce': values['raw']['bce'],
            'raw_real_recall': values['raw']['real_recall'], 'raw_AI_recall': values['raw']['fake_recall'],
            'boundary_bce': float(np.mean([values[name]['bce'] for name in boundaries])),
            'boundary_accuracy': float(np.mean([values[name]['accuracy'] for name in boundaries])),
            'boundary_worst_class_recall': min(values[name][key] for name in boundaries for key in ('real_recall', 'fake_recall'))}


def load_saved_dev(epoch):
    receipt = json.loads((OLD / f'epoch{epoch:03d}/verification.json').read_text(encoding='utf-8'))
    path = OLD / f'epoch{epoch:03d}/dev_diagnostic_predictions.csv'
    require(file_sha256(path) == receipt['dev_predictions_sha256'], 'Original dev predictions changed')
    return [{**row, 'label': int(row['label']), 'prediction': int(row['prediction']), 'logit': float(row['logit']),
             'probability': float(row['probability'])} for row in read_csv(path)]


def evaluate_state(state):
    random_state = legacy.rng_state()
    settings = (torch.get_float32_matmul_precision(), torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    try:
        experiment = common.runtime.experiment
        experiment.strict_setup()
        model = build_model('npr').cuda()
        model.load_state_dict(state, strict=True)
        predictions = experiment.predict(model, experiment.FullEvaluation(REQUESTS))
        require([(row['image_id'], row['condition']) for row in predictions] ==
                [(row['image_id'], condition) for row, condition in REQUESTS], 'Diagnostic ID/condition mismatch')
        return predictions
    finally:
        torch.set_float32_matmul_precision(settings[0])
        torch.backends.cuda.matmul.allow_tf32 = settings[1]
        torch.backends.cudnn.allow_tf32 = settings[2]
        legacy.restore_rng(random_state)


def prepare():
    global REQUESTS
    experiment = common.runtime.experiment
    contract = json.loads((STATE / 'contract.json').read_text(encoding='utf-8'))
    require(contract['lowLR_new_epochs'] == 10 and contract['lowLR_multiplier'] == 0.25 and
            contract['snapshot_every_epochs'] == 5, 'Registered stability scope differs')
    parent_config = json.loads((SOURCE / 'config.json').read_text(encoding='utf-8'))
    for relative, expected in parent_config['source_and_dataset_hashes'].items():
        require(file_sha256(ROOT / relative) == expected, 'Frozen parent dependency changed: ' + relative)
    cache = json.loads((experiment.current.STATE / 'rgb_cache.json').read_text(encoding='utf-8'))
    require(file_sha256(experiment.current.CACHE) == cache['cache_sha256'], 'Training RGB cache changed')
    require(not (RUN / 'config.json').exists(), 'Existing lowLR run requires explicit recovery; no automatic retraining')
    records = experiment.current.read_split(experiment.current.MANIFEST, 'train')
    sampler = experiment.parent.HistorySampler(records, 32, 17)
    batches = list(iter(sampler))[:16]
    require(len(batches) == 16 and len({key[0] for batch in batches for key in batch}) == 512, 'Calibration IDs not unique512')
    require(Counter(int(records[key[0]]['label']) for batch in batches for key in batch) == {0: 256, 1: 256}, 'Calibration class balance differs')
    save_json(STATE / 'calibration_panel.json', {'role': 'fit-only', 'epoch_keys': 0, 'images': 512, 'batches': 16,
              'mixture': 'Exact original class-symmetric HC1 quota',
              'records': [{'image_id': records[key[0]]['image_id'], 'label': int(records[key[0]]['label']),
                           'batch': key[2], 'history': key[3]} for batch in batches for key in batch]})
    dev = experiment.current.read_split(experiment.current.MANIFEST, 'dev')
    by_id = {row['image_id']: row for row in dev}
    panel_ids = json.loads((experiment.parent.STATE / 'panels.json').read_text(encoding='utf-8'))['dev']
    REQUESTS = [(by_id[identity], condition) for condition in ('raw', *experiment.parent.BOUNDARIES) for identity in panel_ids]
    configuration = {**parent_config, 'run_id': RUN.name, 'execution_stop_epoch': 40,
                     'continuation_from_epoch': 30, 'learning_rate_multiplier': 0.25,
                     'archive_epochs': [35, 40],
                     'archive_every_epochs': 5, 'selection_rule': 'Boundary-dev BCE minimum; native-dev BCE best retained separately'}
    configuration['source_and_dataset_hashes'] = {**parent_config['source_and_dataset_hashes'],
        str(Path(__file__).relative_to(ROOT)): file_sha256(Path(__file__)),
        'scripts/checkpoint_retention_v1.py': file_sha256(ROOT / 'scripts/checkpoint_retention_v1.py'),
        'scripts/continue_checkpoint_scan_v1.py': file_sha256(ROOT / 'scripts/continue_checkpoint_scan_v1.py'),
        str((STATE / 'contract.json').relative_to(ROOT)): file_sha256(STATE / 'contract.json'),
        str((SOURCE / 'last.pt').relative_to(ROOT)): file_sha256(SOURCE / 'last.pt')}
    save_json(STATE / 'configuration.json', configuration)
    save_json(STATE / 'preflight.json', {'passed': True, 'source_and_cache_hashes_verified': True,
              'calibration_is_fit_only_512_balanced': True, 'configuration_sha256': file_sha256(STATE / 'configuration.json'),
              'retention': 'Snapshots35/40 plus two rolling global BCE bests and one full last.pt',
              'known_competition_reference': 0.669, 'future_proxy_selection_not_assumed_to_predict_leaderboard': True})
    return configuration, records, batches


def calibrate_bn(model, records, batches, kind):
    experiment = common.runtime.experiment
    model.eval()
    learned_before = common.state_digest({name: value for name, value in model.named_parameters()})
    modules = [module for module in model.modules() if isinstance(module, torch.nn.BatchNorm2d)]
    moments = [module.momentum for module in modules]
    for module in modules:
        module.reset_running_stats()
        module.momentum = None
        module.train()
    keys = batches if kind == 'mixed' else [[(key[0], key[1], key[2], 'raw') for key in batch] for batch in batches]
    data = experiment.FullImages(experiment.DATA, records, 'native', 512, 17, True)
    loader = common.runtime.bounded_loader(data, batch_sampler=keys, collate_fn=collate_images,
                  pin_memory=True, generator=torch.Generator().manual_seed(1730512))
    mean = torch.tensor(RGB_MEAN, device='cuda').reshape(1, 3, 1, 1)
    std = torch.tensor(RGB_STD, device='cuda').reshape(1, 3, 1, 1)
    seen = []
    with torch.no_grad():
        for batch in loader:
            require(all(row['split'] == 'train' for row in data.rows), 'Calibration left fit split')
            images = batch['images'].cuda(non_blocking=True)
            outputs = model((images - mean) / std)
            require(bool(torch.isfinite(outputs).all()), 'Nonfinite BN calibration output')
            seen.extend(batch['image_ids'])
    for module, moment in zip(modules, moments):
        module.momentum = moment
    model.eval()
    require(learned_before == common.state_digest({name: value for name, value in model.named_parameters()}), 'BN calibration altered learned parameters')
    require(len(seen) == len(set(seen)) == 512 and all(int(module.num_batches_tracked) == 16 for module in modules),
            'BN calibration exposure mismatch')
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def bn_experiment(records, batches):
    experiment = common.runtime.experiment
    cached = STATE / 'BN_results.json'
    if cached.exists():
        saved = json.loads(cached.read_text(encoding='utf-8'))
        require(saved['passed'] and len(saved['records']) == 12, 'Incomplete cached BN experiment')
        for row in saved['records']:
            if row['method'] != 'original':
                require(file_sha256(ROOT / row['checkpoint']) == row['checkpoint_sha256'], 'Cached BN checkpoint differs')
        fields = [key for key in saved['records'][0] if key != 'conditions']
        write_csv(STATE / 'BN_comparison.csv', [{key: row[key] for key in fields} for row in saved['records']])
        common.event('completed_BN_results_reused_after_export_repair', repeated_calibrations=0)
        return saved['records']
    experiment.strict_setup()
    result = []
    for epoch in EPOCHS:
        receipt = json.loads((OLD / f'checkpoints/epoch{epoch:03d}_verification.json').read_text(encoding='utf-8'))
        require(file_sha256(checkpoint(epoch)) == receipt['checkpoint_sha256'], 'BN source checkpoint identity differs')
        original = torch.load(checkpoint(epoch), map_location='cpu', weights_only=False)
        base = metrics(load_saved_dev(epoch))
        result.append({'epoch': epoch, 'method': 'original', **summary(base), 'conditions': base})
        for kind in ('mixed', 'raw'):
            status('fit_only_BN_recalibration', epoch=epoch, calibration=kind)
            model = build_model('npr').cuda()
            model.load_state_dict(original['model'], strict=True)
            recalibrated = calibrate_bn(model, records, batches, kind)
            directory = STATE / f'bn/epoch{epoch:03d}_{kind}'
            directory.mkdir(parents=True, exist_ok=True)
            target = directory / 'model.pt'
            BASE_CHECKPOINT(target, {'model': recalibrated, 'epoch': epoch, 'calibration': kind,
                            'source_checkpoint_sha256': receipt['checkpoint_sha256'], 'calibration_images': 512,
                            'calibration_source': 'fit-only', 'learned_parameters_unchanged': True})
            predictions = experiment.predict(model, experiment.FullEvaluation(REQUESTS))
            write_csv(directory / 'dev_predictions.csv', predictions)
            values = metrics(predictions)
            result.append({'epoch': epoch, 'method': kind, **summary(values), 'conditions': values,
                           'checkpoint': str(target.relative_to(ROOT)), 'checkpoint_sha256': file_sha256(target),
                           'learned_parameters_unchanged': True})
            save_json(directory / 'verification.json', result[-1])
            del model
            gc.collect()
    save_json(STATE / 'BN_results.json', {'passed': True, 'records': result, 'calibration_uses_test_or_dev': False,
              'parameter_updates': 0, 'fit_images_per_state': 512, 'global_best_model_not_promoted': True})
    fields = [key for key in result[0] if key != 'conditions']
    write_csv(STATE / 'BN_comparison.csv', [{key: row[key] for key in fields} for row in result])
    common.event('BN_experiment_completed', fixed_epochs=list(EPOCHS), calibration_variants=8)
    return result


def low_rate(config, step, total, warmup):
    return 0.25 * BASE_RATE(config, step, total, warmup)


def checkpoint_hook(path, saved):
    if Path(path).name == 'best.pt':
        return
    if Path(path) != RUN / 'last.pt':
        BASE_CHECKPOINT(path, saved)
        return
    epoch = saved['epoch']
    require(31 <= epoch <= 40 and saved['global_step'] == epoch * 175, 'LowLR epoch/update mismatch')
    before_rng = legacy.rng_state()
    predictions = evaluate_state(saved['model'])
    require(torch.equal(before_rng['torch'], legacy.rng_state()['torch']), 'Diagnostic advanced training RNG')
    values = metrics(predictions)
    DIAGNOSTICS[epoch] = values
    directory = STATE / f'lowLR/epoch{epoch:03d}'
    directory.mkdir(parents=True, exist_ok=True)
    write_csv(directory / 'dev_predictions.csv', predictions)
    payload = {'model': saved['model'], 'epoch': epoch, 'global_step': saved['global_step'], 'record': saved['record'],
               'configuration': json.loads((STATE / 'configuration.json').read_text(encoding='utf-8')),
               'development_diagnostics': values, 'learning_rate_multiplier': 0.25}
    RETENTION.record(epoch, payload, {'native_bce': saved['record']['dev']['bce'], 'boundary_bce': summary(values)['boundary_bce']})
    BASE_CHECKPOINT(path, saved)
    save_json(directory / 'metrics.json', {'epoch': epoch, **summary(values), 'conditions': values,
              'native_dev1200_record': saved['record']['dev'], 'learning_rate': saved['record']['learning_rate']})
    if epoch == 31:
        save_json(STATE / 'first_lowLR_epoch_review.json', {'passed': True, 'resume_updates': 5250, 'current_updates': 5425,
                  'source_full_state_preserved': True, 'finite_weights': all(bool(torch.isfinite(value).all()) for value in saved['model'].values()),
                  'training_images': saved['record']['train_images'], 'diagnostic_RNG_restoration_passed': True,
                  'effective_learning_rate': saved['record']['learning_rate']})


def status_hook(path, value):
    BASE_JSON(path, value)
    if Path(path) != RUN / 'status.json':
        return
    status('lowLR_continuation', training_status=value, stop_epoch=40)
    if value.get('phase') == 'epoch_complete' and value['epoch'] == 40:
        raise RequestedTrainingComplete()


def lowLR_experiment(configuration):
    global RETENTION
    experiment = common.runtime.experiment
    saved = torch.load(SOURCE / 'last.pt', map_location='cpu', weights_only=False)
    require(saved['epoch'] == 30 and saved['global_step'] == 5250, 'LowLR must resume full epoch30')
    digest = training_state_digest(saved)
    bridge = copy.deepcopy(saved)
    bridge['config_sha256'] = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
    require(training_state_digest(bridge) == digest, 'LowLR bridge changed optimizer/model/RNG')
    RUN.mkdir(parents=True, exist_ok=True)
    BASE_CHECKPOINT(RUN / 'last.pt', bridge)
    (RUN / 'metrics.jsonl').write_bytes((SOURCE / 'metrics.jsonl').read_bytes())
    save_json(RUN / 'config.json', configuration)
    environment = json.loads((SOURCE / 'environment.json').read_text(encoding='utf-8'))
    save_json(RUN / 'environment.json', {**environment, 'run_id': RUN.name,
              'config_sha256': bridge['config_sha256'], 'continued_from_epoch': 30,
              'learning_rate_multiplier': 0.25, 'started_at': common.timestamp()})
    save_json(STATE / 'resume_bridge.json', {'passed': True, 'epoch': 30, 'global_step': 5250,
              'source_checkpoint_sha256': file_sha256(SOURCE / 'last.pt'), 'training_state_sha256': digest,
              'all_optimizer_model_scaler_RNG_loader_RNG_preserved': True, 'changed_only_config_hash_for_new_run': True})
    RETENTION = CheckpointRetention(RUN / 'checkpoints', BASE_CHECKPOINT, every=5)
    legacy.ImageDataset = experiment.FullImages
    legacy.BalancedBatchSampler = experiment.parent.HistorySampler
    legacy.read_split = experiment.current.read_split
    legacy.evaluate = experiment.current.evaluate_fp32
    legacy.atomic_checkpoint = checkpoint_hook
    legacy.atomic_json = status_hook
    legacy.learning_rate = low_rate
    common.event('lowLR_training_started', from_epoch=30, to_epoch=40, multiplier=0.25, snapshots=[35, 40])
    try:
        with run_lock(RUN), (STATE / 'training_console.log').open('a', encoding='utf-8') as console, redirect_stdout(console):
            try:
                legacy.run(configuration, ROOT, True)
            except RequestedTrainingComplete:
                pass
    finally:
        legacy.atomic_checkpoint = BASE_CHECKPOINT
        legacy.atomic_json = BASE_JSON
        legacy.learning_rate = BASE_RATE
    records = [json.loads(line) for line in (RUN / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()]
    original = {row['epoch']: row for row in [json.loads(line) for line in
                (ROOT / 'runs/FI1R1_npr_full512_history_s17/metrics.jsonl').read_text(encoding='utf-8').splitlines()]}
    require(len(records) == 40 and list(DIAGNOSTICS) == list(range(31, 41)), 'LowLR run incomplete')
    for record in records[30:]:
        epoch = record['epoch']
        require(record['sample_order_sha256'] == original[epoch]['sample_order_sha256'] and record['train_images'] == 5600,
                'LowLR original order/exposure changed')
        require(abs(record['learning_rate'] - 0.25 * original[epoch]['learning_rate']) < 1e-15, 'Effective lowLR differs')
    elapsed = records[-1]['wall_seconds'] - saved['wall_seconds']
    save_json(RUN / 'result.json', {'state': 'completed10epoch_lowLR_branch', 'new_epochs': 10, 'new_updates': 1750,
              'new_training_wall_seconds': elapsed, 'total_updates': 7000, 'checkpoint_retention': 'checkpoints/retention.json'})
    save_json(RUN / 'status.json', {'state': 'completed10epoch_lowLR_branch', 'epoch': 40})
    save_json(STATE / 'lowLR_training_verification.json', {'passed': True, 'new_epochs': 10, 'new_updates': 1750,
              'total_updates': 7000, 'all_original_orders_and_quotas_unchanged': True,
              'learning_rate_multiplier_verified': 0.25, 'effective_minimum_rate': 2.5e-7,
              'normalization_and_mixed_precision_unchanged': True, 'training_wall_seconds': elapsed,
              'diagnostic_did_not_change_training_RNG': True})
    gc.collect()
    torch.cuda.empty_cache()
    common.event('lowLR_training_completed', new_epochs=10, seconds=elapsed)


def volatility(rows):
    outputs = []
    changes = []
    ranks = []
    for values in rows:
        outputs.append(np.asarray([row['logit'] for row in values if row['condition'] == 'raw']))
    for old, new in zip(outputs, outputs[1:]):
        changes.append(int(np.sum((old >= 0) != (new >= 0))))
        ranks.append(float(spearmanr(old, new).statistic))
    return {'adjacent_prediction_flip_mean': float(np.mean(changes)), 'adjacent_prediction_flips': changes,
            'adjacent_Spearman_mean': float(np.mean(ranks)), 'mean_absolute_common_logit_change':
            float(np.mean([abs(float((new - old).mean())) for old, new in zip(outputs, outputs[1:])]))}


def independent_check(predictions):
    manifest = {row['image_id']: row for row in common.runtime.experiment.current.read_split(
        common.runtime.experiment.current.MANIFEST, 'dev')}
    require(len(predictions) == len({(row['image_id'], row['condition']) for row in predictions}) == 768,
            'Invalid diagnostic aggregation')
    require(all(row['image_id'] in manifest and int(row['label']) == int(manifest[row['image_id']]['label']) and
                int(row['prediction']) == int(float(row['logit']) >= 0) for row in predictions), 'Diagnostic role/label mismatch')
    for condition in ('raw', *common.runtime.experiment.parent.BOUNDARIES):
        selected = [row for row in predictions if row['condition'] == condition]
        labels = np.asarray([int(row['label']) for row in selected])
        logits = np.asarray([float(row['logit']) for row in selected])
        require(len(selected) == 256 and Counter(labels.tolist()) == {0: 128, 1: 128}, 'Diagnostic class/count mismatch')
        stored = metrics([{**row, 'label': int(row['label']), 'prediction': int(row['prediction']),
                           'logit': float(row['logit']), 'probability': float(row['probability'])} for row in predictions])[condition]
        require(abs(float(np.mean((logits >= 0) == labels)) - stored['accuracy']) < 1e-12 and
                abs(float(np.mean(np.logaddexp(0, logits) - labels * logits)) - stored['bce']) < 1e-10, 'Independent metric mismatch')


def export_candidate(name, path):
    experiment = common.runtime.experiment
    freeze = {'method': name, 'checkpoint': str(path.relative_to(ROOT)), 'checkpoint_sha256': file_sha256(path),
              'threshold': 0.5, 'selection_data': 'Labeled development only; test proportions unused',
              'strict_FP32': True, 'competition_accuracy': None}
    destination = STATE / f'delivery/{name}'
    destination.mkdir(parents=True, exist_ok=True)
    save_json(destination / 'freeze_before_test.json', freeze)
    experiment.strict_setup()
    model, saved = experiment.parent.load_model(path)
    replay = experiment.predict(model, experiment.FullEvaluation(REQUESTS[:16]), forward_batch=8)
    first = experiment.predict(model, experiment.FullEvaluation(REQUESTS[:16]), forward_batch=16)
    difference = max(abs(old['logit'] - new['logit']) for old, new in zip(first, replay))
    require(difference <= 1e-4 and [row['prediction'] for row in first] == [row['prediction'] for row in replay],
            'Selected-candidate numerical replay mismatch')
    tests = read_csv(experiment.current.STATE / 'test_manifest.csv')
    template = read_csv(experiment.DATA / 'sample_submission.csv')
    predictions = experiment.predict(model, experiment.FullTest(tests))
    require(len(predictions) == 1000 and [row['image_id'] for row in predictions] == [row['image_id'] for row in template]
            and len({row['image_id'] for row in predictions}) == 1000 and
            all(row['label'] == -1 and row['view_count'] == 1 for row in predictions), 'Export ID/role/order/count mismatch')
    write_csv(destination / 'test_predictions.csv', predictions)
    target = destination / f'submission_{name}_s17.csv'
    write_csv(target, [{'image_id': row['image_id'], 'label': row['prediction']} for row in predictions])
    exported = read_csv(target)
    require(all(row['label'] in ('0', '1') and int(row['label']) == int(prediction['logit'] >= 0) and
                abs(prediction['probability'] - expit(prediction['logit'])) < 1e-12 for row, prediction in zip(exported, predictions)),
            'Export threshold/probability mismatch')
    save_json(destination / 'verification.json', {**freeze, 'epoch': saved['epoch'], 'submission': str(target.relative_to(ROOT)),
              'submission_sha256': file_sha256(target), 'rows': 1000, 'one_full_test_pass': True,
              'dev_batch_replay_difference': difference, 'prediction_counts': dict(Counter(str(row['prediction']) for row in predictions)),
              'automatic_upload': False, 'local_win_not_assumed_competition_win': True})
    del model
    gc.collect()
    return json.loads((destination / 'verification.json').read_text(encoding='utf-8'))


def final_review(bn_results):
    low = []
    old = []
    table = []
    for epoch in range(31, 41):
        baseline = load_saved_dev(epoch)
        predictions = [{**row, 'label': int(row['label']), 'prediction': int(row['prediction']), 'logit': float(row['logit']),
                        'probability': float(row['probability'])} for row in read_csv(STATE / f'lowLR/epoch{epoch:03d}/dev_predictions.csv')]
        independent_check(predictions)
        low.append(predictions)
        old.append(baseline)
        table.extend([{'epoch': epoch, 'branch': 'original_LR', **summary(metrics(baseline))},
                      {'epoch': epoch, 'branch': 'quarter_LR', **summary(metrics(predictions))}])
    for row in bn_results:
        if row['method'] != 'original':
            independent_check(read_csv((ROOT / row['checkpoint']).parent / 'dev_predictions.csv'))
    write_csv(STATE / 'lowLR_comparison.csv', table)
    comparison = {'original_LR': volatility(old), 'quarter_LR': volatility(low),
                  'same_dev_images_and_threshold': True, 'no_test_data_used_for_comparison': True}
    save_json(STATE / 'volatility_comparison.json', comparison)
    retention = json.loads((RUN / 'checkpoints/retention.json').read_text(encoding='utf-8'))
    require([row['epoch'] for row in retention['snapshots']] == [35, 40], 'Five-epoch snapshot policy mismatch')
    require(set(retention['global_best']) == {'native_bce', 'boundary_bce'}, 'Global best checkpoint policy mismatch')
    for row in [*retention['snapshots'], *retention['global_best'].values()]:
        require(file_sha256(Path(row['path'])) == row['sha256'], 'Retained checkpoint hash changed')
    calibration_choice = min((row for row in bn_results if row['epoch'] == 31 and row['method'] != 'original'),
                             key=lambda row: (row['boundary_bce'], row['method']))
    low_choice = retention['global_best']['boundary_bce']
    selection = {'BN_anchor_epoch': 31, 'BN_calibration_method': calibration_choice['method'],
                 'BN_selected_boundary_bce': calibration_choice['boundary_bce'], 'lowLR_selected_epoch': low_choice['epoch'],
                 'lowLR_selected_boundary_bce': low_choice['score'], 'selection_rule': 'Minimum labeled boundaryBCE, retain nativeBCE comparator',
                 'uses_test_predictions_or_scores_for_selection': False, 'not_a_validated_transfer_selector': True,
                 'incumbent_31_accuracy': 0.669}
    save_json(STATE / 'selection.json', selection)
    exports = [export_candidate(f'BN31_{calibration_choice["method"]}', ROOT / calibration_choice['checkpoint']),
               export_candidate('lowLR_boundary_best', Path(low_choice['path']))]
    save_json(STATE / 'independent_review.json', {'passed': True, 'resume_bridge_verified': True,
              'all10_epoch_dev_metric_recalculations_passed': True, 'BN_fit512_only_no_parameter_updates': True,
              'snapshot_policy_35_40_verified': True, 'global_best_native_and_boundary_retained': True,
              'latest_full_resume_at_epoch40': True, 'exported_candidates': exports, 'selection': selection,
              'no_automatic_upload': True, 'competition_improvement_claimed': False, 'B1_started': False})
    report = ['# 稳定性对照与权重保存结果', '',
              '本轮先对固定31/34/37/40权重，只用同一512张训练图重估BN；分别使用原历史混合与原图两种配方，无梯度、可学习参数不变。随后从完整30轮状态新增10轮低学习率分支，其他条件不变；有效学习率为原轨迹的四分之一，含最低学习率同比缩放。', '',
              '| 固定轮次 | BN统计 | 原图dev256Acc | 两边界平均BCE | 边界最差类别召回 |', '|---|---|---:|---:|---:|']
    report.extend(f"| {row['epoch']} | {row['method']} | {row['raw_accuracy']:.2%} | {row['boundary_bce']:.4f} | {row['boundary_worst_class_recall']:.2%} |" for row in bn_results)
    report.extend(['', '| 分支 | 相邻轮平均改判数（dev256） | 相邻排序平均相关 | 平均共同分数移动绝对值 |', '|---|---:|---:|---:|'])
    for name in ('original_LR', 'quarter_LR'):
        values = comparison[name]
        report.append(f"| {name} | {values['adjacent_prediction_flip_mean']:.2f} | {values['adjacent_Spearman_mean']:.4f} | {values['mean_absolute_common_logit_change']:.4f} |")
    report.extend(['', '以上为反复使用的标注开发诊断，不能当独立外部验证。稳定并不自动代表准确，完整逐条件与召回记录见BN_comparison.csv和lowLR_comparison.csv。低学习率分支同时改变早期有效收敛速度，不代表最终性能上限。', '',
                   f"保存规则已执行：固定35/40轮快照；全局原图BCE最佳为{retention['global_best']['native_bce']['epoch']}轮，边界BCE最佳为{low_choice['epoch']}轮；最后完整恢复点为40轮/7000总更新，包含优化器与随机状态。没有逐轮累积完整优化器文件。逐轮指标和开发预测全部保留。", '',
                   f"开发集冻结候选：BN采用31轮锚点的{calibration_choice['method']}重估，低学习率分支采用{low_choice['epoch']}轮边界BCE最佳。选点发生在新测试推理之前，未使用测试比例、阈值搜索或排行榜选择；该代理指标仍未证明能预测迁移成绩。即使本地回退也保留失败证据，不称作改进。", '',
                   '两份候选各完整测试推理一次，格式/概率/顺序和开发分批重放通过，供手动反馈；实际新成绩均未知，31轮0.669参照不变。没有组合BN与低学习率收益、自动提交、补种子或启动B1。', ''])
    report.extend(f"- {row['method']}：`{row['submission']}`，权重epoch{row['epoch']}，CSV SHA256 `{row['submission_sha256']}`。" for row in exports)
    (STATE / '稳定性与保存策略结果.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    save_json(STATE / 'handoff.json', {'state': 'completed_BN_and_lowLR_controls_and_retention_verified', 'report': str((STATE / '稳定性与保存策略结果.md').relative_to(ROOT)),
              'selection': selection, 'exports': exports, 'competition_accuracy_unknown': True, 'incumbent_accuracy': 0.669,
              'next_action': 'Review both controlled comparisons and candidate CSVs; no auto-upload or further training.', 'B1_paused': True})
    status('completed', new_training_epochs=10, exported_candidates=2, current_reference=0.669)
    common.event('stability_controls_completed', selection=selection)


def main():
    common.runtime.configure()
    common.STATE = STATE
    with run_lock(STATE / 'queue'):
        stop = threading.Event()
        monitor = threading.Thread(target=common.monitor, args=(stop,), daemon=True)
        monitor.start()
        try:
            configuration, records, batches = prepare()
            training_precision = (torch.get_float32_matmul_precision(), torch.backends.cuda.matmul.allow_tf32,
                                  torch.backends.cudnn.allow_tf32)
            bn_results = bn_experiment(records, batches)
            torch.set_float32_matmul_precision(training_precision[0])
            torch.backends.cuda.matmul.allow_tf32 = training_precision[1]
            torch.backends.cudnn.allow_tf32 = training_precision[2]
            lowLR_experiment(configuration)
            final_review(bn_results)
        except Exception as error:
            status('failed', error=repr(error), traceback=traceback.format_exc(), no_automatic_retry=True)
            raise
        finally:
            stop.set()
            monitor.join(timeout=2)


if __name__ == '__main__':
    main()

from collections import Counter
from datetime import datetime
import gc
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.stats import spearmanr
import torch

import full_image_v1_memory as runtime
from audit_competition_update import read_csv, require, save_json, write_csv
from canonical95 import run_lock
from src.data import file_sha256
from src.models import build_model


STATE = ROOT / 'research/prediction_volatility_v1_20261126'
EARLY = ROOT / 'research/early_checkpoint_scan_v1_20261126'
LATER = ROOT / 'research/continue_checkpoint_scan_v1_20261126'
EPOCHS = tuple(range(15, 41))
PAIRS = ((18, 19), (33, 34), (39, 40))
SCORES = {20: 0.634, 22: 0.660, 31: 0.669, 37: 0.664}


def timestamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def folder(epoch):
    return EARLY if epoch <= 30 else LATER


def checkpoint(epoch):
    return folder(epoch) / f'checkpoints/epoch{epoch:03d}.pt'


def read_predictions(epoch, name):
    directory = folder(epoch) / f'epoch{epoch:03d}'
    receipt = json.loads((directory / 'verification.json').read_text(encoding='utf-8'))
    key = 'test_predictions_sha256' if name == 'test_predictions.csv' else 'dev_predictions_sha256'
    require(file_sha256(directory / name) == receipt[key], 'Saved prediction identity differs')
    rows = read_csv(directory / name)
    return [{**row, 'logit': float(row['logit']), 'probability': float(row['probability']),
             'prediction': int(row['prediction']), 'label': int(row['label'])} for row in rows]


def static_diagnostics():
    saved_test = {epoch: read_predictions(epoch, 'test_predictions.csv') for epoch in EPOCHS}
    dev = {epoch: read_predictions(epoch, 'dev_diagnostic_predictions.csv') for epoch in EPOCHS}
    records = [json.loads(line) for line in (ROOT / 'runs/FI1R1_npr_full512_history_s17/metrics.jsonl').read_text(encoding='utf-8').splitlines()]
    original = {row['epoch']: row for row in records}
    per_epoch = []
    for epoch in EPOCHS:
        tests = saved_test[epoch]
        require(len(tests) == 1000 and all(row['label'] == -1 for row in tests), 'Unexpected test role')
        selected = [row for row in dev[epoch] if row['condition'] == 'raw']
        logits = np.asarray([row['logit'] for row in tests])
        values = original[epoch]
        row = {'epoch': epoch, 'learning_rate': values['learning_rate'], 'train_accuracy': values['train_accuracy'],
               'native_dev1200_accuracy': values['dev']['accuracy'], 'native_dev1200_AUC': values['dev']['auc'],
               'native_dev1200_bce': values['dev']['bce'], 'dev1200_real_recall': values['dev']['real_recall'],
               'dev1200_AI_recall': values['dev']['fake_recall'],
               'test_predicted_AI': sum(row['prediction'] for row in tests), 'test_mean_logit': float(logits.mean()),
               'test_median_logit': float(np.median(logits)), 'test_logit_std': float(logits.std()),
               'test_absolute_logit_below0_5_count': int((np.abs(logits) < 0.5).sum())}
        for label in (0, 1):
            row[f'raw_dev256_class{label}_mean_logit'] = float(np.mean([item['logit'] for item in selected if item['label'] == label]))
        per_epoch.append(row)
    write_csv(STATE / 'per_epoch_diagnostics.csv', per_epoch)
    adjacent = []
    for first, second in zip(EPOCHS, EPOCHS[1:]):
        before, after = saved_test[first], saved_test[second]
        require([row['image_id'] for row in before] == [row['image_id'] for row in after], 'Saved test order differs')
        old = np.asarray([row['logit'] for row in before])
        new = np.asarray([row['logit'] for row in after])
        changes = new - old
        old_dev = [row for row in dev[first] if row['condition'] == 'raw']
        new_dev = [row for row in dev[second] if row['condition'] == 'raw']
        require([row['image_id'] for row in old_dev] == [row['image_id'] for row in new_dev], 'Dev panel order differs')
        result = {'first_epoch': first, 'second_epoch': second,
                  'AI_before': int((old >= 0).sum()), 'AI_after': int((new >= 0).sum()),
                  'prediction_flips': int(np.sum((old >= 0) != (new >= 0))),
                  'real_to_AI': int(np.sum((old < 0) & (new >= 0))),
                  'AI_to_real': int(np.sum((old >= 0) & (new < 0))),
                  'test_mean_logit_delta': float(changes.mean()), 'test_median_logit_delta': float(np.median(changes)),
                  'test_logit_delta_std': float(changes.std()),
                  'fraction_logits_increased': float(np.mean(changes > 0)),
                  'test_rank_Spearman': float(spearmanr(old, new).statistic)}
        for label in (0, 1):
            result[f'dev_class{label}_mean_logit_delta'] = float(np.mean([last['logit'] - initial['logit'] for initial, last in
                                                                       zip(old_dev, new_dev) if initial['label'] == label]))
        adjacent.append(result)
    write_csv(STATE / 'adjacent_prediction_changes.csv', adjacent)
    known = []
    for epoch, score in SCORES.items():
        receipt = json.loads((folder(epoch) / f'epoch{epoch:03d}/verification.json').read_text(encoding='utf-8'))
        require(file_sha256(ROOT / receipt['submission']) == receipt['submission_sha256'], 'Scored submission identity differs')
        count = sum(row['prediction'] for row in saved_test[epoch])
        correct = round(1000 * score)
        require((correct - 500 + count) % 2 == 0, 'Aggregate confusion assumptions inconsistent')
        true_AI = (correct - 500 + count) // 2
        false_AI = count - true_AI
        known.append({'epoch': epoch, 'score': score, 'predicted_AI': count,
                      'conditional_true_AI': true_AI, 'conditional_AI_as_real': 500 - true_AI,
                      'conditional_true_real': 500 - false_AI, 'conditional_real_as_AI': false_AI,
                      'conditional_AI_recall': true_AI / 500, 'conditional_real_recall': (500 - false_AI) / 500,
                      'submission': receipt['submission'], 'submission_sha256': receipt['submission_sha256']})
    write_csv(STATE / 'reported_score_comparison.csv', known)
    return per_epoch, adjacent, known


def vector_difference(first, second, names):
    old = torch.cat([first[name].detach().cpu().float().flatten() for name in names])
    new = torch.cat([second[name].detach().cpu().float().flatten() for name in names])
    return {'absolute_l2': float(torch.linalg.vector_norm(new - old)),
            'relative_l2': float(torch.linalg.vector_norm(new - old) / torch.linalg.vector_norm(old).clamp_min(1e-12))}


def buffer_diagnostics():
    runtime.configure()
    experiment = runtime.experiment
    parent = experiment.parent
    experiment.strict_setup()
    model = build_model('npr').cuda()
    module_metadata = [{'name': name, 'channels': module.num_features, 'momentum': module.momentum, 'epsilon': module.eps}
                       for name, module in model.named_modules() if isinstance(module, torch.nn.BatchNorm2d)]
    save_json(STATE / 'BatchNorm_inventory.json', {'layers': len(module_metadata), 'modules': module_metadata,
              'default_running_update': '(1-momentum)*running + momentum*current_batch',
              'at_momentum0_1_last22batches_weight': 1 - 0.9 ** 22, 'original_batches_per_epoch': 175,
              'training_normalization': 'Batch statistics', 'evaluation_normalization': 'Running statistics'})
    dev = experiment.current.read_split(experiment.current.MANIFEST, 'dev')
    by_id = {row['image_id']: row for row in dev}
    panel_ids = json.loads((parent.STATE / 'panels.json').read_text(encoding='utf-8'))['dev']
    panel = [by_id[identity] for identity in panel_ids]
    require(Counter(int(row['label']) for row in panel) == {0: 128, 1: 128}, 'Fixed dev panel differs')
    requests = [(row, 'raw') for row in panel]
    results = []
    state_changes = []
    for first_epoch, second_epoch in PAIRS:
        states = {}
        for epoch in (first_epoch, second_epoch):
            receipt = json.loads((folder(epoch) / f'checkpoints/epoch{epoch:03d}_verification.json').read_text(encoding='utf-8'))
            require(file_sha256(checkpoint(epoch)) == receipt['checkpoint_sha256'], 'Snapshot hash changed')
            states[epoch] = torch.load(checkpoint(epoch), map_location='cpu', weights_only=False)['model']
        buffers = [name for name in states[first_epoch] if name.endswith(('running_mean', 'running_var', 'num_batches_tracked'))]
        parameters = [name for name in states[first_epoch] if name not in buffers]
        state_changes.append({'first_epoch': first_epoch, 'second_epoch': second_epoch,
                              'learned_parameters': vector_difference(states[first_epoch], states[second_epoch], parameters),
                              'BN_running_means': vector_difference(states[first_epoch], states[second_epoch],
                                  [name for name in buffers if name.endswith('running_mean')]),
                              'BN_running_variances': vector_difference(states[first_epoch], states[second_epoch],
                                  [name for name in buffers if name.endswith('running_var')]),
                              'classifier_bias_before': float(states[first_epoch]['fc1.bias'][0]),
                              'classifier_bias_after': float(states[second_epoch]['fc1.bias'][0])})
        for weight_epoch in (first_epoch, second_epoch):
            for buffer_epoch in (first_epoch, second_epoch):
                save_json(STATE / 'status.json', {'phase': 'dev_only_BN_buffer_diagnostic', 'at': timestamp(),
                          'learned_weight_epoch': weight_epoch, 'running_buffer_epoch': buffer_epoch})
                combined = {name: states[buffer_epoch][name] if name in buffers else value
                            for name, value in states[weight_epoch].items()}
                model.load_state_dict(combined, strict=True)
                predictions = experiment.predict(model, experiment.FullEvaluation(requests))
                reference = [row for row in read_predictions(weight_epoch, 'dev_diagnostic_predictions.csv') if row['condition'] == 'raw']
                require([row['image_id'] for row in predictions] == [row['image_id'] for row in reference], 'Same-input ID mismatch')
                metrics = parent.metrics(predictions)
                if weight_epoch == buffer_epoch:
                    difference = max(abs(row['logit'] - stored['logit']) for row, stored in zip(predictions, reference))
                    require(difference <= 1e-4 and [row['prediction'] for row in predictions] ==
                            [row['prediction'] for row in reference], 'Original fixed-weight replay differs')
                else:
                    difference = None
                write_csv(STATE / f'weights{weight_epoch:03d}_buffers{buffer_epoch:03d}_dev.csv', predictions)
                results.append({'pair': f'{first_epoch}-{second_epoch}', 'learned_weight_epoch': weight_epoch,
                                'running_buffer_epoch': buffer_epoch, 'diagonal_original_replay_max_difference': difference,
                                'metrics': metrics, 'AI_predictions': sum(row['prediction'] for row in predictions),
                                'prediction_flips_from_own_buffers': sum(row['prediction'] != stored['prediction']
                                                                       for row, stored in zip(predictions, reference))})
        gc.collect()
    save_json(STATE / 'BN_swap_results.json', {'passed': True, 'results': results, 'state_changes': state_changes,
              'only_running_mean_var_and_batch_counters_swapped': True, 'learned_parameters_unchanged_within_each_weight_epoch': True,
              'inputs': 'Fixed labeleddev256,originalRGB512,strictFP32,threshold0.5',
              'no_training_no_test_inference_no_exported_model': True,
              'interpretation_limit': 'Off-diagonal buffers belong to different learned features. Their effect shows sensitivity to running statistics, not a valid deployable repair or the fraction of test error causally explained.'})
    return results, state_changes


def main():
    STATE.mkdir(parents=True, exist_ok=True)
    with run_lock(STATE / 'audit'):
        contract = json.loads((STATE / 'contract.json').read_text(encoding='utf-8'))
        require(contract['buffer_swap_pairs'] == [list(pair) for pair in PAIRS], 'Registered diagnostic pairs differ')
        save_json(STATE / 'status.json', {'phase': 'saved_prediction_statistics', 'at': timestamp()})
        per_epoch, adjacent, known = static_diagnostics()
        bn, changes = buffer_diagnostics()
        save_json(STATE / 'results.json', {'passed': True, 'at': timestamp(), 'script_sha256': file_sha256(Path(__file__)),
                  'contract_sha256': file_sha256(STATE / 'contract.json'), 'per_epoch': per_epoch,
                  'adjacent_changes': adjacent, 'reported_scores': known, 'BN_buffer_swaps': bn, 'state_changes': changes,
                  'no_new_training': True, 'no_new_test_inference': True, 'no_checkpoint_threshold_or_model_selected': True})
        save_json(STATE / 'status.json', {'phase': 'completed', 'at': timestamp(), 'BN_dev_only_evaluations': len(bn)})
        print(json.dumps({'passed': True, 'saved_epochs_analyzed': len(EPOCHS), 'BN_dev_only_evaluations': len(bn),
                          'no_training': True, 'no_new_test_inference': True}), flush=True)


if __name__ == '__main__':
    main()

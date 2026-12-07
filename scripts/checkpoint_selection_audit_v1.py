from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np

import full_image_v1_memory as runtime
from audit_competition_update import read_csv, require, save_json, write_csv
from canonical95 import run_lock
from src.data import file_sha256


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/checkpoint_selection_v1_20261126'
SNAPSHOTS = ROOT / 'research/full512_epoch_comparison_20261125'
EPOCHS = (31, 46, 56, 96)


def timestamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def main():
    runtime.configure()
    experiment = runtime.experiment
    parent = experiment.parent
    STATE.mkdir(parents=True, exist_ok=True)
    with run_lock(STATE / 'evaluation'):
        contract = json.loads((STATE / 'audit_contract.json').read_text(encoding='utf-8'))
        require(contract['epochs'] == list(EPOCHS) and not contract['training_or_test_inference'], 'Audit scope changed')
        configuration = json.loads(runtime.CONFIG.read_text(encoding='utf-8'))
        for relative, expected in configuration['source_and_dataset_hashes'].items():
            require(file_sha256(ROOT / relative) == expected, 'Frozen source changed: ' + relative)
        experiment.strict_setup()
        dev = experiment.current.read_split(experiment.current.MANIFEST, 'dev')
        by_id = {row['image_id']: row for row in dev}
        panel_ids = json.loads((parent.STATE / 'panels.json').read_text(encoding='utf-8'))['dev']
        panel = [by_id[identity] for identity in panel_ids]
        require(len(panel) == 256 and Counter(int(row['label']) for row in panel) == {0: 128, 1: 128}, 'Dev panel differs')
        conditions = (*parent.CONDITIONS, *parent.BOUNDARIES)
        requests = [(row, condition) for condition in conditions for row in panel]
        records = [json.loads(line) for line in (runtime.FOLDER / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()]
        training_by_epoch = {row['epoch']: row for row in records}
        summaries = []
        started = time.monotonic()
        for epoch in EPOCHS:
            save_json(STATE / 'status.json', {'phase': 'dev_only_evaluation', 'epoch': epoch, 'at': timestamp()})
            receipt = json.loads((SNAPSHOTS / f'epoch{epoch:03d}/verification.json').read_text(encoding='utf-8'))
            checkpoint = ROOT / receipt['checkpoint']
            require(file_sha256(checkpoint) == receipt['checkpoint_sha256'], 'Frozen checkpoint differs')
            output = STATE / f'epoch{epoch:03d}_dev_predictions.csv'
            if output.exists():
                predictions = read_csv(output)
                predictions = [{**row, 'label': int(row['label']), 'prediction': int(row['prediction']),
                                'logit': float(row['logit']), 'probability': float(row['probability'])} for row in predictions]
            else:
                model, saved = parent.load_model(checkpoint)
                require(saved.get('epoch', saved.get('best', {}).get('epoch')) == epoch, 'Wrong checkpoint epoch')
                predictions = experiment.predict(model, experiment.FullEvaluation(requests))
                del model
                write_csv(output, predictions)
            require([(row['image_id'], row['condition']) for row in predictions] ==
                    [(row['image_id'], condition) for row, condition in requests], 'Evaluation ID/order differs')
            require(all(row['label'] == int(by_id[row['image_id']]['label']) and
                        row['prediction'] == int(row['logit'] >= 0) for row in predictions), 'Label or threshold mismatch')
            metrics = parent.summarize(predictions)
            recomputed = {}
            for condition in conditions:
                selected = [row for row in predictions if row['condition'] == condition]
                labels = np.asarray([row['label'] for row in selected])
                logits = np.asarray([row['logit'] for row in selected])
                require(np.isfinite(logits).all() and len(selected) == 256, 'Invalid labeled panel')
                result = {'accuracy': float(np.mean((logits >= 0) == labels)),
                          'bce': float(np.mean(np.logaddexp(0, logits) - labels * logits)),
                          'real_recall': float(np.mean(logits[labels == 0] < 0)),
                          'fake_recall': float(np.mean(logits[labels == 1] >= 0))}
                require(all(abs(value - metrics[condition][name]) <= 1e-10 for name, value in result.items()),
                        'Independent metric recomputation differs')
                recomputed[condition] = result
            summaries.append({'epoch': epoch, 'checkpoint_sha256': receipt['checkpoint_sha256'],
                              'native_dev1200_original_record': training_by_epoch[epoch]['dev'],
                              'train_bce': training_by_epoch[epoch]['train_bce'],
                              'processing_panel': metrics,
                              'six_training_history_mean_accuracy': float(np.mean([metrics[name]['accuracy'] for name in parent.CONDITIONS[1:]])),
                              'two_boundary_mean_accuracy': float(np.mean([metrics[name]['accuracy'] for name in parent.BOUNDARIES])),
                              'two_boundary_mean_bce': float(np.mean([metrics[name]['bce'] for name in parent.BOUNDARIES])),
                              'worst_condition_class_recall': min(metrics[name][metric] for name in conditions for metric in ('real_recall', 'fake_recall')),
                              'prediction_csv_sha256': file_sha256(output), 'independent_metric_recomputation_passed': True})
            print(json.dumps(summaries[-1], ensure_ascii=False), flush=True)
        table = [{name: summary[name] for name in ('epoch', 'train_bce', 'six_training_history_mean_accuracy',
                  'two_boundary_mean_accuracy', 'two_boundary_mean_bce', 'worst_condition_class_recall')}
                 | {'native_dev_accuracy': summary['native_dev1200_original_record']['accuracy'],
                    'native_dev_bce': summary['native_dev1200_original_record']['bce']} for summary in summaries]
        write_csv(STATE / 'checkpoint_comparison.csv', table)
        save_json(STATE / 'audit_results.json', {'passed': True, 'at': timestamp(), 'contract_sha256': file_sha256(STATE / 'audit_contract.json'),
                  'audit_script_sha256': file_sha256(Path(__file__)), 'epoch_summaries': summaries,
                  'training_started': False, 'test_images_or_predictions_read': False, 'model_or_threshold_selected': False,
                  'development_only_posthoc_diagnostic': True, 'wall_seconds': time.monotonic() - started})
        save_json(STATE / 'status.json', {'phase': 'completed', 'at': timestamp(), 'no_new_training': True})


if __name__ == '__main__':
    main()

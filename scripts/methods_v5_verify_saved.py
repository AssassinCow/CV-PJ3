import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import methods_v5 as runtime


def verify(variant):
    folder = runtime.RUNS[variant]
    records = runtime.bridge.read_metrics(folder / 'metrics.jsonl')
    require = runtime.require
    require(len(records) == 40 and records[-1]['global_step'] == 7000, 'Trajectory incomplete')
    template = runtime.read_csv(runtime.DATA / 'sample_submission.csv')
    development, panel = runtime.bridge.panels()
    manifests, summary, group_rows = [], [], []
    previous = {}
    for record in records:
        epoch = record['epoch']
        for kind in ('raw', 'ema'):
            checkpoint = folder / f'checkpoints/{kind}/epoch{epoch:03d}.pt'
            receipt = runtime.bridge.load_json(folder / f'verification/{kind}/epoch{epoch:03d}.json')
            require(runtime.file_sha256(checkpoint) == receipt['checkpoint_sha256'], 'Checkpoint file hash differs')
            saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
            require(saved['epoch'] == epoch and saved['kind'] == kind, 'Checkpoint epoch/kind differs')
            require(runtime.bridge.digest(saved['model']) == receipt['model_state_sha256'], 'Model state hash differs')
            require(all(bool(torch.isfinite(value).all()) for value in saved['model'].values()), 'Nonfinite parameter')
            tests = runtime.shared.numeric(runtime.read_csv(folder / f'test/{kind}/epoch{epoch:03d}.csv'))
            runtime.shared.check_test(tests, template)
            require(runtime.file_sha256(folder / f'test/{kind}/epoch{epoch:03d}.csv') == receipt['test_predictions_sha256'], 'Prediction file changed')
            native = runtime.shared.numeric(runtime.read_csv(folder / f'dev/{kind}/epoch{epoch:03d}.csv'))
            require([row['image_id'] for row in native] == [row['image_id'] for row in development], 'Dev order differs')
            metrics = runtime.shared.independent_metrics(native)
            for metric, value in metrics.items():
                require(abs(value - record['weights'][kind]['dev'][metric]) < 1e-10, 'Independent metric differs')
            probabilities = np.array([row['probability'] for row in tests])
            results = {'variant': variant, 'kind': kind, 'epoch': epoch, **metrics,
                       'predicted_AI': sum(row['prediction'] for row in tests),
                       'test_probability_p10': float(np.quantile(probabilities, 0.1)),
                       'test_probability_p50': float(np.quantile(probabilities, 0.5)),
                       'test_probability_p90': float(np.quantile(probabilities, 0.9))}
            if kind in previous:
                results.update({f'adjacent_{key}': value for key, value in runtime.shared.delta(previous[kind], tests).items()})
            summary.append(results)
            previous[kind] = tests
            manifests.append({'variant': variant, 'kind': kind, 'epoch': epoch,
                              'checkpoint': str(checkpoint.relative_to(runtime.ROOT)),
                              'checkpoint_sha256': receipt['checkpoint_sha256'], 'model_state_sha256': receipt['model_state_sha256'],
                              'predictions_sha256': receipt['test_predictions_sha256']})
            if epoch in (10, 20, 34, 40):
                groups = runtime.bridge.history.grouped_metrics(native, development)
                runtime.save_json(runtime.STATE / f'independent/{variant}/{kind}_epoch{epoch:03d}_groups.json', groups)
            del saved
    runtime.table(runtime.STATE / f'checkpoint_manifest_{variant}.csv', manifests)
    runtime.table(runtime.STATE / f'independent/{variant}/recomputed_epoch_metrics.csv', summary)
    selected = runtime.bridge.load_json(runtime.STATE / f'delivery/{variant}/verification.json')['candidates']
    for candidate in selected:
        rows = runtime.read_csv(runtime.ROOT / candidate['submission'])
        require(len(rows) == 1000 and list(rows[0]) == ['image_id', 'label'], 'Submission shape differs')
        require([row['image_id'] for row in rows] == [row['image_id'] for row in template], 'Submission order differs')
        tests = runtime.read_csv(folder / f'test/{candidate["kind"]}/epoch{candidate["epoch"]:03d}.csv')
        require([int(row['label']) for row in rows] == [int(float(row['logit']) >= 0) for row in tests], 'Submission threshold differs')
        require(runtime.file_sha256(runtime.ROOT / candidate['submission']) == candidate['submission_sha256'], 'Submission hash differs')
    runtime.save_json(runtime.STATE / f'independent/{variant}/verification.json',
                      {'passed': True, 'all_80_checkpoint_hashes_and_states_verified': True,
                       'all_80_development_and_test_files_checked': True, 'candidate_count': len(selected),
                       'metrics_independently_recomputed': True, 'threshold': 0.5, 'competition_accuracy': None})
    print(f'{variant}:80savedstates_and_prediction_files_verified', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', choices=runtime.VARIANTS, required=True)
    verify(parser.parse_args().variant)

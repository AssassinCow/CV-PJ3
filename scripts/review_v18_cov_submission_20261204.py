import argparse
import gc
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from representation_v18 import common as shared
from representation_v18.diagnostics import reference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--blocks', nargs='+', type=int, default=[36, 37, 38])
    options = parser.parse_args()
    shared.verify()
    shared.setup(17)
    destination = ROOT / 'research/competition_feedback_20261204/V18_C_COV32_checkpoint_review'
    conditions = ('A_raw', 'A_scale', 'A_pre420', 'A_mid420', 'R_mid')
    members = shared.role('select600')
    results = []
    for block in options.blocks:
        folder = destination / f'block{block:03d}'
        checkpoint = shared.run_path('C_COV32_s17') / f'checkpoints/raw/block{block:03d}.pt'
        receipt_path = folder / 'review.json'
        if receipt_path.exists():
            receipt = shared.load(receipt_path)
            shared.require(receipt['checkpoint_sha256'] == shared.digest(checkpoint), 'Checkpoint changed')
            shared.require(receipt['predictions_sha256'] == shared.digest(folder / 'select600.csv'), 'Predictions changed')
            results.append(receipt)
            print(json.dumps(receipt, ensure_ascii=False), flush=True)
            continue
        model, loaded = reference('C_COV32_s17', block)
        dataset = shared.EvaluationImages(members, conditions)
        batches = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0, collate_fn=shared.collate)
        rows = shared.predict(model, batches)
        native = [row for row in rows if row['condition'] == 'A_raw']
        previous = shared.numeric(shared.read_rows(shared.run_path('C_COV32_s17') / f'select/raw/block{block:03d}.csv'))
        shared.require([row['image_id'] for row in native] == [row['image_id'] for row in previous], 'Native ID order differs')
        maximum_error = max(abs(row['logit'] - before['logit']) for row, before in zip(native, previous))
        shared.require(maximum_error == 0, 'Native FP32 replay differs')
        shared.table(folder / 'select600.csv', rows)
        receipt = {
            'name': 'C_COV32_s17', 'block': block,
            'checkpoint': str(loaded.relative_to(ROOT)), 'checkpoint_sha256': shared.digest(loaded),
            'predictions_sha256': shared.digest(folder / 'select600.csv'),
            'role_sha256': shared.digest(shared.STATE / 'roles/select600.csv'),
            'native_replay_maximum_error': maximum_error,
            'metrics': shared.condition_metrics(rows), 'precision': 'FP32',
            'EMA': False, 'new_training': False, 'test_inference': False,
            'selection_status': 'exploratory supplement after viewing frozen test distributions',
        }
        shared.save(receipt_path, receipt)
        results.append(receipt)
        print(json.dumps(receipt, ensure_ascii=False), flush=True)
        del model, batches, dataset, rows
        gc.collect()
        torch.cuda.empty_cache()
    shared.save(destination / 'supplemental_review.json', {
        'date': '2026-12-04', 'timezone': 'Asia/Shanghai', 'states': results,
        'ordinary_only': True, 'new_training': False, 'test_inference': False,
        'historical_V18_results_unchanged': True,
    })


if __name__ == '__main__':
    main()

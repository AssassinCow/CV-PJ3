from collections import defaultdict
import json

import numpy as np
import torch

import architecture_methods_v1 as architecture
from audit_competition_update import read_csv, require, save_json, write_csv
from src.data import file_sha256
from src.models import build_model


STATE = architecture.STATE / 'native_tiles_diagnostic'


def tile_predict(model, batches):
    result = []
    mean, std = architecture.bridge.normalization()
    model.eval()
    with architecture.bridge.inference_settings(), torch.inference_mode():
        for batch in batches:
            images = batch['images'].cuda(non_blocking=True)
            tiles = torch.stack([images[:, :, top:top + 256, left:left + 256]
                                 for top, left in ((0, 0), (0, 256), (256, 0), (256, 256))], dim=1)
            tiles = tiles.flatten(0, 1)
            logits = torch.cat([model((tiles[start:start + 16] - mean) / std).float().flatten()
                                for start in range(0, len(tiles), 16)]).reshape(len(images), 4).cpu()
            require(bool(torch.isfinite(logits).all()), 'Nonfinite tile output')
            for index, values in enumerate(logits):
                logit = float(values.mean())
                result.append({'image_id': batch['image_ids'][index], 'label': int(batch['labels'][index]),
                               'condition': batch['conditions'][index], 'logit': logit,
                               'probability': float(torch.sigmoid(torch.tensor(logit, dtype=torch.float64))),
                               'prediction': int(logit >= 0), 'view_count': 4,
                               'tile0_logit': float(values[0]), 'tile1_logit': float(values[1]),
                               'tile2_logit': float(values[2]), 'tile3_logit': float(values[3]),
                               'tile_disagreement': bool((values >= 0).any() and (values < 0).any())})
    return result


def main():
    architecture.bridge.current.setup()
    development, selected = architecture.bridge.panels()
    requests = [(row, condition) for condition in ('raw', 'JPEG75') for row in selected]
    candidates = [('J0_NPR', architecture.bridge.load_json(architecture.bridge.STATE / 'delivery/J0/primary/verification.json'))]
    for method in architecture.RUNS:
        summary = architecture.bridge.load_json(architecture.STATE / 'delivery' / method / 'summary.json')
        candidates.append((method, next(row for row in summary['candidates'] if row['role'] == 'primary')))
    output = []
    selected_ids = {row['image_id'] for row in selected}
    for method, candidate in candidates:
        source = architecture.ROOT / candidate['checkpoint']
        require(file_sha256(source) == candidate['checkpoint_sha256'], 'Frozen source changed')
        saved = torch.load(source, map_location='cpu', weights_only=False)
        model = (build_model('npr') if method == 'J0_NPR' else architecture.models.build_model(method)).cuda()
        model.load_state_dict(saved['model'])
        receipt = STATE / method / 'verification.json'
        if receipt.exists():
            stored = architecture.bridge.load_json(receipt)
            require(stored['checkpoint_sha256'] == candidate['checkpoint_sha256'], 'Diagnostic source changed')
            output.extend(stored['comparisons'])
            continue
        architecture.status('native_tile_development_diagnostic', method=method)
        predictions = tile_predict(model, architecture.bridge.loader(architecture.bridge.full.FullEvaluation(requests)))
        original = [row for row in read_csv((architecture.ROOT / candidate['submission']).parent / 'development_predictions.csv')
                    if row['image_id'] in selected_ids and row['condition'] in {'raw', 'JPEG75'}]
        original_by_key = {(row['image_id'], row['condition']): row for row in original}
        require(set(original_by_key) == {(row['image_id'], row['condition']) for row in predictions}, 'Diagnostic IDs differ')
        comparisons = []
        for condition in ('raw', 'JPEG75'):
            tiled = [row for row in predictions if row['condition'] == condition]
            full = [{**original_by_key[(row['image_id'], condition)], 'label': row['label'],
                     'prediction': int(original_by_key[(row['image_id'], condition)]['prediction']),
                     'logit': float(original_by_key[(row['image_id'], condition)]['logit']),
                     'probability': float(original_by_key[(row['image_id'], condition)]['probability'])} for row in tiled]
            for name, rows in [('full512', full), ('native4x256_mean_logit', tiled)]:
                comparisons.append({'method': method, 'epoch': candidate['epoch'], 'condition': condition, 'input': name,
                                    **architecture.bridge.history.metrics(rows)})
            paired = {'condition': condition, 'flips': sum(first['prediction'] != second['prediction'] for first, second in zip(full, tiled)),
                      'corrected_errors': sum(first['prediction'] != first['label'] and second['prediction'] == second['label']
                                              for first, second in zip(full, tiled)),
                      'new_errors': sum(first['prediction'] == first['label'] and second['prediction'] != second['label']
                                       for first, second in zip(full, tiled)),
                      'images_with_tile_disagreement': sum(row['tile_disagreement'] for row in tiled)}
            save_json(STATE / method / f'paired_{condition}.json', paired)
        write_csv(STATE / method / 'tile_development_predictions.csv', predictions)
        save_json(receipt, {'passed': True, 'checkpoint_sha256': candidate['checkpoint_sha256'], 'comparisons': comparisons,
                  'new_training_updates': 0, 'test_images_read': 0, 'candidate_selection_changed': False,
                  'limits': 'Same512pixels, new256boundaries/receptivecontext/aggregation together; not proof of semantic understanding'})
        output.extend(comparisons)
        del model, saved
        torch.cuda.empty_cache()
    write_csv(STATE / 'comparison.csv', output)
    print(json.dumps({'completed': True, 'models': 3, 'conditions': 2, 'new_training_updates': 0, 'test_images': 0}), flush=True)


if __name__ == '__main__':
    main()

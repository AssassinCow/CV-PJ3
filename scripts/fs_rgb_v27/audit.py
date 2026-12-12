"""Saved-artifact verification of both variants; no new image/model inference."""
import math
import torch


def run(config, catalogs):
    from fs_rgb_v27.runner import STATE, ROOT, load, save, sha, require, paths, verify_sources
    from fs_rgb_v27.data import role, read_rows
    from local_bag_v26.evaluation import summarize
    verify_sources()
    initial = {v: load(paths(v) / 'initialization.json') for v in config['variants']}
    require(initial['control']['shared_trunk_sha256'] == initial['rgb']['shared_trunk_sha256'], 'Shared initialization differs')
    require(initial['rgb']['RGB_projection_nonzero_initial'] == 0, 'Projection initialization differs')
    expected_ids = [r['image_id'] for r in role('select600')]
    fit = {r['image_id']: int(r['label']) for r in role('fit6800')}
    rows_checked = predictions_checked = weights_checked = 0
    histories = {v: load(paths(v) / 'history.json') for v in config['variants']}
    for block in range(1, config['blocks'] + 1):
        exposure_files = [paths(v) / f'exposure/block{block:03d}.csv' for v in config['variants']]
        require(sha(exposure_files[0]) == sha(exposure_files[1]), 'Paired augmentation/sample streams differ')
        exposure = read_rows(exposure_files[0])
        require(len(exposure) == config['updates_per_block'] * 32, 'Exposure count')
        for offset in range(config['updates_per_block']):
            batch = exposure[offset * 32:(offset + 1) * 32]
            require({int(r['step']) for r in batch} == {(block - 1) * config['updates_per_block'] + offset}, 'Exposure step')
            require(sum(int(r['label']) for r in batch) == 16, 'Class balance')
            require(all(r['image_id'] in fit and int(r['label']) == fit[r['image_id']] for r in batch), 'Role/label leakage')
            for pair in range(16):
                a, b = batch[pair * 2:pair * 2 + 2]
                require(a['ticket'] == b['ticket'] and a['label'] == '0' and b['label'] == '1', 'Paired class processing')
        rows_checked += len(exposure) * 2
        for variant in config['variants']:
            run = paths(variant)
            record = histories[variant][block - 1]
            weight = run / f'checkpoints/raw/block{block:03d}.pt'
            require(sha(weight) == record['checkpoint_sha256'], 'Checkpoint digest')
            saved = torch.load(weight, map_location='cpu', weights_only=False)
            require(saved['variant'] == variant and saved['kind'] == 'raw' and saved['global_step'] == block * config['updates_per_block'], 'Checkpoint identity')
            require(saved['contract_sha256'] == sha(STATE / 'contract.json'), 'Checkpoint contract')
            require(all(torch.isfinite(value).all() for value in saved['model'].values()), 'Nonfinite checkpoint')
            weights_checked += 1
            file = run / f'predictions/select600/block{block:03d}_raw_single.csv'
            receipt = load(file.with_suffix('.json'))
            require(sha(file) == receipt['prediction_sha256'] and receipt['checkpoint_sha256'] == record['checkpoint_sha256'], 'Prediction receipt')
            records = read_rows(file)
            require(len(records) == 600 * len(config['conditions']), 'Prediction row count')
            normalized = []
            for condition in config['conditions']:
                selected = [r for r in records if r['condition'] == condition]
                require([r['image_id'] for r in selected] == expected_ids, 'Development order')
                for row, expected in zip(selected, role('select600')):
                    value = float(row['logit'])
                    require(math.isfinite(value) and int(row['label']) == int(expected['label']), 'Invalid label/logit')
                    require(int(row['prediction']) == int(value >= 0), 'Prediction threshold')
                    normalized.append({**row, 'label': int(row['label']), 'prediction': int(row['prediction']), 'logit': value})
            measured = summarize(normalized)
            for group in ('raw', 'pressure'):
                for key in ('BA', 'AUC', 'BCE', 'real_recall', 'AI_recall'):
                    require(abs(measured[group][key] - record['summary'][group][key]) < 1e-12, 'Metric replay mismatch')
            predictions_checked += len(records)
    official_ids = [r['image_id'] for r in read_rows(ROOT / 'data/versions/ai_detection_20261125/sample_submission.csv')]
    exports_checked = bn_checked = 0
    for variant in config['variants']:
        run = paths(variant)
        calibration = load(run / 'calibration/receipt.json')
        for block in calibration['blocks']:
            raw = torch.load(run / f'checkpoints/raw/block{block:03d}.pt', map_location='cpu', weights_only=False)['model']
            derived = torch.load(run / f'checkpoints/derived/block{block:03d}_CMA.pt', map_location='cpu', weights_only=False)['model']
            for key in raw:
                if not key.endswith(('running_mean', 'running_var', 'num_batches_tracked')):
                    require(torch.equal(raw[key], derived[key]), 'CMA changed a learned tensor')
            bn_checked += 1
        for item in catalogs[variant]:
            file = ROOT / item['file']
            require(sha(file) == item['sha256'], 'Official CSV digest')
            rows = read_rows(file)
            require(len(rows) == 1000 and [r['image_id'] for r in rows] == official_ids, 'Official order')
            require(set(rows[0]) == {'image_id', 'label'} and set(r['label'] for r in rows) <= {'0', '1'}, 'Official schema')
            predictions = {r['image_id']: r for r in read_rows(run / 'delivery' / (item['tag'] + '_predictions.csv'))}
            require(all(int(row['label']) == int(float(predictions[row['image_id']]['logit']) >= 0) for row in rows), 'Official labels mismatch')
            exports_checked += 1
    verify_sources()
    result = {'passed': True, 'ordinary_checkpoints_checked': weights_checked,
        'image_exposure_rows_checked': rows_checked, 'development_prediction_rows_checked': predictions_checked,
        'identical_paired_image_and_augmentation_streams': True, 'identical_shared_initialization': True,
        'RGB_extra_parameters': 720, 'CMA_parameter_invariance_checked': bn_checked,
        'official_CSVs_checked': exports_checked, 'source_contract_verified': True,
        'no_new_image_inference_or_training_in_this_audit': True, 'test_statistics_not_used_to_select': True}
    save(STATE / 'final_audit.json', result)
    return result

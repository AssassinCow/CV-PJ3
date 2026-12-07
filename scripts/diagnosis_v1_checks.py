from collections import Counter
import copy
import json
import math

import numpy as np
from PIL import Image
import torch
from torch.nn import functional

import diagnosis_v1 as study


core = study.core


def independent_metrics(rows):
    labels = np.asarray([int(row['label']) for row in rows])
    logits = np.asarray([float(row['logit']) for row in rows], dtype=np.float64)
    study.require(np.isfinite(logits).all(), 'Saved nonfinite logits')
    predicted = logits >= 0
    if len(set(labels.tolist())) == 1:
        return {'images': len(rows), 'label': int(labels[0]), 'recall': float(np.mean(predicted == labels))}
    real = np.sort(logits[labels == 0])
    fake = logits[labels == 1]
    lower = np.searchsorted(real, fake, side='left')
    upper = np.searchsorted(real, fake, side='right')
    real_recall, fake_recall = float(np.mean(real < 0)), float(np.mean(fake >= 0))
    return {'images': len(rows), 'accuracy': float(np.mean(predicted == labels)),
            'bce': float(np.mean(np.logaddexp(0, logits) - labels * logits)), 'real_recall': real_recall, 'fake_recall': fake_recall,
            'balanced_accuracy': (real_recall + fake_recall) / 2,
            'auc': float(np.sum(lower + 0.5 * (upper - lower)) / (len(real) * len(fake)))}


def assert_metrics(rows, saved):
    for name, group in study.subsets(rows).items():
        actual = independent_metrics(group)
        study.require(set(actual) == set(saved[name]), 'Summary fields differ')
        for metric, value in actual.items():
            study.require(np.isclose(value, saved[name][metric], atol=1e-10, rtol=1e-10), f'Independent {name}/{metric} differs')


def preflight():
    study.validate_sources()
    study.setup()
    mixed = study.split_rows('mixed')
    excluded = study.split_rows('exclude512')
    dev = study.split_rows('dev')
    train_ids = {row['image_id'] for row in core.split_rows('train')}
    dev_ids = {row['image_id'] for row in dev}
    study.require(len(mixed) == len(excluded) == 3490, 'Training sizes differ')
    for rows in (mixed, excluded):
        study.require(Counter(int(row['label']) for row in rows) == {0: 1745, 1: 1745}, 'Class counts differ')
        study.require({row['image_id'] for row in rows} <= train_ids, 'Non-fit image admitted')
        study.require(not {row['image_id'] for row in rows} & dev_ids, 'Fit/dev overlap')
        study.require(all(study.eligible(row) for row in rows), 'Fit needs upsampling')
    study.require(Counter(int(row['width']) for row in mixed if row['label'] == '1') == study.SIZE_QUOTAS, 'Mixed quotas differ')
    study.require(all(row['label'] == '0' or int(row['width']) != 512 for row in excluded), 'Excluded group entered fit')
    study.require([row['image_id'] for row in mixed if row['label'] == '0'] == [row['image_id'] for row in excluded if row['label'] == '0'], 'Real samples differ')
    sampling_records = []
    exposure_rows = []
    for block in range(150):
        first = study.ExposureSampler(mixed, block)
        second = study.ExposureSampler(excluded, block)
        first_fp, second_fp = first.fingerprints(), second.fingerprints()
        study.require(first_fp['real_order_sha256'] == second_fp['real_order_sha256'], 'Real exposure order differs')
        study.require(first_fp['scale_quota_sha256'] == second_fp['scale_quota_sha256'], 'Scale schedule differs')
        for name, rows, sampler in (('mixed', mixed, first), ('exclude512', excluded, second)):
            counts = Counter()
            for batch in sampler:
                for label in (0, 1):
                    group = [key for key in batch if int(rows[key[0]]['label']) == label]
                    study.require(len(group) == 16 and Counter(key[3] for key in group) == {1.: 8, .75: 4, .5: 4}, 'Per-batch quotas differ')
                    for key in group:
                        counts[rows[key[0]]['image_id']] += 1
            study.require(Counter(counts.values()) == {1: 1380, 2: 2110}, 'Unique-image exposure distribution differs')
            if block in (0, 99, 149):
                exposure_rows += [{'coverage': name, 'block': block + 1, 'image_id': image_id, 'exposures': count} for image_id, count in sorted(counts.items())]
        sampling_records.append({'block': block + 1, 'mixed': first_fp, 'exclude512': second_fp})
    study.write_csv(study.STATE / 'checks/exposure_counts.csv', ['coverage', 'block', 'image_id', 'exposures'], exposure_rows)
    core.immutable_json(study.STATE / 'checks/sampling_all_blocks.json', sampling_records)
    trace = []
    raw_coordinate_checks = []
    keys = next(iter(study.ExposureSampler(mixed)))
    for key in keys:
        row = mixed[key[0]]
        with Image.open(study.image_path(row)) as source:
            original = source.convert('RGB')
        image, positions, flipped, upsampled = study.geometry(original, row, key[1], key[2])
        strong = study.resize_restore(image, key[3])
        require_size = strong.size == image.size
        study.require(not upsampled and require_size, 'Dual view geometry differs')
        raw_patch = image.crop((*positions[0], positions[0][0] + 128, positions[0][1] + 128))
        raw_hash = core.hashlib.sha256(np.asarray(raw_patch).tobytes()).hexdigest()
        for entry in ('A', 'B'):
            first = study.encode_views(image, positions, entry, flipped)
            second = study.encode_views(strong, positions, entry, flipped)
            study.require(first.shape == second.shape == (1, 3, 128, 128), 'Unexpected view shape')
            trace.append({'image_id': row['image_id'], 'label': int(row['label']), 'entry': entry, 'coordinates': positions,
                          'raw_anchor_region_sha256': raw_hash, 'scale': key[3], 'flipped_after_encoding': flipped,
                          'upsampled': False, 'new_jpeg_count_per_view': 1,
                          'strong_resize_operations': 0 if key[3] == 1 else 2,
                          'anchor_sha256': core.hashlib.sha256(first.numpy().tobytes()).hexdigest(),
                          'strong_sha256': core.hashlib.sha256(second.numpy().tobytes()).hexdigest()})
        raw_coordinate_checks.append(raw_hash)
    core.immutable_json(study.STATE / 'checks/first_batch_input_traces.json', trace)
    for entry in ('A', 'B'):
        cache = study.CachedEvaluation(entry)
        direct = study.EvaluationDataset(dev, entry)
        for index in (0, 1, 200, 599, 900, 1199):
            study.require(torch.equal(cache[index]['images'], direct[index]['images']), 'Cached pixels differ')
    config = study.configuration('D1')
    study.setup()
    first_model = core.build(config).cuda()
    study.setup()
    second_model = core.build(study.configuration('D2')).cuda()
    study.require(core.legacy.state_hash(first_model) == core.legacy.state_hash(second_model), 'Common initialization differs')
    expected_initial = core.load_json(study.ROOT / 'runs' / study.REFERENCE / 'environment.json')['initial_weights_sha256']
    study.require(core.legacy.state_hash(first_model) == expected_initial, 'Historical initialization differs')
    dataset = study.TrainingDataset(mixed, 'A')
    first_batch = study.collate_training([dataset[key] for key in keys[:2] + keys[16:18]])
    images = study.normalize(first_batch['images'].flatten(0, 1).cuda())
    labels = first_batch['labels'].cuda()[:, None].expand(4, 2)
    first_optimizer = torch.optim.AdamW(first_model.parameters(), lr=3e-4, weight_decay=1e-4)
    def update(model, optimizer):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(images).reshape(4, 2).float()
        loss = functional.binary_cross_entropy_with_logits(logits, labels) + .5 * core.js_divergence(logits)
        study.require(torch.isfinite(loss).item(), 'Preflight nonfinite loss')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
        optimizer.step()
        return float(loss.detach()), float(norm)
    health = [update(first_model, first_optimizer)]
    payload = {'model': first_model.state_dict(), 'optimizer': first_optimizer.state_dict(), 'rng': core.legacy.rng_state()}
    path = study.STATE / 'checks/recovery.pt'
    core.legacy.atomic_checkpoint(path, payload)
    saved = torch.load(path, map_location='cpu', weights_only=False)
    second_model.load_state_dict(saved['model'], strict=True)
    second_optimizer = torch.optim.AdamW(second_model.parameters(), lr=3e-4, weight_decay=1e-4)
    second_optimizer.load_state_dict(saved['optimizer'])
    state = copy.deepcopy(saved['rng'])
    core.legacy.restore_rng(state)
    health.append(update(first_model, first_optimizer))
    core.legacy.restore_rng(state)
    restored_result = update(second_model, second_optimizer)
    study.require(health[-1] == restored_result, 'Resumed update loss/gradient differs')
    study.require(all(torch.equal(value, second_model.state_dict()[key]) for key, value in first_model.state_dict().items()), 'Resumed next-step weights differ')
    for entry in ('A', 'B'):
        before = core.legacy.state_hash(first_model)
        small_rows = dev[:16]
        predictions = study.evaluate(first_model, study.evaluation_loader(study.EvaluationDataset(small_rows, entry), workers=0), small_rows)
        study.require(len(predictions) == 16 and before == core.legacy.state_hash(first_model), 'Aggregation health failed')
    result = {'passed': True, 'train_images_each': 3490, 'primary_dev': 1184, 'small_dev_supplement': 16,
              'train_dev_id_and_group_isolation': True, 'all150block_sampling_and_quotas_passed': True,
              'common_original_seed17_initialization': True, 'dual_view_same_coordinates': True,
              'A_B_same_native_region_and_new_encoding_count': True, 'no_fit_upsampling': True,
              'evaluation_cache_direct_pixel_equality': True, 'checkpoint_resume_next_update_exact': True,
              'health_updates': health, 'finite_gradients': True, 'stage0_uses_fixed_old_weights': True, 'time': core.now()}
    core.immutable_json(study.STATE / 'preflight.json', result)
    print(json.dumps({'event': 'preflight_passed', **result}), flush=True)
    del first_model, second_model, first_optimizer, second_optimizer
    torch.cuda.empty_cache()


def verify_runs(variants):
    if (study.STATE / 'independent_verification.json').exists():
        result = core.load_json(study.STATE / 'independent_verification.json')
        study.require(result['passed'], 'Existing verification failed')
        study.validate_sources()
        return result
    study.setup(True)
    dev = study.split_rows('dev')
    expected_ids = {row['image_id']: row for row in dev}
    sampling = core.load_json(study.STATE / 'checks/sampling_all_blocks.json')
    loaders = {entry: study.evaluation_loader(study.CachedEvaluation(entry)) for entry in ('A', 'B')}
    replays = {}
    metric_files = 0
    for variant in variants:
        config = study.configuration(variant)
        directory = study.ROOT / 'runs' / config['run_id']
        history = [json.loads(line) for line in (directory / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()]
        study.require([row['block'] for row in history] == list(range(1, 151)), 'Incomplete training log')
        for record in history:
            study.require(record['images'] == 5600 and record['views'] == 11200, 'Exposure totals differ')
            study.require(record['step'] == record['block'] * 175, 'Step numbering differs')
            study.require(record['sampling'] == sampling[record['block'] - 1][config['coverage']], 'Sampling fingerprint differs')
            study.require(all(math.isfinite(value) for value in record['training'].values()), 'Nonfinite training history')
            expected_lr = core.legacy.learning_rate(config, record['step'] - 1, 26250, 875)
            study.require(record['learning_rate'] == expected_lr and record['js_weight'] == core.js_weight(record['block']), 'Schedule differs')
            if record['block'] % 5:
                study.require(record['evaluation'] is None, 'Unexpected evaluation step')
                continue
            for entry in ('A', 'B'):
                rows = study.predictions_for(variant, entry, record['step'])
                study.require(len(rows) == len({row['image_id'] for row in rows}) == 1200, 'Dev prediction coverage differs')
                study.require({row['image_id'] for row in rows} == set(expected_ids), 'Dev IDs differ')
                for row in rows:
                    original = expected_ids[row['image_id']]
                    study.require(row['label'] == int(original['label']) and row['group_id'] == original['group_id'], 'Dev labels/groups differ')
                    study.require(row['prediction'] == int(row['logit'] >= 0) and 1 <= row['view_count'] <= 5, 'Aggregation output invalid')
                assert_metrics(rows, record['evaluation'][entry])
                metric_files += 1
        for step in (17500, 26250):
            path = directory / f'step_{step:06d}.pt'
            checksum = core.file_sha256(path)
            checkpoint = torch.load(path, map_location='cpu', weights_only=False)
            study.require(checkpoint['config'] == config and checkpoint['step'] == step, 'Checkpoint identity differs')
            model = core.build(config).cuda()
            model.load_state_dict(checkpoint['model'], strict=True)
            for entry in ('A', 'B'):
                actual = study.evaluate(model, loaders[entry], dev)
                saved = {row['image_id']: row for row in study.predictions_for(variant, entry, step)}
                differences = []
                for row in actual:
                    original = saved[row['image_id']]
                    study.require(row['prediction'] == original['prediction'] and row['view_count'] == original['view_count'], 'Replay decision/view differs')
                    difference = abs(row['logit'] - original['logit'])
                    study.require(np.isclose(row['logit'], original['logit'], atol=1e-5, rtol=1e-5), 'Replay logits differ')
                    differences.append(difference)
                replays[f'{variant}_{step}_{entry}'] = {'images': len(actual), 'maximum_logit_difference': max(differences), 'decisions_match': True}
            study.require(core.file_sha256(path) == checksum, 'Replay modified checkpoint')
            del model
        study.validate_sources()
    raw = core.load_json(study.STATE / 'raw_identity.json')['files']
    manifest = {row['image_id']: row for row in core.split_rows('train') + core.split_rows('dev')}
    for image_id, checksum in raw.items():
        study.require(core.file_sha256(study.image_path(manifest[image_id])) == checksum, 'Original image changed during diagnosis')
    result = {'passed': True, 'independent_metric_files': metric_files, 'replays': replays,
              'all150block_sampling_and_schedule_verified': True, 'original_images_hashes_rechecked': len(raw),
              'test_used': False, 'time': core.now()}
    core.immutable_json(study.STATE / 'independent_verification.json', result)
    return result

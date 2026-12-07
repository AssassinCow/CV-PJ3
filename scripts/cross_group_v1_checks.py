from collections import Counter
import copy
import gzip
import io
import json
import time

import numpy as np
import torch
from torch.nn import functional

import cross_group_v1 as core
from baseline_v4_engine import setup
from debias_v6_data import Blocks, Training, collate
from src import train as legacy
from src.data import file_sha256


def slow_contrastive(features, positive, denominator):
    normalized = functional.normalize(features.float(), dim=1, eps=1e-12)
    scores = normalized @ normalized.T / .1
    losses = []
    for index in range(len(features)):
        targets = np.flatnonzero(positive[index])
        alternatives = np.flatnonzero(denominator[index])
        if len(targets) == 0:
            losses.append(scores[index].sum() * 0)
        else:
            normalizer = torch.logsumexp(scores[index, alternatives], dim=0)
            losses.append(torch.stack([normalizer - scores[index, target] for target in targets]).mean())
    return torch.stack(losses).mean()


def check_math():
    random = np.random.default_rng(17)
    labels = [0, 0, 0, 0, 1, 1, 1, 1]
    identifiers = ['real0', 'real1', 'real1', 'real3', 'fake0', 'fake1', 'fake2', 'fake3']
    groups = ['r0', 'r1', 'r1', 'r0', 'f0', 'f1', 'f1', 'f0']
    results = {}
    for kind in ('bce', 'cross', 'standard', 'shuffled'):
        positive, denominator, changed = core.masks(labels, identifiers, groups, kind, 19)
        core.require(not positive.diagonal().any() and not denominator.diagonal().any(), 'Self pair entered loss')
        core.require(not positive[1, 2] and not denominator[1, 2], 'Duplicate image entered loss')
        if kind in {'cross', 'bce'}:
            core.require(not positive[0, 3] and not denominator[0, 3], 'Same-group neutral pair incorrectly negative')
        if kind == 'shuffled':
            for label in (0, 1):
                chosen = np.asarray(labels) == label
                core.require(Counter(changed[chosen]) == Counter(np.asarray(groups)[chosen]), 'Shuffled proxy count changed')
            core.require(np.array_equal(changed, core.masks(labels, identifiers, groups, kind, 19)[2]), 'Shuffled proxy is nondeterministic')
        features = torch.tensor(random.normal(size=(8, 11)), dtype=torch.float32, requires_grad=True)
        objective, per_original = core.contrastive(features, positive, denominator)
        reference = slow_contrastive(features, positive, denominator)
        gradient = torch.autograd.grad(objective, features, retain_graph=True)[0]
        expected = torch.autograd.grad(reference, features)[0]
        difference = float((gradient - expected).abs().max())
        core.require(abs(float(objective.detach() - reference.detach())) < 2e-6 and difference < 2e-6, 'Contrastive loss/gradient reference mismatch')
        results[kind] = {'loss_difference': abs(float(objective.detach() - reference.detach())), 'gradient_max_difference': difference}
    positive, denominator, changed = core.masks([0, 0], ['same', 'same'], ['one', 'one'], 'cross', 0)
    features = torch.randn(2, 4, requires_grad=True)
    objective, values = core.contrastive(features, positive, denominator)
    objective.backward()
    core.require(float(objective.detach()) == 0 and torch.equal(features.grad, torch.zeros_like(features)), 'Zero-positive loss/gradient is not zero')
    core.require(torch.isfinite(values).all().item(), 'No-denominator case nonfinite')
    return results


def check_isolation():
    dg_fit, dg_dev = core.split_rows('DG_fit'), core.split_rows('DG_dev')
    main_fit, main_select = core.split_rows('V6_fit'), core.split_rows('V6_select')
    core.assert_isolation(dg_fit, dg_dev)
    core.assert_isolation(main_fit, main_select)
    rejected = False
    try:
        core.assert_isolation(main_fit, dg_dev)
    except Exception:
        rejected = True
    core.require(rejected, 'Cross-cohort leakage negative control was not rejected')
    core.require(all(row['split'] == 'train' and row['role'] == 'fit' for row in dg_fit), 'Non-training image in DG fit')
    core.require(all(row['role'] == 'fit' and row['cohort_id'] == 'V6' for row in main_fit), 'Invalid V6 fit role')
    core.require(all(row['label'] in {'0', '1'} and 'dataset/train/' in row['image_path'] for row in [*dg_fit, *main_fit]), 'Unlabelled or test image entered fitting')
    core.require(all(row['width'] != '512' for row in dg_fit if row['label'] == '1'), '512 image in DG training')
    return {'DG_fit': len(dg_fit), 'DG_dev': len(dg_dev), 'V6_fit': len(main_fit), 'V6_select': len(main_select), 'cross_cohort_misuse_rejected': rejected}


def check_sampling():
    outputs = {}
    for cohort_id in ('DG', 'V6'):
        rows = core.split_rows(f'{cohort_id}_fit')
        records = []
        for block in range(150):
            sampler = Blocks(rows, block, 'none', 175)
            batches = list(sampler)
            core.require(len(batches) == 175 and all(len(batch) == 32 for batch in batches), 'Exposure budget changed')
            core.require(all(Counter(rows[key[0]]['label'] for key in batch) == {'0': 16, '1': 16} for batch in batches), 'Class exposure quota changed')
            core.require(all(key[-1] == 'identity' for batch in batches for key in batch), 'Unexpected enhancement')
            fingerprint = sampler.fingerprints()
            if cohort_id == 'V6':
                old = core.ROOT / 'runs/V6_main_C0_s17/metrics.jsonl'
                if block == 0:
                    old_records = [json.loads(line) for line in old.read_text(encoding='utf-8').splitlines()]
                core.require(all(fingerprint[key] == old_records[block][key] for key in ('sample_order_sha256', 'treatment_sha256')), 'C0 original exposure/order not reproduced')
            records.append(fingerprint)
        outputs[cohort_id] = records
    core.persist(core.STATE / 'checks/sampling150.json', outputs)
    return {'all150_blocks': True, 'V6_matches_C0_order_and_treatment': True, 'balanced_originals_per_block': 5600}


def health_batch(rows, block=0, batch_index=0):
    config = core.configuration('E1')
    dataset = Training(rows, config)
    keys = list(Blocks(rows, block, 'none', 175))[batch_index]
    return collate([dataset[key] for key in keys])


def health_step(model, optimizer, batch, rows, step):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    labels = batch['labels'].cuda()
    logits, features = core.forward_pairs(model, batch)
    groups = {row['image_id']: core.proxy_group(row) for row in rows}
    positive, denominator, changed = core.masks(batch['labels'].numpy(), batch['image_ids'], [groups[identifier] for identifier in batch['image_ids']], 'cross', step)
    auxiliary, values = core.contrastive(features, positive, denominator)
    bce = functional.binary_cross_entropy_with_logits(logits, labels[:, None].expand_as(logits))
    loss = bce + .1 * auxiliary
    loss.backward()
    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
    core.require(torch.isfinite(loss).item(), 'Health loss is nonfinite')
    optimizer.step()
    return {'loss': float(loss.detach()), 'bce': float(bce.detach()), 'contrastive': float(auxiliary.detach()), 'gradient_norm': float(gradient), 'valid_anchors': int(positive.any(1).sum())}


def check_gpu():
    setup(17)
    rows = core.split_rows('DG_fit')
    batch = health_batch(rows)
    second = health_batch(rows, batch_index=1)
    model = core.reference.build().cuda()
    initial = legacy.state_hash(model)
    core.require(initial == core.common.load_json(core.ROOT / 'runs/V6_main_C0_s17/result.json')['initial_weights_sha256'], 'Public initialization hash differs')
    bucket = batch['buckets'][128]['images']
    core.require(torch.equal(bucket[::2], bucket[1::2]), 'Duplicate views differ')
    model.eval()
    with torch.no_grad(), torch.autocast('cuda', enabled=True, dtype=torch.bfloat16):
        pixels = core.normalize(bucket[:8].cuda())
        direct = model(pixels)
        reconstructed, pooled = core.forward_features(model, pixels)
    core.require(torch.equal(direct, reconstructed), 'Explicit feature path differs from original model forward')
    model.train()
    model.zero_grad(set_to_none=True)
    logits, features = core.forward_pairs(model, batch)
    labels = batch['labels'].cuda()
    bce = functional.binary_cross_entropy_with_logits(logits, labels[:, None].expand_as(logits))
    bce.backward()
    old_gradients = {name: parameter.grad.detach().clone() for name, parameter in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    logits, features = core.forward_pairs(model, batch)
    positive, denominator, changed = core.masks(batch['labels'].numpy(), batch['image_ids'], [core.proxy_group(next(row for row in rows if row['image_id'] == identifier)) for identifier in batch['image_ids']], 'bce', 0)
    auxiliary, values = core.contrastive(features, positive, denominator)
    zero_loss = functional.binary_cross_entropy_with_logits(logits, labels[:, None].expand_as(logits)) + 0 * auxiliary
    zero_loss.backward()
    core.require(all(torch.equal(old_gradients[name], parameter.grad) for name, parameter in model.named_parameters()), 'Zero-weight contrastive path changes classification gradients')
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003 / 875, weight_decay=.0001)
    first = health_step(model, optimizer, batch, rows, 0)
    saved = {'model': copy.deepcopy(model.state_dict()), 'optimizer': copy.deepcopy(optimizer.state_dict()), 'rng': legacy.rng_state()}
    legacy.atomic_checkpoint(core.STATE / 'checks/recovery.pt', saved)
    second_result = health_step(model, optimizer, second, rows, 1)
    expected_state = legacy.state_hash(model)
    expected_optimizer = copy.deepcopy(optimizer.state_dict())
    restored = torch.load(core.STATE / 'checks/recovery.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(restored['model'])
    optimizer.load_state_dict(restored['optimizer'])
    legacy.restore_rng(restored['rng'])
    replay = health_step(model, optimizer, second, rows, 1)
    core.require(legacy.state_hash(model) == expected_state and second_result == replay, 'Next optimizer update failed exact resume')
    for key, state in optimizer.state_dict()['state'].items():
        core.require(all(torch.equal(value.cpu(), expected_optimizer['state'][key][name].cpu()) for name, value in state.items()), 'Recovered optimizer differs')
    details = {'initial_weights_sha256': initial, 'duplicate_views': True, 'forward_bitwise_parity': True, 'lambda0_gradient_bitwise_parity': True,
               'resume_next_update_exact': True, 'first': first, 'second': second_result, 'peak_allocated_MB': torch.cuda.max_memory_allocated() / 2**20}
    del model, optimizer, old_gradients, saved, restored
    torch.cuda.empty_cache()
    return details


def check_cache():
    rows = core.split_rows('DG_dev')
    selected = [row for label in ('0', '1') for row in rows if row['label'] == label][:2]
    selected = [next(row for row in rows if row['label'] == label) for label in ('0', '1')]
    target = core.prepare_cache(selected, 'DG', core.CONDITIONS)
    dataset = core.PixelCache(target)
    for index, item in enumerate(dataset.items):
        row = next(row for row in selected if row['image_id'] == item['image_id'])
        with core.Image.open(core.ROOT / 'data' / row['image_path']) as source:
            image = source.convert('RGB')
        tensors, coordinates, trace = core.input_views(core.external(image, item['condition']), 'raw')
        expected = tensors.mul(255).round().to(torch.uint8)
        actual, stored_index = dataset[index]
        core.require(torch.equal(actual[:len(expected)], expected) and coordinates == item['coordinates'], 'Cached evaluation pixels/coordinates differ from direct processing')
    return {'direct_pixel_and_coordinate_equality': True, 'conditions': list(core.CONDITIONS), 'images': len(selected)}


def check():
    core.validate_sources()
    if (core.STATE / 'checks/receipt.json').exists():
        core.require(core.common.load_json(core.STATE / 'checks/receipt.json')['passed'], 'Existing check failed')
        return
    started = time.monotonic()
    result = {'isolation': check_isolation(), 'math': check_math(), 'sampling': check_sampling(), 'gpu': check_gpu(), 'cache': check_cache(),
              'passed': True, 'time': core.common.now(), 'test_images_used': False}
    result['wall_seconds'] = time.monotonic() - started
    core.persist(core.STATE / 'checks/receipt.json', result)
    print(json.dumps({'event': 'checks_passed', 'seconds': result['wall_seconds'], 'health': result['gpu']}), flush=True)


def verify_runs(variants):
    core.validate_sources()
    sampling = core.common.load_json(core.STATE / 'checks/sampling150.json')
    identities = core.common.load_json(core.STATE / 'raw_identity.json')['hashes']
    metadata = core.metadata()
    for identifier, expected in identities.items():
        core.require(file_sha256(core.ROOT / 'data' / metadata[identifier]['image_path']) == expected, 'Original labelled image changed')
    counts = {}
    for variant in variants:
        config = core.configuration(variant)
        directory = core.ROOT / 'runs' / config['run_id']
        records = [json.loads(line) for line in (directory / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()]
        core.require(len(records) == 150 and [record['step'] for record in records] == list(range(175, core.FINAL_STEP + 1, 175)), 'Incomplete or duplicated training blocks')
        evaluated = core.split_rows('DG_dev' if config['cohort'] == 'DG' else 'V6_select')
        expected_labels = {row['image_id']: int(row['label']) for row in evaluated}
        metric_files = 0
        for index, record in enumerate(records):
            core.require(all(record[key] == sampling[config['cohort']][index][key] for key in ('sample_order_sha256', 'treatment_sha256')), 'Sample/treatment exposure fingerprints changed')
            core.require(record['originals'] == 5600, 'Original exposure count differs')
            trace_path = directory / 'processing_traces' / f'block_{index + 1:03d}.jsonl.gz'
            pair_path = directory / 'pair_traces' / f'block_{index + 1:03d}.jsonl.gz'
            core.require(file_sha256(trace_path) == record['processing_sha256'] and file_sha256(pair_path) == record['pair_sha256'], 'Training trace changed')
            if record['metrics'] is not None:
                rows = core.predictions(directory / 'predictions' / f"step_{record['step']:06d}.csv")
                core.verify_prediction_rows(rows, evaluated)
                core.require(all(row['label'] == expected_labels[row['image_id']] and row['cohort_id'] == config['cohort'] for row in rows), 'Evaluation label/cohort mismatch')
                core.require(core.common.digest(core.summarize(rows)) == core.common.digest(record['metrics']), 'Independent development metric recomputation differs')
                metric_files += 1
        counts[variant] = {'blocks': len(records), 'independent_metric_files': metric_files, 'sampling_and_trace_hashes': True, 'primary_replay_passed': core.common.load_json(core.STATE / 'verification' / f'{variant}.json')['passed']}
    dg_variants = [variant for variant in variants if config_cohort(variant) == 'DG']
    for block in range(1, 151):
        hashes = [file_sha256(core.ROOT / 'runs' / core.configuration(variant)['run_id'] / 'processing_traces' / f'block_{block:03d}.jsonl.gz') for variant in dg_variants]
        core.require(len(set(hashes)) <= 1, 'Matched diagnostic processing pixels/coordinates differ')
    if all(variant in variants for variant in ('F1', 'F2')):
        for block in range(1, 151):
            hashes = [file_sha256(core.ROOT / 'runs' / core.configuration(variant)['run_id'] / 'processing_traces' / f'block_{block:03d}.jsonl.gz') for variant in ('F1', 'F2')]
            core.require(len(set(hashes)) == 1, 'Full-coverage processing traces differ')
    result = {'passed': True, 'original_images_rehashed': len(identities), 'runs': counts, 'DG_processing_identical': True, 'V6_pair_processing_identical': True,
              'scope': 'Engineering and arithmetic correctness; does not establish target-domain generalization', 'test_fitting': False}
    core.common.atomic_json(core.STATE / 'verification/final.json', result)
    return result


def config_cohort(variant):
    return core.configuration(variant)['cohort']

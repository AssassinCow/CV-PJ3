import argparse
from collections import Counter
import copy
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import threading
import time
import traceback

import numpy as np
from PIL import Image
import torch
from torch.nn import functional

import methods_v5 as runtime
from exploration_v6_models import CORE, VARIANTS, model_for, normalized
from architecture_methods_models_v1 import Ferret, MaskMedianValues


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/exploration_v6_20261128'
RUNS = {variant: ROOT / f'runs/X6_{variant}_s17' for variant in VARIANTS}
shared = runtime.shared
bridge = runtime.bridge
require = runtime.require
read_csv = runtime.read_csv
table = runtime.table
save_json = runtime.save_json
BASE_OPTIMIZER = shared.frozen.optimizer_for
BASE_RATE = shared.rate_for
BASE_EVALUATION = shared.LabeledEvaluation
BASE_TEST = bridge.full.FullTest
ACTIVE_VARIANT = 'M1'


def paired_tensor(images, quality=85):
    require(images.shape == (1, 3, 512, 512), 'Unexpected paired input geometry')
    pixels = images[0].mul(255).round().to(torch.uint8).permute(1, 2, 0).numpy()
    image = Image.fromarray(pixels)
    paired = runtime.to_tensor(shared.jpeg(image, quality))
    return torch.cat((images[0], paired), dim=0).unsqueeze(0)


class TrainingImages(shared.TrainingImages):
    def __init__(self, rows, variant):
        super().__init__(rows)
        self.variant = variant

    def __getitem__(self, key):
        result = super().__getitem__(key)
        result['author_augmentation'] = None
        result['paired_quality'] = 85 if self.variant.startswith('R') else None
        result['paired_jpeg_count'] = result['jpeg_count'] + 1 if self.variant.startswith('R') else None
        if self.variant.startswith('R'):
            result['images'] = paired_tensor(result['images'])
        return result


class EvaluationImages(BASE_EVALUATION):
    def __init__(self, requests):
        super().__init__(requests)
        self.paired = ACTIVE_VARIANT.startswith('R')

    def __getitem__(self, index):
        result = super().__getitem__(index)
        if self.paired:
            result['images'] = paired_tensor(result['images'])
        return result


class TestImages(BASE_TEST):
    def __init__(self, rows):
        super().__init__(rows)
        self.paired = ACTIVE_VARIANT.startswith('R')

    def __getitem__(self, index):
        result = super().__getitem__(index)
        if self.paired:
            result['images'] = paired_tensor(result['images'])
        return result


def collate(items):
    result = shared.training_collate(items)
    for name in ('author_augmentation', 'paired_quality', 'paired_jpeg_count'):
        result[name] = [item[name] for item in items]
    return result


BASE_EXPOSURE = shared.expose_rows


def expose_rows(batch, epoch, index):
    rows = BASE_EXPOSURE(batch, epoch, index)
    for position, row in enumerate(rows):
        row['paired_quality'] = batch['paired_quality'][position]
        row['paired_jpeg_count'] = batch['paired_jpeg_count'][position]
        row['views_per_original'] = 2 if row['paired_quality'] else 1
    return rows


def optimizer_for(model):
    if model.variant == 'F1':
        return torch.optim.Adam(model.parameters(), lr=2e-4, betas=(0.937, 0.999), weight_decay=5e-4)
    return BASE_OPTIMIZER(model)


def rate_for(config, step):
    return 2e-4 if config['variant'] == 'F1' else BASE_RATE(config, step)


def train_step(model, optimizer, batch, rate, global_step):
    model.train()
    for group in optimizer.param_groups:
        group['lr'] = rate
    optimizer.zero_grad(set_to_none=True)
    images = batch['images'].cuda(non_blocking=True)
    labels = batch['labels'].cuda(non_blocking=True)
    total, outputs = 0.0, []
    microbatch = 32 if model.variant == 'F1' else 8
    for start in range(0, len(labels), microbatch):
        model.context(batch['image_ids'][start:start + microbatch], global_step)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(normalized(images[start:start + microbatch])).flatten()
            loss = functional.binary_cross_entropy_with_logits(logits.float(), labels[start:start + microbatch], reduction='sum') / len(labels)
        require(bool(torch.isfinite(loss)), 'Nonfinite exploration loss')
        loss.backward()
        total += float(loss.detach())
        outputs.append(logits.detach().float().cpu())
    maximum = float('inf') if model.variant == 'F1' else 10
    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), maximum, error_if_nonfinite=True)
    optimizer.step()
    return total, float(gradient), torch.cat(outputs)


def dependencies():
    names = ('exploration_v6.py', 'exploration_v6_models.py', 'exploration_v6_report.py', 'exploration_v6_checks.py',
             'methods_v5.py', 'methods_v5_models.py', 'methods_v5_verify_saved.py',
             'architecture_methods_models_v1.py', 'optimization_v4.py', 'next_round_v3.py',
             'processing_bridge_v2.py', 'history_control_v1.py', 'full_image_v1.py', 'updated_competition.py')
    files = [ROOT / 'scripts' / name for name in names]
    files += [STATE / '探索方向与分阶段实验方案.md', bridge.current.MANIFEST]
    files += sorted((ROOT / 'src').rglob('*.py'))
    return {str(path.relative_to(ROOT)): runtime.file_sha256(path) for path in files}


def configuration(variant):
    contract = bridge.load_json(STATE / 'contract.json')
    require(contract['source_hashes'] == dependencies(), 'Frozen exploration sources changed')
    parent = bridge.load_json(shared.INCUMBENT / 'config.json')
    result = {**parent, 'run_id': RUNS[variant].name, 'variant': variant, 'execution_stop_epoch': 40,
              'source_and_dataset_hashes': contract['source_hashes'], 'monitor_every_seconds': 1200,
              'monitor_every_epochs': None, 'initialization': 'random_seed17_no_checkpoint',
              'EMA': {'start_step': 875, 'beta': shared.BETA, 'half_life_updates': 175},
              'selection_rule': 'nativeBCE_preliminary;early_and_processing_pool;curve_review_before_any_feedback',
              'processing_evaluation_epochs': list(runtime.PANEL_EPOCHS),
              'checkpoint_retention': 'all40_raw_and_EMA_plus_one_full_last', 'pretrained': False,
              'method_definition': str((STATE / '探索方向与分阶段实验方案.md').relative_to(ROOT)),
              'views_per_original': 2 if variant.startswith('R') else 1,
              'paired_quality': 85 if variant.startswith('R') else None,
              'microbatch': 32 if variant == 'F1' else 8,
              'normalization': 'GroupNorm8' if variant == 'F1' else 'GroupNorm32'}
    if variant == 'F1':
        result.update(optimizer='Adam', learning_rate=2e-4, weight_decay=5e-4, Adam_betas=[0.937, 0.999],
                      schedule='fixed_author_LR', warmup_epochs=0, clip_gradient=None,
                      lr_multiplier=1.0, lr_multiplier_start_epoch=None)
    return result


def install_runtime():
    runtime.STATE = STATE
    runtime.RUNS = RUNS
    runtime.VARIANTS = VARIANTS
    runtime.MethodDetector = model_for
    runtime.TrainingImages = TrainingImages
    runtime.collate = collate
    runtime.train_step = train_step
    runtime.normalized = normalized
    runtime.configuration = configuration
    runtime.dependencies = dependencies
    shared.frozen.optimizer_for = optimizer_for
    shared.rate_for = rate_for
    shared.LabeledEvaluation = EvaluationImages
    shared.expose_rows = expose_rows
    shared.save_json = save_json
    bridge.full.FullTest = TestImages


install_runtime()


def preflight():
    require(not any((folder / 'config.json').exists() for folder in RUNS.values()), 'Formal run already exists')
    fit = bridge.current.read_split(bridge.current.MANIFEST, 'train')
    dev, panel = bridge.panels()
    tests = read_csv(bridge.current.STATE / 'test_manifest.csv')
    audit = [row for row in read_csv(bridge.current.MANIFEST) if row['split'] == 'audit']
    require([len(fit), len(dev), len(audit), len(tests)] == [5600, 1200, 1200, 1000], 'Unexpected role counts')
    role_ids = [{row['image_id'] for row in rows} for rows in (fit, dev, audit, tests)]
    require(all(not first.intersection(second) for index, first in enumerate(role_ids) for second in role_ids[index + 1:]), 'ID leakage')
    groups = {}
    for row in fit + dev + audit:
        require(groups.setdefault(row['group_id'], row['split']) == row['split'], 'Group leakage')
    require(runtime.file_sha256(bridge.current.CACHE) == bridge.load_json(bridge.current.STATE / 'rgb_cache.json')['cache_sha256'], 'RGB cache changed')
    sampler = shared.PlannedSampler(fit, 'E0')
    baseline = {row['epoch']: row for row in bridge.read_metrics(shared.INCUMBENT / 'metrics.jsonl')}
    for epoch in range(40):
        sampler.epoch = epoch
        require(sampler.fingerprint() == baseline[epoch + 1]['sample_order_sha256'], 'Original sampling differs')
        for keys in sampler:
            for label in (0, 1):
                counts = Counter(bridge.effective_condition('J0', key[3]) for key in keys if int(fit[key[0]]['label']) == label)
                require(counts == {'raw': 6, 'JPEG95': 2, 'JPEG75': 8}, 'JPEG quota differs')
    sampler.epoch = 0
    keys = next(iter(sampler))
    bridge.current.setup()
    parent = shared.PhaseNPR().state_dict()
    checks, hashes, updates = [], {}, 0
    for variant in VARIANTS:
        bridge.current.setup()
        model = model_for(variant).cuda()
        hashes[variant] = bridge.legacy.state_hash(model)
        if variant != 'F1':
            excluded = {'conv1.weight'} if variant in ('M2', 'M2D') else set()
            if variant.startswith('R'):
                excluded.update(('fc1.weight', 'fc1.bias'))
            require(all(torch.equal(model.state_dict()[name].cpu(), value) for name, value in parent.items() if name not in excluded), 'Common initialization differs')
        else:
            bridge.current.setup()
            original = Ferret().state_dict()
            require(all(torch.equal(model.state_dict()[name].cpu(), value) for name, value in original.items() if name in model.state_dict()), 'Ferret learnable initialization differs')
            require(not any(isinstance(module, torch.nn.BatchNorm2d) for module in model.modules()), 'Unexpected BatchNorm')
        dataset = TrainingImages(fit, variant)
        batch = collate([dataset[key] for key in keys])
        require(len(batch['labels']) == 32 and batch['images'].shape == (32, 6 if variant.startswith('R') else 3, 512, 512), 'Original/view ownership differs')
        if variant.startswith('R'):
            ordinary = shared.TrainingImages(fit)[keys[0]]['images']
            require(torch.equal(batch['images'][0, :3], ordinary[0]), 'Anchor changed')
            expected = runtime.to_tensor(shared.jpeg(Image.fromarray(ordinary[0].mul(255).round().byte().permute(1, 2, 0).numpy()), 85))
            require(torch.equal(batch['images'][0, 3:], expected), 'Paired pixels differ')
        probe = normalized(batch['images'][:2].cuda())
        model.context(batch['image_ids'][:2])
        model.eval()
        with bridge.inference_settings(), torch.no_grad():
            first = model(probe).detach()
            require(torch.equal(first, model(probe).detach()), 'Inference is not deterministic')
            if variant == 'M1':
                require(torch.equal(model.median(probe), MaskMedianValues()(probe)), 'Median operator differs')
            if variant == 'R1':
                features = model.features(model.npr_residual(probe[:, :3]))
                response = model.response_representation(features, features)
                require(torch.count_nonzero(response[:, 512:]) == 0, 'Identical-view response is nonzero')
        optimizer = optimizer_for(model)
        rate = 2e-4 if variant == 'F1' else 1e-5
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        first_update = train_step(model, optimizer, batch, rate, 0)
        updates += 1
        saved = {'model': bridge.state_cpu(model), 'optimizer': copy.deepcopy(optimizer.state_dict()), 'rng': bridge.legacy.rng_state()}
        source = STATE / f'preflight/{variant}_state.pt'
        shared.checkpoint(source, saved)
        restored = torch.load(source, map_location='cpu', weights_only=False)
        require(bridge.digest(restored['model']) == bridge.digest(saved['model']), 'Disk checkpoint differs')
        second = train_step(model, optimizer, batch, rate, 1)
        updates += 1
        expected_hash = bridge.legacy.state_hash(model)
        model.load_state_dict(restored['model'])
        optimizer.load_state_dict(restored['optimizer'])
        bridge.legacy.restore_rng(restored['rng'])
        replay = train_step(model, optimizer, batch, rate, 1)
        updates += 1
        require(bridge.legacy.state_hash(model) == expected_hash and second[:2] == replay[:2] and torch.equal(second[2], replay[2]), 'Restored update differs')
        require(all(parameter.grad is None or bool(torch.isfinite(parameter.grad).all()) for parameter in model.parameters()), 'Invalid gradients')
        checks.append({'variant': variant, 'passed': True, 'parameters': sum(parameter.numel() for parameter in model.parameters()),
                       'first_loss': first_update[0], 'resume_exact': True, 'seconds_for_three_updates': time.monotonic() - started,
                       'peak_GPU_GiB': torch.cuda.max_memory_allocated() / 1024 ** 3})
        save_json(STATE / 'preflight_progress.json', {'checks': checks, 'preflight_updates': updates})
        del model, optimizer, batch, probe, saved, restored, dataset
        gc.collect()
        torch.cuda.empty_cache()
    require(hashes['R0'] == hashes['R1'] == hashes['R2'], 'Response initial states differ')
    require(hashes['M2'] == hashes['M2D'], 'Dual-residual initial states differ')
    sources = dependencies()
    save_json(STATE / 'contract.json', {'version': 'exploration_v6_execution_v1', 'authorized': True,
              'authorization': 'User: 实施', 'at': bridge.timestamp(), 'incumbent_system_accuracy': 0.776,
              'incumbent_single_accuracy': 0.759, 'core': list(CORE), 'conditional': ['M2', 'M2D', 'R2'],
              'seed': 17, 'epochs_each': 40, 'formal_updates_each': 7000, 'core_formal_updates': 28000,
              'preflight_updates': updates, 'monitor_every_seconds': 1200, 'threshold': 0.5,
              'source_hashes': sources, 'pretrained': False, 'test_training': False, 'automatic_upload': False})
    save_json(STATE / 'preflight.json', {'passed': True, 'checks': checks, 'initial_hashes': hashes,
              'preflight_updates': updates, 'all40_sample_orders_match': True, 'ID_group_isolation': True,
              'cache_hash_verified': True, 'paired_coordinate_pixel_checks': True})
    runtime.event('preflight_passed', checked_variants=len(checks), preflight_updates=updates)


def diagnose():
    sources = {
        'GJ34': shared.INCUMBENT / 'dev/epoch034.csv',
        'FR18': ROOT / 'runs/AM1R1_FR_ferretnet_S_median3_native512_J0_s17/dev/epoch018.csv',
        'F0': ROOT / 'research/optimization_v4_20261127/F0/development_predictions.csv',
        'E1_EMA36': ROOT / 'runs/OPT4_E1_nprGN32_native512_s17/dev/ema/epoch036.csv'}
    predictions = {name: {row['image_id']: row for row in shared.numeric(read_csv(path))} for name, path in sources.items()}
    require(all(set(rows) == set(predictions['GJ34']) for rows in predictions.values()), 'Development ID mismatch')
    merged = []
    for identity, first in predictions['GJ34'].items():
        label = first['label']
        require(all(rows[identity]['label'] == label for rows in predictions.values()), 'Development label mismatch')
        row = {'image_id': identity, 'label': label}
        for name, values in predictions.items():
            record = values[identity]
            row.update({f'{name}_prediction': record['prediction'], f'{name}_logit': record['logit'],
                        f'{name}_probability': record['probability'], f'{name}_correct': record['prediction'] == label})
        same = row['GJ34_prediction'] == row['FR18_prediction']
        row['category'] = ('agreed_correct' if row['GJ34_correct'] else 'agreed_wrong') if same else ('disagree_fusion_correct' if row['F0_correct'] else 'disagree_fusion_wrong')
        merged.append(row)
    table(STATE / 'D0/development_evidence.csv', merged)
    summary = []
    for label in (0, 1):
        for category in sorted({row['category'] for row in merged}):
            selected = [row for row in merged if row['label'] == label and row['category'] == category]
            summary.append({'label': label, 'category': category, 'images': len(selected),
                            'mean_abs_GJ_logit': float(np.mean([abs(row['GJ34_logit']) for row in selected])) if selected else None,
                            'mean_abs_FR_logit': float(np.mean([abs(row['FR18_logit']) for row in selected])) if selected else None})
    table(STATE / 'D0/category_summary.csv', summary)
    tests_source = ROOT / 'research/architecture_methods_v1_20261126/test_distribution_all_epochs/FR/epoch018/test_predictions.csv'
    tests = shared.numeric(read_csv(tests_source))
    shared.check_test(tests, read_csv(runtime.DATA / 'sample_submission.csv'))
    submission = STATE / 'D0/submission_FR18_reference_s17.csv'
    table(submission, [{'image_id': row['image_id'], 'label': row['prediction']} for row in tests])
    save_json(STATE / 'D0/verification.json', {'passed': True, 'development_images': len(merged),
              'categories': dict(Counter(row['category'] for row in merged)), 'test_labels_available': False,
              'submission': str(submission.relative_to(ROOT)), 'submission_sha256': runtime.file_sha256(submission),
              'FR18_test_predictions_sha256': runtime.file_sha256(tests_source), 'new_training_updates': 0,
              'new_inference_images': 0, 'competition_accuracy': None})


def finalize(variant):
    runtime.finalize(variant)
    source = STATE / f'delivery/{variant}/verification.json'
    verification = bridge.load_json(source)
    for candidate in verification['candidates']:
        current = ROOT / candidate['submission']
        destination = current.with_name(current.name.replace('submission_MV5_', 'submission_X6_'))
        if current != destination and current.exists():
            require(not destination.exists() or runtime.file_sha256(destination) == candidate['submission_sha256'], 'Renamed submission changed')
            current.replace(destination)
        candidate['submission'] = str(destination.relative_to(ROOT))
        save_json(destination.parent / 'verification.json', candidate)
    save_json(source, verification)
    import methods_v5_verify_saved as verification_module
    verification_module.runtime = runtime
    verification_module.verify(variant)
    from exploration_v6_report import report
    report()


def queue(variants, resume=False):
    global ACTIVE_VARIANT
    stop = threading.Event()
    thread = threading.Thread(target=runtime.monitor, args=(stop,), daemon=True)
    thread.start()
    try:
        with runtime.run_lock(STATE / 'queue'):
            if not (STATE / 'preflight.json').exists():
                runtime.status('preflight')
                preflight()
            diagnose()
            for variant in variants:
                ACTIVE_VARIANT = variant
                runtime.train(variant, resume)
                runtime.status('finalizing', variant=variant, epoch=40, global_step=7000)
                finalize(variant)
            runtime.status('core_completed' if tuple(variants) == CORE else 'requested_batch_completed', completed_variants=list(variants))
            runtime.event('batch_completed', completed_variants=list(variants), competition_improvement='unknown_until_feedback')
    finally:
        stop.set()
        thread.join(timeout=2)


def main():
    global ACTIVE_VARIANT
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('prepare', 'queue', 'finalize', 'report', 'diagnose'))
    parser.add_argument('--variants', nargs='+', choices=VARIANTS, default=list(CORE))
    parser.add_argument('--resume', action='store_true')
    arguments = parser.parse_args()
    STATE.mkdir(parents=True, exist_ok=True)
    try:
        if arguments.command == 'prepare':
            preflight()
        elif arguments.command == 'queue':
            queue(arguments.variants, arguments.resume)
        elif arguments.command == 'finalize':
            for variant in arguments.variants:
                ACTIVE_VARIANT = variant
                finalize(variant)
        elif arguments.command == 'diagnose':
            diagnose()
        else:
            from exploration_v6_report import report
            report()
    except BaseException as error:
        failure = {'at': bridge.timestamp(), 'command': arguments.command, 'variants': arguments.variants,
                   'error': repr(error), 'traceback': traceback.format_exc()}
        bridge.append_json(STATE / 'failures.jsonl', failure)
        save_json(STATE / 'failure_latest.json', failure)
        runtime.status('failed', error=repr(error))
        raise


if __name__ == '__main__':
    main()

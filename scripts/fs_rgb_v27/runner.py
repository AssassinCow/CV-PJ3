"""Explicitly authorized experiment runner. Never imported by default or CPU checks.

Both variants share processing, source-image stream, optimization, and evaluation.
The shared F_S initialization is identical. Only the RGB supplement differs.
"""
import gc
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.special import expit
import torch
from torch import nn
from torch.nn import functional as F

from local_bag_v26 import common as io
from local_bag_v26.evaluation import summarize
from fs_rgb_v27.data import ROOT, ROLE_SOURCE, NATIVE, TrainingFrames, EvaluationFrames, TestFrames, Sampler, loader, role, read_rows
from fs_rgb_v27.models import make_model, optimizer_for

STATE = ROOT / 'research/fs_rgb_v27_20261209'
load, save, table, sha, checkpoint = io.load, io.save, io.table, io.sha, io.checkpoint
require, cpu_state = io.require, io.cpu_state


def paths(variant):
    return ROOT / f'runs/V27_FS_{variant}_s17'


def event(stage, **values):
    record = {'time': io.now(), 'stage': stage, **values}
    save(STATE / 'status.json', record)
    with (STATE / 'events.jsonl').open('a', encoding='utf8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps(record, ensure_ascii=False), flush=True)


def rate(step, config):
    if step < config['warmup_updates']:
        return config['lr_peak'] * (step + 1) / config['warmup_updates']
    progress = min(1., (step - config['warmup_updates']) / (config['updates'] - 1 - config['warmup_updates']))
    return config['lr_min'] + (config['lr_peak'] - config['lr_min']) * (1 + math.cos(math.pi * progress)) / 2


def validate_config(config):
    require(config['variants'] == ['control', 'rgb'] and config['seed'] == 17, 'Unexpected matched comparison')
    require(config['updates'] == config['blocks'] * config['updates_per_block'] == 12000, 'Update budget mismatch')
    require(config['effective_batch'] == 32 and config['input_size'] == 512, 'Batch/input contract mismatch')
    require(config['fit_role'] == 'fit6800' and config['selection_role'] == 'select600' and config['delayed_review_role'] == 'cal600', 'Role contract mismatch')
    require(config['microbatch_candidates'] == [32, 16], 'Physical microbatch contract mismatch')
    require(config['control_parameters'] == 126289 and config['rgb_parameters'] == 127009, 'Parameter contract mismatch')
    require(config['dropout'] == .2 and config['BN_momentum'] == .01, 'Unsupported model setting edit')
    require(0 <= config['lr_min'] <= config['lr_peak'] and config['lr_peak'] > 0, 'Invalid learning rates')
    require(0 < config['warmup_updates'] < config['updates'] - 1, 'Invalid warmup')
    require(0 <= config['label_smoothing'] < 1 and config['weight_decay'] >= 0, 'Invalid regularization')
    require(config['gradient_clip'] > 0 and config['workers'] >= 0, 'Invalid resource/gradient setting')
    require(config['processing'] == 'shared_V26_mild_full_frame_no_patch_cropping', 'Processing contract mismatch')
    require(config['pressure_conditions'] == list(io.PRESSURE) and config['conditions'] == list(io.CONDITIONS), 'Evaluation contract mismatch')
    require(config['deployment_states'] == ['raw_single', 'raw_D4', 'CMA_single', 'CMA_D4'], 'Deployment contract mismatch')
    require(config['threshold'] == .5 and not config['automatic_upload'] and not config['automatic_fusion'], 'Delivery contract mismatch')
    require(all(not config[k] for k in ('pretrained', 'external_images', 'full8000_refit', 'EMA', 'SWA', 'patch_bag')), 'Disallowed experiment setting')
    # Helpers implement this fixed processing distribution; do not silently accept an ineffective JSON edit.
    require(config['augmentation'] == {'raw_fraction': 0., 'direct_pre_mid': [.4, .3, .3],
        'quality_80_percent': [75, 94], 'quality_20_percent': [95, 98],
        'subsampling_420_422_444': [.8, .1, .1], 'scale': [.8, 1.],
        'down_kernels': ['bilinear', 'bicubic', 'lanczos', 'area'],
        'up_kernels': ['bilinear', 'bicubic', 'lanczos'], 'second_JPEG': False,
        'D4_training': True, 'class_paired_identical_tickets': True}, 'Unsupported augmentation edit')
    require(config['CMA']['image_exposures'] == 2560 and config['CMA']['microbatch'] == 16, 'CMA contract mismatch')


def source_paths(config_path):
    result = list(Path(__file__).parent.glob('*.py'))
    result += [Path(config_path), ROOT / 'AGENTS.md', ROOT / 'scripts/architecture_methods_models_v1.py',
        ROOT / 'scripts/local_bag_v26/common.py', ROOT / 'scripts/local_bag_v26/data.py',
        ROOT / 'scripts/local_bag_v26/evaluation.py', ROOT / 'scripts/history_control_v22/data.py',
        ROOT / 'research/competition_update_20261125/train_metadata.json',
        ROOT / 'research/competition_update_20261125/rgb_cache.json',
        ROOT / 'data/versions/ai_detection_20261125/train_labels.csv',
        ROOT / 'data/versions/ai_detection_20261125/sample_submission.csv',
        ROOT / '实验规划/PJ3_v27_RGB补充分支_代码就绪说明_20261209.md']
    result += [ROLE_SOURCE / f'{name}.csv' for name in ('fit6800', 'select600', 'cal600', 'test1000')]
    return result


def verify_sources():
    for relative, expected in load(STATE / 'contract.json')['sources_sha256'].items():
        require(sha(ROOT / relative) == expected, 'Frozen source changed: ' + relative)


def prepare(config, config_path):
    """Real-data/GPU checks are deferred until an authorized train command."""
    if (STATE / 'contract.json').exists():
        verify_sources()
        require(load(STATE / 'contract.json')['config'] == config, 'Resume configuration changed')
        return load(STATE / 'runtime.json')
    event('authorized_preparation_started')
    roles = {name: role(name) for name in ('fit6800', 'select600', 'cal600')}
    for name, n in (('fit6800', 6800), ('select600', 600), ('cal600', 600)):
        rows = roles[name]
        require(len(rows) == len({r['image_id'] for r in rows}) == n, 'Role identity mismatch')
        require(sum(int(r['label']) for r in rows) == n // 2, 'Role class balance mismatch')
    for a, b in (('fit6800', 'select600'), ('fit6800', 'cal600'), ('select600', 'cal600')):
        for key in ('image_id', 'group_id'):
            require({r[key] for r in roles[a]}.isdisjoint(r[key] for r in roles[b]), 'Role leakage')
    official = {r['image_id']: int(r['label']) for r in read_rows(ROOT / 'data/versions/ai_detection_20261125/train_labels.csv')}
    require(all(official[r['image_id']] == int(r['label']) for rr in roles.values() for r in rr), 'Official label mismatch')
    require(sha(NATIVE) == load(ROOT / 'research/competition_update_20261125/rgb_cache.json')['cache_sha256'], 'Training cache changed')
    for condition in config['conditions']:
        panel = EvaluationFrames('select600', condition, paths('control'))
        expected = load(panel.path.with_suffix('.json'))['pixel_sha256']
        pixels = np.load(panel.path, mmap_mode='r')
        import hashlib
        digest = hashlib.sha256()
        for start in range(0, 600, 32):
            digest.update(np.ascontiguousarray(pixels[start:start + 32]).tobytes())
        require(digest.hexdigest() == expected, 'Panel pixels changed')
    dataset = TrainingFrames(roles['fit6800'])
    batches = loader(dataset, sampler=Sampler(dataset.rows, steps=1), workers=0)
    batch = next(iter(batches))
    trials, chosen = [], None
    for micro in config['microbatch_candidates']:
        passed = True
        for variant in config['variants']:
            model = None
            try:
                io.setup(config['seed'])
                model = make_model(variant, config['seed'], config['BN_momentum']).cuda().train()
                torch.cuda.reset_peak_memory_stats()
                started = time.perf_counter()
                for start in range(0, 32, micro):
                    x = batch['images'][start:start + micro].cuda().float() / 255
                    y = batch['labels'][start:start + micro].cuda()
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        smooth = config['label_smoothing']
                        loss = F.binary_cross_entropy_with_logits(model(x), y * (1 - smooth) + smooth / 2, reduction='sum') / 32
                    loss.backward()
                torch.cuda.synchronize()
                free, total = torch.cuda.mem_get_info()
                ok = free >= 512 * 1024 ** 2 and torch.isfinite(loss).all().item()
                trials.append({'variant': variant, 'microbatch': micro, 'passed': bool(ok),
                    'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'free_bytes': free,
                    'seconds_forward_backward': time.perf_counter() - started, 'optimizer_steps': 0})
                passed &= bool(ok)
            except torch.cuda.OutOfMemoryError as exc:
                trials.append({'variant': variant, 'microbatch': micro, 'passed': False, 'error': str(exc)[:300], 'optimizer_steps': 0})
                passed = False
            finally:
                model = x = y = loss = None
                gc.collect()
                torch.cuda.empty_cache()
        if passed:
            chosen = micro
            break
    require(chosen is not None, 'Neither micro32 nor micro16 fits; no formal training started')
    runtime = {'microbatch': chosen, 'workers': config['workers'], 'trials': trials,
        'both_variants_same_resources': True, 'torch': torch.__version__, 'numpy': np.__version__,
        'GPU': torch.cuda.get_device_name(0), 'time': io.now(), 'formal_updates': 0}
    save(STATE / 'runtime.json', runtime)
    io.freeze(STATE / 'contract.json', {'config': config, 'runtime': runtime,
        'sources_sha256': {str(p.relative_to(ROOT)).replace('\\', '/'): sha(p) for p in source_paths(config_path)},
        'formal_training_runs': 2, 'user_instruction_required_for_execution': True})
    return runtime


def predict(model, images, tta=False):
    if not tta:
        return model(images).float().double()
    views = []
    for index in range(8):
        transformed = torch.rot90(images, index % 4, (-2, -1))
        if index >= 4:
            transformed = transformed.flip(-1)
        views.append(model(transformed).float().double())
    values = torch.stack(views)
    return torch.logsumexp(F.logsigmoid(values), 0) - torch.logsumexp(F.logsigmoid(-values), 0)


def evaluate(model, name, run, tag, weight_sha, tta=False):
    path = run / 'predictions' / name / (tag + '.csv')
    receipt = path.with_suffix('.json')
    if receipt.exists():
        saved = load(receipt)
        require(saved['checkpoint_sha256'] == weight_sha and saved['TTA'] == tta and sha(path) == saved['prediction_sha256'], 'Prediction identity changed')
        return saved['summary']
    state = io.rng_state()
    model.eval()
    rows, records = role(name), []
    with torch.inference_mode():
        for condition in io.CONDITIONS:
            position = 0
            for batch in loader(EvaluationFrames(name, condition, run), batch_size=8, workers=0):
                x = batch['images'].cuda(non_blocking=True).float() / 255
                values = predict(model, x, tta).cpu().tolist()
                for meta, value in zip(batch['metadata'], values):
                    ref = rows[position]
                    require(meta['image_id'] == ref['image_id'], 'Evaluation order changed')
                    records.append({'image_id': ref['image_id'], 'label': int(ref['label']), 'condition': condition,
                        'logit': value, 'probability': float(expit(value)), 'prediction': int(value >= 0),
                        'historical_size': ref['historical_size']})
                    position += 1
            require(position == 600, 'Incomplete evaluation')
    io.restore_rng(state)
    measured = summarize(records)
    table(path, records)
    save(receipt, {'checkpoint_sha256': weight_sha, 'TTA': tta, 'prediction_sha256': sha(path), 'summary': measured})
    return measured


def train_step(model, optimizer, batch, step, micro, config):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for group in optimizer.param_groups:
        group['lr'] = rate(step, config)
    require(len(batch['labels']) == 32 and int(batch['labels'].sum()) == 16, 'Batch balance')
    objective, hard, outputs = 0., 0., []
    smooth = config['label_smoothing']
    for start in range(0, 32, micro):
        x = batch['images'][start:start + micro].cuda(non_blocking=True).float() / 255
        y = batch['labels'][start:start + micro].cuda(non_blocking=True)
        require(int(y.sum()) * 2 == len(y), 'Microbatch class balance')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            values = model(x).float()
            loss = F.binary_cross_entropy_with_logits(values, y * (1 - smooth) + smooth / 2, reduction='sum') / 32
        require(torch.isfinite(loss).item(), 'Nonfinite loss')
        loss.backward()
        objective += float(loss.detach())
        hard += float(F.binary_cross_entropy_with_logits(values.detach(), y, reduction='sum')) / 32
        outputs.append(values.detach().cpu())
    gradient = float(torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip'], error_if_nonfinite=True))
    extra = {}
    if model.with_rgb:
        extra = {'RGB_projection_gradient': float(model.rgb_projection.weight.grad.norm()),
                 'RGB_stem_gradient': float(model.rgb_stem[0].weight.grad.norm())}
    optimizer.step()
    return {'objective': objective, 'hard_BCE': hard, 'gradient': gradient, 'logits': torch.cat(outputs), **extra}


def finalize_block(model, optimizer, run, variant, pending, config):
    block, step, history, sums = (pending[k] for k in ('block', 'global_step', 'history', 'sums'))
    path = run / f'checkpoints/raw/block{block:03d}.pt'
    event('block_evaluation', variant=variant, block=block, global_step=step)
    started = time.perf_counter()
    measured = evaluate(model, 'select600', run, f'block{block:03d}_raw_single', sha(path))
    n = config['updates_per_block']
    record = {'block': block, 'global_step': step, 'train_BCE': sums['hard_BCE'] / n,
        'train_objective': sums['objective'] / n, 'train_accuracy': sums['correct'] / (n * 32),
        'training_seconds': pending['training_seconds'], 'evaluation_seconds': time.perf_counter() - started,
        'data_wait_seconds': sums['data_wait_seconds'], 'gradient_max': sums['gradient_max'],
        'learning_rate': rate(step - 1, config), 'summary': measured, 'checkpoint_sha256': sha(path)}
    history.append(record)
    save(run / 'history.json', history)
    checkpoint(run / 'last.pt', {'model': cpu_state(model), 'optimizer': optimizer.state_dict(),
        'rng': io.rng_state(), 'block': block, 'global_step': step, 'history': history,
        'contract_sha256': sha(STATE / 'contract.json')})
    event('block_complete', variant=variant, block=block, global_step=step, raw=measured['raw'], pressure=measured['pressure'])
    return history


def train_variant(variant, config, runtime):
    run = paths(variant)
    if (run / 'training_complete.json').exists():
        complete = load(run / 'training_complete.json')
        require(complete['global_step'] == config['updates'] and complete['contract_sha256'] == sha(STATE / 'contract.json'), 'Incomplete or incompatible cached run')
        return
    io.setup(config['seed'])
    model = make_model(variant, config['seed'], config['BN_momentum']).cuda()
    import hashlib
    initial = hashlib.sha256()
    for key, value in sorted(model.trunk.state_dict().items()):
        initial.update(key.encode())
        initial.update(value.detach().cpu().contiguous().numpy().tobytes())
    io.freeze(run / 'initialization.json', {'variant': variant, 'seed': config['seed'],
        'shared_trunk_sha256': initial.hexdigest(), 'parameters': sum(p.numel() for p in model.parameters()),
        'RGB_projection_nonzero_initial': int(torch.count_nonzero(model.rgb_projection.weight)) if model.with_rgb else None,
        'initialized_from_scratch': True})
    optimizer = optimizer_for(model, config['lr_peak'], config['weight_decay'])
    history, step, start_block, saved = [], 0, 0, None
    for path in (run / 'last.pt', run / 'pending_block.pt'):
        if path.exists():
            candidate = torch.load(path, map_location='cpu', weights_only=False)
            if saved is None or candidate['global_step'] > saved['global_step']:
                saved = candidate
    if saved is not None:
        require(saved['contract_sha256'] == sha(STATE / 'contract.json'), 'Resume contract changed')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        io.restore_rng(saved['rng'])
        step, start_block, history = saved['global_step'], saved['block'], saved['history']
        if len(history) < start_block:
            require(len(history) == start_block - 1 and 'sums' in saved, 'Invalid pending recovery')
            history = finalize_block(model, optimizer, run, variant, saved, config)
    del saved
    sampler = Sampler(role('fit6800'), start_step=step, steps=config['updates_per_block'])
    batches = loader(TrainingFrames(role('fit6800')), sampler=sampler, workers=runtime['workers'])
    event('training_started', variant=variant, global_step=step, microbatch=runtime['microbatch'])
    for block in range(start_block + 1, config['blocks'] + 1):
        require(not (STATE / 'PAUSE').exists(), 'Pause marker present; complete recovery point retained')
        verify_sources()
        sampler.start_step = (block - 1) * config['updates_per_block']
        sums = {'objective': 0., 'hard_BCE': 0., 'correct': 0, 'gradient_max': 0., 'data_wait_seconds': 0.}
        exposures, started = [], time.perf_counter()
        previous = started
        for offset, batch in enumerate(batches):
            sums['data_wait_seconds'] += time.perf_counter() - previous
            require(all(m['step'] == step for m in batch['metadata']), 'Data stream differs')
            for pair in range(16):
                a, b = batch['metadata'][pair * 2:pair * 2 + 2]
                require(a['label'] == 0 and b['label'] == 1 and a['ticket'] == b['ticket'], 'Class-asymmetric processing')
            result = train_step(model, optimizer, batch, step, runtime['microbatch'], config)
            step += 1
            sums['objective'] += result['objective']
            sums['hard_BCE'] += result['hard_BCE']
            sums['correct'] += int(((result['logits'] >= 0) == (batch['labels'] >= .5)).sum())
            sums['gradient_max'] = max(sums['gradient_max'], result['gradient'])
            exposures.extend(batch['metadata'])
            if offset % 25 == 0:
                elapsed = time.perf_counter() - started
                event('training', variant=variant, block=block, global_step=step, total_updates=config['updates'],
                    objective=result['objective'], lr=rate(step - 1, config), seconds_per_update=elapsed / (offset + 1),
                    data_wait_fraction=sums['data_wait_seconds'] / max(elapsed, 1e-9))
            previous = time.perf_counter()
        require(step == block * config['updates_per_block'] and len(exposures) == config['updates_per_block'] * 32, 'Exposure accounting')
        table(run / f'exposure/block{block:03d}.csv', exposures)
        checkpoint(run / f'checkpoints/raw/block{block:03d}.pt', {'model': cpu_state(model), 'kind': 'raw',
            'variant': variant, 'block': block, 'global_step': step, 'contract_sha256': sha(STATE / 'contract.json')})
        pending = {'model': cpu_state(model), 'optimizer': optimizer.state_dict(), 'rng': io.rng_state(),
            'block': block, 'global_step': step, 'history': history, 'sums': sums,
            'training_seconds': time.perf_counter() - started, 'contract_sha256': sha(STATE / 'contract.json')}
        checkpoint(run / 'pending_block.pt', pending)
        history = finalize_block(model, optimizer, run, variant, pending, config)
    save(run / 'training_complete.json', {'complete': True, 'variant': variant, 'global_step': step,
        'blocks': config['blocks'], 'image_exposures': step * 32, 'parameters': sum(p.numel() for p in model.parameters()),
        'contract_sha256': sha(STATE / 'contract.json')})
    del batches, model, optimizer
    gc.collect()
    torch.cuda.empty_cache()


def load_model(variant, path, config):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    require(saved['variant'] == variant and saved['kind'] in ('raw', 'CMA'), 'Checkpoint identity mismatch')
    require(saved['contract_sha256'] == sha(STATE / 'contract.json'), 'Checkpoint contract mismatch')
    model = make_model(variant, config['seed'], config['BN_momentum']).cuda().eval()
    model.load_state_dict(saved['model'], strict=True)
    return model


def candidate_blocks(run):
    history = load(run / 'history.json')
    require(len(history) == 60 and history[-1]['global_step'] == 12000, 'Incomplete trajectory')
    roles = {'RAW_BCE': min(history, key=lambda h: (h['summary']['raw']['BCE'], h['block']))['block'],
        'RAW_ACC': min(history, key=lambda h: (-h['summary']['raw']['BA'], h['summary']['raw']['BCE'], h['block']))['block'],
        'PRESSURE': min(history, key=lambda h: (-h['summary']['pressure']['BA'], -h['summary']['pressure']['AUC'], h['block']))['block'],
        'ENDPOINT': 60}
    io.freeze(run / 'decisions/candidate_roles.json', {'roles': roles, 'whole_trajectory_reviewed': True, 'test_used': False})
    table(run / 'all_blocks.csv', [{'block': h['block'], 'global_step': h['global_step'],
        'raw_BCE': h['summary']['raw']['BCE'], 'raw_BA': h['summary']['raw']['BA'],
        'pressure_BA': h['summary']['pressure']['BA'], 'checkpoint_sha256': h['checkpoint_sha256']} for h in history])
    return sorted(set(roles.values()))


def derive_bn(variant, blocks, config, runtime):
    run = paths(variant)
    receipt = run / 'calibration/receipt.json'
    if receipt.exists():
        saved = load(receipt)
        require(saved['blocks'] == blocks, 'BN candidates changed')
        for relative, expected in saved['artifacts_sha256'].items():
            require(sha(ROOT / relative) == expected, 'BN artifact changed')
        return
    models, original = {}, {}
    for block in blocks:
        path = run / f'checkpoints/raw/block{block:03d}.pt'
        model = load_model(variant, path, config).requires_grad_(False)
        original[block] = cpu_state(model)
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.reset_running_stats()
                module.momentum = None
                module.train()
        models[block] = model
    micro = config['CMA']['microbatch']
    batches = loader(TrainingFrames(role('fit6800')), sampler=Sampler(role('fit6800'), start_step=config['updates'], steps=80), workers=runtime['workers'])
    exposures = []
    with torch.inference_mode():
        for bi, batch in enumerate(batches):
            for start in range(0, 32, micro):
                x = batch['images'][start:start + micro].cuda(non_blocking=True).float() / 255
                require(int(batch['labels'][start:start + micro].sum()) * 2 == micro, 'BN class balance')
                for model in models.values():
                    require(torch.isfinite(model(x)).all().item(), 'Nonfinite BN calibration')
                exposures.extend(batch['metadata'][start:start + micro])
            if bi % 20 == 0:
                event('BN_calibration', variant=variant, batch=bi + 1, total_batches=80)
    require(len(exposures) == 2560, 'CMA exposure count')
    manifest = run / 'calibration/exposures.csv'
    table(manifest, exposures)
    artifacts = [manifest]
    for block, model in models.items():
        state = cpu_state(model)
        changed = [key for key in state if not torch.equal(state[key], original[block][key])]
        require(all(key.endswith(('running_mean', 'running_var', 'num_batches_tracked')) for key in changed), 'Calibration changed learned parameters')
        require({int(v) for k, v in state.items() if k.endswith('num_batches_tracked')} == {160}, 'CMA update count')
        path = run / f'checkpoints/derived/block{block:03d}_CMA.pt'
        checkpoint(path, {'model': state, 'kind': 'CMA', 'variant': variant, 'block': block,
            'contract_sha256': sha(STATE / 'contract.json'), 'source_checkpoint_sha256': sha(run / f'checkpoints/raw/block{block:03d}.pt')})
        artifacts.append(path)
    save(receipt, {'blocks': blocks, 'image_exposures': 2560, 'microbatch': micro, 'BN_updates': 160,
        'learned_parameters_unchanged': True, 'method': 'cumulative_batch_statistics_not_exact_Welford',
        'artifacts_sha256': {str(p.relative_to(ROOT)).replace('\\', '/'): sha(p) for p in artifacts}})
    del models, original, model, batches
    gc.collect()
    torch.cuda.empty_cache()


def select_variant(variant, config, runtime):
    run = paths(variant)
    final_path = run / 'decisions/final_before_test.json'
    if final_path.exists():
        return load(final_path)
    blocks = candidate_blocks(run)
    derive_bn(variant, blocks, config, runtime)
    states = []
    for block in blocks:
        for bn in ('raw', 'CMA'):
            path = run / (f'checkpoints/raw/block{block:03d}.pt' if bn == 'raw' else f'checkpoints/derived/block{block:03d}_CMA.pt')
            model = load_model(variant, path, config)
            for tta in (False, True):
                tag = f'block{block:03d}_{bn}_' + ('D4' if tta else 'single')
                event('state_review', variant=variant, tag=tag)
                summary = evaluate(model, 'select600', run, tag, sha(path), tta)
                states.append({'variant': variant, 'block': block, 'BN': bn, 'TTA': tta, 'tag': tag,
                    'checkpoint': str(path.relative_to(ROOT)).replace('\\', '/'), 'checkpoint_sha256': sha(path), 'summary': summary})
            del model
            gc.collect()
            torch.cuda.empty_cache()
    save(run / 'decisions/deployment_states.json', states)
    first = min(states, key=lambda s: (s['summary']['raw']['BCE'], -s['summary']['raw']['BA'], s['block'], s['tag']))
    selected = [{**first, 'selection_path': 'RAW_BCE'}]
    def dominates(a, b):
        av, bv = [a['summary'][g]['BA'] for g in ('raw', 'pressure')], [b['summary'][g]['BA'] for g in ('raw', 'pressure')]
        return all(x >= y for x, y in zip(av, bv)) and any(x > y for x, y in zip(av, bv))
    pareto = [s for s in states if not any(dominates(t, s) for t in states)]
    first_labels = [r['prediction'] for r in read_rows(run / 'predictions/select600' / (first['tag'] + '.csv'))]
    for item in sorted(pareto, key=lambda s: (-s['summary']['pressure']['BA'], -s['summary']['pressure']['AUC'], s['summary']['raw']['BCE'])):
        labels = [r['prediction'] for r in read_rows(run / 'predictions/select600' / (item['tag'] + '.csv'))]
        if item['tag'] != first['tag'] and labels != first_labels:
            selected.append({**item, 'selection_path': 'PRESSURE_backup'})
            break
    io.freeze(run / 'decisions/finalists_before_cal.json', {'finalists': selected, 'test_used': False, 'cal_used': False})
    reviewed = []
    for item in selected:
        model = load_model(variant, ROOT / item['checkpoint'], config)
        summary = evaluate(model, 'cal600', run, item['tag'], item['checkpoint_sha256'], item['TTA'])
        reviewed.append({**item, 'cal600': summary})
        del model
        gc.collect()
        torch.cuda.empty_cache()
    result = {'finalists': reviewed, 'cal600_used_for_diagnostics_only_no_order_swap': True,
              'threshold': .5, 'test_used': False, 'time': io.now(), 'contract_sha256': sha(STATE / 'contract.json')}
    io.freeze(final_path, result)
    return result


def export_variant(variant, frozen, config):
    run = paths(variant)
    ids = [r['image_id'] for r in read_rows(ROOT / 'data/versions/ai_detection_20261125/sample_submission.csv')]
    catalog = []
    for priority, item in enumerate(frozen['finalists'], 1):
        event('test_export', variant=variant, tag=item['tag'])
        model = load_model(variant, ROOT / item['checkpoint'], config)
        records = []
        with torch.inference_mode():
            for batch in loader(TestFrames(STATE), batch_size=8, workers=0):
                x = batch['images'].cuda(non_blocking=True).float() / 255
                values = predict(model, x, item['TTA']).cpu().tolist()
                records.extend({'image_id': meta['image_id'], 'logit': z, 'probability': float(expit(z)), 'prediction': int(z >= 0)}
                               for meta, z in zip(batch['metadata'], values))
        lookup = {r['image_id']: r for r in records}
        require(len(records) == len(lookup) == len(ids) == 1000 and set(lookup) == set(ids), 'Official test identities changed')
        require(all(np.isfinite(r['logit']) for r in records), 'Nonfinite test predictions')
        table(run / 'delivery' / (item['tag'] + '_predictions.csv'), records)
        path = run / 'delivery' / f'submission_V27_FS_{variant}_{item["tag"]}.csv'
        table(path, [{'image_id': k, 'label': lookup[k]['prediction']} for k in ids])
        replay = read_rows(path)
        require([r['image_id'] for r in replay] == ids and set(replay[0]) == {'image_id', 'label'}, 'Submission schema/order')
        require(set(r['label'] for r in replay) <= {'0', '1'}, 'Submission labels')
        catalog.append({'variant': variant, 'priority': priority, 'tag': item['tag'],
            'file': str(path.relative_to(ROOT)).replace('\\', '/'), 'sha256': sha(path),
            'predicted_AI': sum(r['prediction'] for r in records), 'checkpoint_sha256': item['checkpoint_sha256'], 'score': None})
        del model
        gc.collect()
        torch.cuda.empty_cache()
    save(run / 'delivery/submission_catalog.json', catalog)
    return catalog


def finish(config, runtime):
    if (STATE / 'completion.json').exists():
        verify_sources()
        return
    require(all((paths(v) / 'training_complete.json').exists() for v in config['variants']), 'Both variants must finish training before export')
    frozen = {v: select_variant(v, config, runtime) for v in config['variants']}
    io.freeze(STATE / 'all_variants_before_test.json', frozen)
    catalogs = {v: export_variant(v, frozen[v], config) for v in config['variants']}
    comparison = []
    histories = {v: load(paths(v) / 'history.json') for v in config['variants']}
    for block in (35, 60):
        for group in ('raw', 'pressure'):
            a, b = histories['control'][block - 1], histories['rgb'][block - 1]
            comparison.append({'global_step': a['global_step'], 'block': block, 'scope': 'select600_fixed_raw_single',
                'group': group, 'control': a['summary'][group], 'rgb': b['summary'][group],
                'rgb_minus_control': {k: b['summary'][group][k] - a['summary'][group][k] for k in ('BA', 'AUC', 'BCE', 'real_recall', 'AI_recall')}})
    save(STATE / 'matched_endpoint_comparison.json', comparison)
    verify_sources()
    from fs_rgb_v27.audit import run as audit
    audited = audit(config, catalogs)
    require(audited['passed'], 'Final paired experiment audit failed')
    lines = ['# V27配对训练与交付完成', '',
        '两条均为fit6800、12000更新、相同处理与优化协议；仅RGB补充分支不同。无全量重训、预训练、EMA/SWA或自动上传。',
        'control为126289参数，rgb为127009参数（+720，约0.57%）；512全图与原16残差通道保留。', '',
        '| 模型 | 顺序 | 状态 | select原图BA | select处理BA | cal原图BA | cal处理BA |',
        '|---|---:|---|---:|---:|---:|---:|']
    for name in config['variants']:
        for index, item in enumerate(frozen[name]['finalists'], 1):
            lines.append(f"| {name} | {index} | {item['tag']} | {item['summary']['raw']['BA']*100:.2f}% | {item['summary']['pressure']['BA']*100:.2f}% | {item['cal600']['raw']['BA']*100:.2f}% | {item['cal600']['pressure']['BA']*100:.2f}% |")
    lines += ['', '原图BCE为主路径，处理Pareto候选为备用；cal600仅作诊断，没有因处理BA更高自动换序。原始/CMA BN及single/D4都比较，但不预设校准或TTA必然胜出。',
        '固定同更新/同部署对照见`matched_endpoint_comparison.json`；各自最优的差值不能直接视为RGB单因素收益。', '',
        '## 官方文件', '']
    for name in config['variants']:
        for item in catalogs[name]:
            lines.append(f"- {name} / {item['priority']}：`{item['file']}`；SHA256 `{item['sha256']}`。")
    lines += ['', '外部成绩仍待用户反馈。历史F_S的0.773不是本轮同协议control的实测成绩。',
        '候选和推理协议在测试图像推理前共同冻结，不根据测试AI数量重选模型、调阈值或融合。本轮没有生成融合文件。',
        '校准只使用训练池累积批统计，所有学习参数不变；不是逐层精确总体矩估计。',
        '最终审计见`final_audit.json`，包含两条原图/增强输入清单逐块一致、共享初始化一致、全部普通权重和开发预测、CMA参数不变及CSV格式。',
        '单seed结果只支持当前条件下的配对证据，不覆盖跨种子或跨来源结论。PPT没有自动修改。']
    (STATE / '完成报告.md').write_text('\n'.join(lines) + '\n', encoding='utf8')
    save(STATE / 'completion.json', {'complete': True, 'time': io.now(), 'variants': config['variants'],
        'training_updates_each': config['updates'], 'submissions_uploaded': 0, 'submissions': catalogs,
        'fixed_endpoint_and_selected_best_results_are_separate': True, 'external_scores_pending': True,
        'final_audit_passed': True})
    event('complete', variants=config['variants'], automatic_upload=False)


def run(config_path, phase='train', variant='both'):
    config_path = Path(config_path).resolve()
    config = load(config_path)
    validate_config(config)
    require(config_path.is_relative_to(ROOT), 'Use a repository-local configuration for a reproducible source contract')
    if phase == 'finish':
        require(all((paths(v) / 'training_complete.json').exists() for v in config['variants']), 'No complete matched runs; finish will not start preparation or training')
    runtime = prepare(config, config_path)
    if phase == 'train':
        requested = config['variants'] if variant == 'both' else [variant]
        for name in requested:
            verify_sources()
            train_variant(name, config, runtime)
    if all((paths(v) / 'training_complete.json').exists() for v in config['variants']):
        finish(config, runtime)
    elif phase == 'finish':
        raise RuntimeError('Cannot finish before both matched variants complete training')

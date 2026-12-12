"""Train the three full-image V34 Ferret variants under the frozen F_S stream."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import time
import traceback

import psutil
import torch
from torch import nn
from torch.nn import functional as F

from scripts.architecture_methods_models_v1 import Ferret
from scripts.cross_scale_v28 import common as c
from scripts.cross_scale_v28.data import training_loader

ROOT = c.ROOT
STUDY = ROOT / 'research/v34_20261212'
PLAN = ROOT / '实验规划/PJ3_v34_FS双分辨率与容量对照_具体实验方案_20261212.md'
CONTRACT = STUDY / 'contract.json'
VARIANTS = ('FS32', 'DUAL32', 'FS48')
PARAMETERS = dict(zip(VARIANTS, (126289, 143441, 274297)))
BLOCKS, STEPS = 40, 175


def folder(variant):
    return ROOT / 'runs' / f'V34_{variant}_s17'


def checkpoint(variant, block, state='raw'):
    return folder(variant) / 'checkpoints' / state / f'block{block:03d}.pt'


def event(stage, **fields):
    _, _, _, io = c.legacy()
    record = {'stage': stage, 'pid': os.getpid(), 'time': io.now(), **fields}
    c.save(STUDY / 'status.json', record)
    with (STUDY / 'events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)


class DualFerret(Ferret):
    def __init__(self):
        super().__init__(dim=32)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(34017)
            self.coarse_norms = nn.ModuleList([nn.BatchNorm2d(128) for _ in range(3)])
            self.coarse_projection = nn.Conv2d(128, 128, 1, bias=False)
            nn.init.kaiming_uniform_(self.coarse_projection.weight, nonlinearity='linear')
        self.use_coarse = True
        self.capture_shapes = False
        self.last_ratio = None

    def forward(self, images):
        with torch.autocast(images.device.type, enabled=False):
            images = images.float()
            residual = images - self.lpd(images)
        shallow = self.feature[0](self.cbr2(self.cbr1(residual)))
        first, second = self.feature[1]
        native = first(shallow)
        if self.use_coarse:
            pooled = F.avg_pool2d(shallow, 2, 2)
            coarse = first.layers[0](pooled)
            coarse = first.layers[2](self.coarse_norms[0](coarse))
            coarse = self.coarse_norms[1](first.layers[3](coarse))
            shortcut = self.coarse_norms[2](first.shortcut[0](pooled))
            coarse = first.relu(coarse + shortcut)
            up = F.interpolate(coarse, size=native.shape[-2:], mode='bilinear', align_corners=False)
            injected = self.coarse_projection(up) * .25
            if self.capture_shapes:
                self.last_shapes = [list(t.shape[1:]) for t in (shallow, pooled, native, coarse, injected)]
                self.last_ratio = float(injected.detach().float().norm() /
                                        native.detach().float().norm().clamp_min(1e-12))
            native = native + injected
        features = self.feature[2](second(native))
        return self.logit(self.avg_pool(features).flatten(1))


def model_for(variant):
    if variant == 'DUAL32':
        return DualFerret()
    return Ferret(dim=48 if variant == 'FS48' else 32)


def optimizer_for(model):
    return torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4, betas=(.9, .999))


def source_snapshot():
    files = [Path(__file__), PLAN, ROOT / 'AGENTS.md', ROOT / 'scripts/architecture_methods_models_v1.py',
             ROOT / 'scripts/cross_scale_v28/data.py', ROOT / 'scripts/cross_scale_v28/common.py',
             ROOT / 'scripts/hypotheses_v16/runner.py', ROOT / 'scripts/hypotheses_v16/common.py',
             ROOT / 'scripts/domain_v15/common.py', ROOT / 'scripts/history_control_v22/data.py',
             ROOT / 'runs/V22_M_OLD_s17/config.json']
    files += [c.ROLES / f'{name}.csv' for name in ('fit6800', 'select600', 'cal600', 'test1000')]
    return {str(f.relative_to(ROOT)).replace('\\', '/'): c.sha(f) for f in files}


def verify():
    contract = c.load(CONTRACT)
    c.require(contract['sources'] == source_snapshot(), 'V34 sources changed after the freeze')
    return contract


def preflight_trial(micro):
    old, step_fn, _, io = c.legacy()
    sampler, loader = training_loader({'workers': 0})
    sampler.epoch = 0
    iterator = iter(loader)
    batches = [next(iterator) for _ in range(5)]
    pixels = torch.stack(batches[0]['images'])
    digest = hashlib.sha256(pixels.numpy().tobytes()).hexdigest()
    reference = c.load(ROOT / 'research/content_condition_v29_20261210/checks/GPU_preflight.json')
    c.require(digest == reference['first_batch_pixel_sha256'], 'Historical M batch differs')
    old.setup()
    base = model_for('FS32')
    initial = io.cpu_state(base)
    rng = torch.get_rng_state().clone()
    del base
    old.setup()
    dual = model_for('DUAL32')
    c.require(torch.equal(torch.get_rng_state(), rng), 'Coarse initialization advanced the CPU RNG')
    c.require(all(torch.equal(v, dual.state_dict()[k]) for k, v in initial.items()), 'Common initialization differs')
    report = {}
    for variant in VARIANTS:
        old.setup()
        model = model_for(variant).cuda()
        optimizer = optimizer_for(model)
        params = sum(p.numel() for p in model.parameters())
        c.require(params == PARAMETERS[variant], f'Unexpected parameters for {variant}')
        if variant == 'DUAL32':
            model.eval()
            example = old.base.normalized(pixels[:2].cuda())
            reference_model = model_for('FS32').cuda().eval()
            reference_model.load_state_dict(initial)
            model.use_coarse = False
            with torch.inference_mode():
                torch.testing.assert_close(reference_model(example), model(example), rtol=0, atol=0)
            del reference_model
            model.use_coarse = True
            model.capture_shapes = True
            with torch.inference_mode():
                c.require(torch.isfinite(model(example)).all(), 'Nonfinite branch inference')
            c.require(model.last_shapes == [[64,128,128], [64,64,64], [128,64,64],
                                             [128,32,32], [128,64,64]], 'Dual shape mismatch')
            c.require(all(a.running_mean.data_ptr() != b.running_mean.data_ptr()
                          for a, b in zip(model.coarse_norms, (model.feature[1][0].layers[1],
                                                              model.feature[1][0].layers[4],
                                                              model.feature[1][0].shortcut[1]), strict=True)),
                      'Coarse BN buffers are shared')
            ratio = model.last_ratio
            model.capture_shapes = False
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        for step, batch in enumerate(batches):
            step_fn(model, optimizer, batch, step, microbatch=micro)
        row = {'parameters': params, 'discarded_updates': len(batches),
               'seconds_per_update': (time.perf_counter() - started) / len(batches),
               'peak_cuda_bytes': torch.cuda.max_memory_allocated()}
        if variant == 'DUAL32':
            names = ('feature.1.0.layers.0.conv3.weight', 'coarse_projection.weight', 'coarse_norms.0.weight')
            named = dict(model.named_parameters())
            gradients = {key: float(named[key].grad.detach().float().norm()) for key in names}
            c.require(all(math.isfinite(v) and v > 0 for v in gradients.values()), 'Inactive coarse branch')
            row.update(disabled_exact=True, shapes=model.last_shapes, injection_ratio=ratio, gradients=gradients)
        report[variant] = row
        del optimizer, model
        torch.cuda.empty_cache()
    return {'microbatch': micro, 'first_batch_pixel_sha256': digest, 'variants': report}


def preflight():
    if CONTRACT.exists():
        return verify()
    c.require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'CUDA BF16 required')
    event('preflight')
    try:
        report = preflight_trial(8)
    except torch.OutOfMemoryError:
        report = None
    if report is None:
        torch.cuda.empty_cache()
        event('preflight_fallback_common_microbatch', microbatch=4)
        report = preflight_trial(4)
    c.save(STUDY / 'preflight.json', report)
    result = {'sources': source_snapshot(), 'seed': 17, 'microbatch': report['microbatch'],
              'variants': list(VARIANTS), 'updates_per_variant': BLOCKS * STEPS,
              'preflight_sha256': c.sha(STUDY / 'preflight.json')}
    c.save(CONTRACT, result)
    event('preflight_passed', microbatch=report['microbatch'])
    return result


def train(variant, contract):
    old, step_fn, _, io = c.legacy()
    path = folder(variant)
    done = path / 'training_complete.json'
    if done.exists():
        c.require(c.load(done)['updates'] == BLOCKS * STEPS, 'Incomplete saved trajectory')
        return True
    old.setup()
    model = model_for(variant).cuda()
    optimizer = optimizer_for(model)
    sampler, batches = training_loader({'workers': 4})
    from hypotheses_v16.runner import microbatch_order
    last, recent, start = path / 'last.pt', [], 0
    identity = c.sha(CONTRACT)
    if last.exists():
        saved = torch.load(last, map_location='cpu', weights_only=False)
        c.require(saved['contract_sha256'] == identity and saved['variant'] == variant, 'Resume identity differs')
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        io.restore_rng(saved['rng'])
        batches.generator.set_state(saved['loader_rng'])
        recent, start = saved['history'], saved['block']
        c.require(len(recent) == start and saved['global_step'] == start * STEPS, 'Resume position differs')
        del saved
    event('training_started', variant=variant, block=start, update=start * STEPS,
          total_updates=BLOCKS * STEPS, microbatch=contract['microbatch'])
    for block in range(start + 1, BLOCKS + 1):
        if (STUDY / 'PAUSE').exists():
            event('paused', variant=variant, block=block-1)
            return False
        verify()
        sampler.epoch = block - 1
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        totals, exposures, grad = Counter(), [], 0.
        for offset, batch in enumerate(batches):
            step = (block - 1) * STEPS + offset
            c.require(Counter(batch['labels'].tolist()) == {0.:16, 1.:16}, 'Imbalanced fit batch')
            c.require(len(microbatch_order(batch['labels'])) == 32, 'Invalid class interleave')
            if variant == 'DUAL32':
                model.capture_shapes = offset == STEPS - 1
            result = step_fn(model, optimizer, batch, step, microbatch=contract['microbatch'])
            totals['loss'] += result['hard_BCE']
            totals['correct'] += int(((result['logits'] >= 0) == (batch['labels'] == 1)).sum())
            grad = max(grad, result['gradient'])
            exposures.extend({'image_id': key, 'label': int(batch['labels'][i]), 'global_step': step + 1,
                              **{field: batch[field][i] for field in ('condition','chain','scale','kernel')}}
                             for i, key in enumerate(batch['image_ids']))
            if offset % 50 == 0:
                event('training', variant=variant, block=block, update=step + 1, BCE=result['hard_BCE'])
        reference = c.rows(ROOT / f'runs/V28_A4_CSR_s17/exposure/block{block:03d}.csv')
        c.require(len(exposures) == STEPS * 32 and
                  [{key:str(value) for key,value in row.items()} for row in exposures] == reference,
                  'Training exposures differ from the archived M stream')
        c.table(path / 'exposure' / f'block{block:03d}.csv', exposures)
        state = io.cpu_state(model)
        cp = checkpoint(variant, block)
        io.checkpoint(cp, {'variant': variant, 'model': state, 'block': block, 'state': 'raw',
                           'contract_sha256': identity})
        log = {'block': block, 'global_step': block * STEPS, 'train_BCE': totals['loss'] / STEPS,
               'train_accuracy': totals['correct'] / (STEPS * 32), 'max_gradient': grad,
               'LR': old.rate_for(block * STEPS - 1), 'training_seconds': time.perf_counter() - started,
               'peak_cuda_bytes': int(torch.cuda.max_memory_allocated()), 'checkpoint_sha256': c.sha(cp)}
        if variant == 'DUAL32':
            log['coarse_injection_ratio_last_microbatch'] = model.last_ratio
        recent.append(log)
        io.checkpoint(last, {'variant': variant, 'model': state, 'optimizer': optimizer.state_dict(),
                             'block': block, 'global_step': block * STEPS, 'history': recent,
                             'rng': io.rng_state(), 'loader_rng': batches.generator.get_state(),
                             'contract_sha256': identity})
        c.save(path / 'history.json', recent)
        event('block_complete', variant=variant, **log)
    c.save(path / 'history.json', recent)
    c.save(done, {'updates': BLOCKS*STEPS, 'blocks': BLOCKS, 'parameters': PARAMETERS[variant],
                  'contract_sha256': identity})
    del optimizer, model, batches
    torch.cuda.empty_cache()
    event('training_complete', variant=variant, update=BLOCKS * STEPS)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('train', 'preflight'))
    args = parser.parse_args()
    STUDY.mkdir(parents=True, exist_ok=True)
    lock = STUDY / 'training.lock'
    if lock.exists():
        c.require(not psutil.pid_exists(c.load(lock)['pid']), 'V34 training is already running')
        lock.unlink()
    with lock.open('x', encoding='utf-8') as stream:
        json.dump({'pid': os.getpid()}, stream)
    try:
        contract = preflight()
        if args.phase == 'train':
            for model in VARIANTS:
                if not train(model, contract):
                    return
            event('first_round_training_complete')
    except Exception:
        event('failed', traceback=traceback.format_exc())
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()

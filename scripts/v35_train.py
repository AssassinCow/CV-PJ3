"""Train the V35 mixed-kernel Ferret pair with verified historical tickets."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import time
import traceback

from PIL import Image
import psutil
import torch
from torch import nn
from torch.nn import functional as F

from scripts import v34_train as v34
from scripts.architecture_methods_models_v1 import Ferret
from scripts.cross_scale_v28.data import loader, role, training_loader as historical_loader

c, ROOT = v34.c, v34.ROOT
STUDY = ROOT / 'research/v35_20261212'
PLAN = ROOT / '实验规划/PJ3_v35_最后一轮_FS处理链与前置双尺度_执行方案_20261212.md'
CONTRACT = STUDY / 'contract.json'
VARIANTS = ('A', 'B')
PARAMETERS = dict(zip(VARIANTS, (126289, 132449)))
BLOCKS, STEPS = v34.BLOCKS, v34.STEPS
old, _, _, _ = c.legacy()
from src.data import sample_rng, to_tensor


class MixedSampler(old.Sampler):
    def __iter__(self):
        for batch in super().__iter__():
            changed = set()
            cycle, position = batch[0][1:3]
            for chain_index, chain in enumerate(('pre', 'mid')):
                pick = int(sample_rng(17, cycle, position, 35010 + chain_index).integers(3))
                for label in (0, 1):
                    slots = [i for i, ticket in enumerate(batch)
                             if ticket[5] == chain and int(self.rows[ticket[0]]['label']) == label]
                    c.require(len(slots) == 3, 'Historical chain quota differs')
                    changed.add(slots[pick])
            yield [(*key, other_kernel(key[-1]) if i in changed else key[-1])
                   for i, key in enumerate(batch)]


def other_kernel(kernel):
    return {'bilinear': 'bicubic', 'bicubic': 'bilinear'}[kernel]


class MixedImages(old.TrainingImages):
    def __getitem__(self, ticket):
        index, cycle, _, _, condition, chain, edge, kernel, restore = ticket
        if restore == kernel:
            return {**super().__getitem__(ticket[:-1]), 'restore_kernel': restore}
        image = self._image(index)
        c.require(image.size == (512, 512) and image.mode == 'RGB', 'Unexpected native training image')
        quality = int(condition[4:])
        if chain == 'pre':
            image = old.previous.jpeg(image, quality, 2)
        image = image.resize((edge, edge), Image.Resampling[kernel.upper()])
        if chain == 'mid':
            image = old.previous.jpeg(image, quality, 2)
        image = image.resize((512, 512), Image.Resampling[restore.upper()])
        if bool(sample_rng(17, cycle, index, 11).random() < .5):
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        return {'images': to_tensor(image), 'label': int(self.rows[index]['label']),
                'image_id': self.rows[index]['image_id'], 'condition': condition, 'chain': chain,
                'scale': edge, 'kernel': kernel, 'restore_kernel': restore}


class TrainingImages(MixedImages):
    def __getitem__(self, ticket):
        item = super().__getitem__(ticket)
        return {key: item[key] for key in ('images', 'label', 'image_id', 'condition',
                                           'chain', 'scale', 'kernel', 'restore_kernel')}


def training_loader(workers):
    members = role('fit6800')
    sampler = MixedSampler(members, 'F_S')
    return sampler, loader(TrainingImages(members, 'F_S'), sampler=sampler, workers=workers)


def align_coarse(features):
    # Fine grid j has source centre 2j; coarse index j starts at 2j + 0.5.
    horizontal = F.pad(features, (1, 0, 0, 0), mode='replicate')[..., :-1]
    x = .75 * features + .25 * horizontal
    vertical = F.pad(x, (0, 0, 1, 0), mode='replicate')[..., :-1, :]
    return .75 * x + .25 * vertical


class FrontDualFerret(Ferret):
    def __init__(self):
        super().__init__(dim=32)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(35017)
            self.coarse_stem = nn.Sequential(
                nn.Conv2d(3, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU(inplace=True),
                nn.Conv2d(16, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            )
            self.coarse_projection = nn.Conv2d(32, 32, 1, bias=False)
            nn.init.kaiming_uniform_(self.coarse_projection.weight, nonlinearity='linear')
        self.intervention = 'normal'
        self.capture_shapes = False
        self.last_ratio = None

    def forward(self, images):
        with torch.autocast(images.device.type, enabled=False):
            images = images.float()
            residual = images - self.lpd(images)
            if self.intervention == 'swap':
                coarse = F.avg_pool2d(residual, 2)
            elif self.intervention == 'normal':
                # Averaging normalized float RGB commutes with fixed affine normalization.
                pooled = F.avg_pool2d(images, 2)
                coarse = pooled - self.lpd(pooled)
        fine = self.cbr2(self.cbr1(residual))
        if self.intervention != 'off':
            injection = .15 * self.coarse_projection(align_coarse(self.coarse_stem(coarse)))
            if self.capture_shapes:
                self.last_shapes = [list(x.shape[1:]) for x in (coarse, fine, injection)]
                self.last_ratio = float(injection.detach().float().norm() /
                                        fine.detach().float().norm().clamp_min(1e-12))
            fine = fine + injection
        return self.logit(self.avg_pool(self.feature(fine)).flatten(1))


def folder(variant):
    c.require(variant in VARIANTS, 'Unknown V35 variant')
    return ROOT / 'runs' / f'V35_{variant}_s17'


def checkpoint(variant, block, state='raw'):
    return folder(variant) / 'checkpoints' / state / f'block{block:03d}.pt'


def event(stage, **fields):
    _, _, _, io = c.legacy()
    record = {'stage': stage, 'pid': os.getpid(), 'time': io.now(), **fields}
    c.save(STUDY / 'status.json', record)
    with (STUDY / 'events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)


def model_for(variant):
    return FrontDualFerret() if variant == 'B' else Ferret(dim=32)


def optimizer_for(model):
    return v34.optimizer_for(model)


def source_snapshot():
    files = [Path(__file__), PLAN, ROOT / 'scripts/v34_train.py',
             ROOT / 'scripts/architecture_methods_models_v1.py',
             ROOT / 'scripts/cross_scale_v28/data.py', ROOT / 'scripts/cross_scale_v28/common.py',
             ROOT / 'scripts/hypotheses_v16/runner.py', ROOT / 'scripts/hypotheses_v16/common.py',
             ROOT / 'scripts/domain_v15/common.py', ROOT / 'src/data.py',
             ROOT / 'research/v34_20261212/contract.json', ROOT / 'AGENTS.md',
             c.ROLES / 'fit6800.csv', c.ROLES / 'select600.csv', c.ROLES / 'cal600.csv']
    return {f.relative_to(ROOT).as_posix(): c.sha(f) for f in files}


def verify():
    contract = c.load(CONTRACT)
    c.require(contract['sources'] == source_snapshot(), 'V35 training sources changed after freeze')
    return contract


def preflight():
    if CONTRACT.exists():
        return verify()
    c.require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'CUDA BF16 required')
    event('preflight')
    old, step_fn, _, io = c.legacy()
    sampler, mixed = training_loader(0)
    mix = iter(mixed)
    batches = [next(mix) for _ in range(5)]
    _, replay = historical_loader({'workers': 0})
    base_batch = next(iter(replay))
    pixels = torch.stack(base_batch['images'])
    pixel_hash = hashlib.sha256(pixels.numpy().tobytes()).hexdigest()
    original = c.load(v34.STUDY / 'preflight.json')
    c.require(original['microbatch'] == 8 and pixel_hash == original['first_batch_pixel_sha256'],
              'Historical microbatch or raw replay differs')
    first = batches[0]
    c.require(all(base_batch[field] == first[field] for field in ('image_ids','kernel','condition','chain','scale'))
              and torch.equal(base_batch['labels'], first['labels']), 'Historical first tickets differ')
    changed = [i for i in range(32) if first['kernel'][i] != first['restore_kernel'][i]]
    c.require(len(changed) == 4 and all(torch.equal(first['images'][i], base_batch['images'][i]) == (i not in changed)
                                       for i in range(32)), 'Historical pixels or mixed-kernel effect differs')
    ramp = torch.arange(4.).repeat(4,1)[None,None]
    torch.testing.assert_close(align_coarse(ramp)[0,0,2], torch.tensor([0.,.75,1.75,2.75]), rtol=0, atol=0)
    impulse = torch.zeros_like(ramp)
    impulse[0,0,1,1] = 1
    expected = torch.zeros_like(ramp)
    expected[0,0,1:3,1:3] = torch.tensor([[.5625,.1875],[.1875,.0625]])
    torch.testing.assert_close(align_coarse(impulse), expected, rtol=0, atol=0)
    old.setup()
    initial = io.cpu_state(model_for('A'))
    rng = torch.get_rng_state().clone()
    old.setup()
    coarse = model_for('B')
    c.require(torch.equal(torch.get_rng_state(), rng) and
              all(torch.equal(v, coarse.state_dict()[k]) for k,v in initial.items()), 'Common initialization differs')
    del coarse
    v34_payload = torch.load(v34.checkpoint('FS32',40),map_location='cpu',weights_only=True)
    v34_history = c.load(v34.folder('FS32') / 'history.json')[-1]
    c.require(v34_payload['contract_sha256'] == c.sha(v34.CONTRACT) and v34_payload['block'] == 40 and
              v34_history['checkpoint_sha256'] == c.sha(v34.checkpoint('FS32',40)) and
              c.load(v34.STUDY/'posthoc_0721_checkpoint/checkpoint_diagnostic.json')['FS32_b40_weights_exact_historical'],
              'Historical F_S anchor identity differs')
    report = {}
    usable = []
    for variant in VARIANTS:
        old.setup()
        model = model_for(variant).cuda()
        optimizer = optimizer_for(model)
        params = sum(p.numel() for p in model.parameters())
        c.require(params == PARAMETERS[variant], f'Unexpected parameter count for {variant}')
        try:
            if variant == 'B':
                model.eval()
                example = old.base.normalized(pixels[:2].cuda())
                reference = model_for('A').cuda().eval()
                reference.load_state_dict(initial)
                with torch.inference_mode():
                    model.intervention = 'off'
                    torch.testing.assert_close(reference(example), model(example), rtol=0, atol=0)
                    model.intervention = 'normal'
                    model.capture_shapes = True
                    c.require(torch.isfinite(model(example)).all(), 'Nonfinite B forward')
                    c.require(model.last_shapes == [[3,256,256],[32,256,256],[32,256,256]], 'B geometry differs')
                    model.intervention = 'swap'
                    c.require(torch.isfinite(model(example)).all(), 'Nonfinite swap forward')
                    model.intervention = 'normal'
                del reference, example
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            for step,batch in enumerate(batches):
                result = step_fn(model,optimizer,batch,step,microbatch=8)
            seconds = (time.perf_counter() - start) / len(batches)
            torch.testing.assert_close(torch.tensor(optimizer.param_groups[0]['lr']),
                                       torch.tensor(old.rate_for(len(batches)-1)), rtol=0, atol=0)
            row = {'parameters':params, 'discarded_updates':len(batches), 'seconds_per_update':seconds,
                   'peak_cuda_bytes':torch.cuda.max_memory_allocated()}
            if variant == 'B':
                gradients = {name:float(value.grad.float().norm()) for name,value in model.named_parameters()
                             if name.startswith(('coarse_stem.', 'coarse_projection.'))}
                c.require(all(math.isfinite(v) and v > 0 for v in gradients.values()), 'Inactive coarse branch')
                row.update(disabled_exact=True, shapes=model.last_shapes, injection_ratio=model.last_ratio,
                           gradient_norms=gradients)
            report[variant] = row
            usable.append(variant)
        except torch.OutOfMemoryError:
            if variant == 'A':
                raise
            report[variant] = {'skipped':'physical batch 8 exhausted CUDA memory in preflight'}
        del optimizer, model
        torch.cuda.empty_cache()
    c.save(STUDY/'preflight.json', {'variants':report,'mixed_pixel_indices':changed,'old_pixel_hash':pixel_hash,
                                  'microbatch':8,'R_b40_sha256':v34_history['checkpoint_sha256']})
    contract = {'sources':source_snapshot(),'seed':17,'microbatch':8,'variants':usable,
                'updates_per_variant':BLOCKS * STEPS,'preflight_sha256':c.sha(STUDY/'preflight.json')}
    c.save(CONTRACT,contract)
    event('preflight_passed', variants=usable)
    return contract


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
    sampler, batches = training_loader(4)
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
            if variant == 'B':
                model.capture_shapes = offset == STEPS - 1
            result = step_fn(model, optimizer, batch, step, microbatch=contract['microbatch'])
            totals['loss'] += result['hard_BCE']
            totals['correct'] += int(((result['logits'] >= 0) == (batch['labels'] == 1)).sum())
            grad = max(grad, result['gradient'])
            exposures.extend({'image_id': key, 'label': int(batch['labels'][i]), 'global_step': step + 1,
                              **{field: batch[field][i] for field in ('condition','chain','scale','kernel','restore_kernel')}}
                             for i, key in enumerate(batch['image_ids']))
            if offset % 50 == 0:
                event('training', variant=variant, block=block, update=step + 1, BCE=result['hard_BCE'])
        reference = c.rows(v34.folder('FS32') / f'exposure/block{block:03d}.csv')
        c.require(len(exposures) == STEPS * 32 and
                  [{key:str(value) for key,value in row.items() if key != 'restore_kernel'}
                   for row in exposures] == reference,
                  'Training exposures differ from the archived M stream')
        crossed = Counter((row['label'], row['chain'], row['kernel'], row['restore_kernel'])
                          for row in exposures if row['kernel'] != row['restore_kernel'])
        for label in (0, 1):
            for chain in ('pre', 'mid'):
                c.require(sum(n for (y, kind, _, _), n in crossed.items() if (y, kind) == (label, chain)) == STEPS,
                          'Invalid mixed-kernel dose')
        exposure_path = path / 'exposure' / f'block{block:03d}.csv'
        c.table(exposure_path, exposures)
        if variant == 'B':
            first = folder('A') / 'exposure' / exposure_path.name
            c.require(c.sha(exposure_path) == c.sha(first), 'A and B training tickets differ')
        state = io.cpu_state(model)
        cp = checkpoint(variant, block)
        io.checkpoint(cp, {'variant': variant, 'model': state, 'block': block, 'state': 'raw',
                           'contract_sha256': identity})
        log = {'block': block, 'global_step': block * STEPS, 'train_BCE': totals['loss'] / STEPS,
               'train_accuracy': totals['correct'] / (STEPS * 32), 'max_gradient': grad,
               'LR': old.rate_for(block * STEPS - 1), 'training_seconds': time.perf_counter() - started,
               'peak_cuda_bytes': int(torch.cuda.max_memory_allocated()), 'checkpoint_sha256': c.sha(cp),
               'ticket_sha256': c.sha(exposure_path),
               'mixed_kernel_exposures': {'/'.join(map(str,key)): n for key,n in sorted(crossed.items())}}
        if variant == 'B':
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
    parser.add_argument('phase', choices=('train','preflight'))
    args = parser.parse_args()
    STUDY.mkdir(parents=True, exist_ok=True)
    lock = STUDY / 'training.lock'
    if lock.exists():
        c.require(not psutil.pid_exists(c.load(lock)['pid']), 'V35 training is already running')
        lock.unlink()
    with lock.open('x', encoding='utf-8') as stream:
        json.dump({'pid':os.getpid()}, stream)
    try:
        contract = preflight()
        if args.phase == 'train':
            for variant in contract['variants']:
                if not train(variant, contract):
                    return
            event('first_round_training_complete', variants=contract['variants'])
    except Exception:
        event('failed', traceback=traceback.format_exc())
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()


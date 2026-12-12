"""Train V33 matched tracks without modifying frozen V26 artifacts."""
import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import traceback

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from architecture_methods_models_v1 import Ferret
from local_bag_v26 import common as old
from local_bag_v26 import data as v26
from local_bag_v26.evaluation import metrics
from local_bag_v26.models import LocalRGBBag, optimizer_for

ROOT = old.ROOT
STATE = ROOT / 'research/v33_20261212'
FOLDS = ROOT / 'research/robust_single_v19_20261204/roles'
NAMES = ('rgb_midlow', 'fs_single', 'fs_dual', 'fold_rgb', 'fold_rgb_midlow',
         'fold_fs_single', 'fold_fs_dual')
EXTRA = ('Q80_PRE400', 'Q80_MID400', 'G2')
GRID = (128, 208, 304, 384)
GRID_CENTERS = tuple((y, x) for y in GRID for x in GRID)
GRID_WIDE = tuple(i for i in range(16) if (i // 4 + i % 4) % 2 == 0)


@dataclass(frozen=True)
class Run:
    name: str

    @property
    def fold(self):
        return self.name.startswith('fold_')

    @property
    def ferret(self):
        return 'fs_' in self.name

    @property
    def dual(self):
        return self.name.endswith('_dual')

    @property
    def low(self):
        return self.name.endswith('_midlow')

    @property
    def steps(self):
        return (6125 if self.ferret else 10400) if self.fold else (7000 if self.ferret else 12000)

    @property
    def block_steps(self):
        return 175 if self.ferret else 200

    @property
    def blocks(self):
        return self.steps // self.block_steps

    @property
    def folder(self):
        return ROOT / 'runs' / ('V33_' + self.name.upper() + '_s17')

    def checkpoint(self, block, bn='raw'):
        return self.folder / 'checkpoints' / bn / f'block{block:03}.pt'

    def lr(self, step):
        if step < 400:
            return 3e-4 * (step + 1) / 400
        progress = (step - 400) / (self.steps - 1 - 400)
        return float(2e-5 + (3e-4 - 2e-5) * (1 + np.cos(np.pi * progress)) * .5)


def status(stage, **values):
    receipt = {'time': old.now(), 'stage': stage, **values}
    old.save(STATE / 'status.json', receipt)
    with (STATE / 'events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(receipt, ensure_ascii=False) + '\n')
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


def role(name):
    if name in ('fit_F1024', 'holdout_F1024_854'):
        return old.read_rows(FOLDS / f'{name}.csv')
    return old.role(name)


def audit_roles():
    names = ('fit6800', 'select600', 'cal600', 'fit_F1024', 'holdout_F1024_854')
    rows = {name: role(name) for name in names}
    sizes = dict(zip(names, (6800, 600, 600, 5946, 854)))
    for name, records in rows.items():
        assert len(records) == sizes[name]
        assert len({r['image_id'] for r in records}) == sizes[name]
        assert sum(int(r['label']) for r in records) * 2 == sizes[name]
        split = 'dev' if name in ('select600', 'cal600') else 'train'
        assert all(r['split'] == split for r in records)
    for left, right in (('fit6800', 'select600'), ('fit6800', 'cal600'),
                        ('select600', 'cal600'), ('fit_F1024', 'holdout_F1024_854')):
        for field in ('image_id', 'pixel_sha256', 'historical_group'):
            assert not ({r[field] for r in rows[left] if r[field]} &
                        {r[field] for r in rows[right] if r[field]})
    return sizes


class Sampler(v26.Sampler):
    def __init__(self, rows, steps):
        self.start_step, self.steps = 0, steps
        self.groups = [np.array([i for i, r in enumerate(rows) if int(r['label']) == label])
                       for label in (0, 1)]
        self.cycle = math.ceil(len(self.groups[0]) / 16)
        assert len(self.groups[0]) == len(self.groups[1])

    def __iter__(self):
        orders, active = None, None
        for step in range(self.start_step, self.start_step + self.steps):
            cycle, position = divmod(step, self.cycle)
            if cycle != active:
                random = v26.seed_rng(17, cycle, 0, 101)
                orders = [random.permutation(group) for group in self.groups]
                active = cycle
            selected = []
            for order in orders:
                ids = order[position * 16:position * 16 + 16].tolist()
                ids += order[:16 - len(ids)].tolist()
                assert len(set(ids)) == 16
                selected.append(ids)
            yield [(index, step, pair) for pair in range(16)
                   for index in (selected[0][pair], selected[1][pair])]


def ticket(run, step, pair):
    params = v26.ticket(step, pair)
    if run.low and params['chain'] == 'mid':
        rng = v26.seed_rng(17, step, pair, 33001)
        if rng.random() < .5:
            params['edge'] = int(rng.integers(288, 385))
    return params


def training_centers(step, pair):
    rng = v26.seed_rng(17, step, pair, 33002)
    centers = [(int(rng.integers(lo_y, hi_y)), int(rng.integers(lo_x, hi_x)))
               for lo_y, hi_y in ((128, 256), (256, 385))
               for lo_x, hi_x in ((128, 256), (256, 385))]
    return centers, tuple(sorted(rng.choice(4, size=2, replace=False).tolist()))


def crop(pixels, centers, wide):
    patches = []
    for i, (y, x) in enumerate(centers):
        radius = 128 if i in wide else 64
        patch = pixels[y-radius:y+radius, x-radius:x+radius]
        assert patch.shape == (radius * 2, radius * 2, 3)
        if radius == 128:
            patch = cv2.resize(patch, (128, 128), interpolation=cv2.INTER_AREA)
        patches.append(patch)
    return np.stack(patches)


class TrainingBags(v26.TrainingBags):
    def __init__(self, run, rows):
        super().__init__(rows)
        self.run = run

    def __getitem__(self, key):
        if self.array is None:
            self.array = np.load(old.NATIVE, mmap_mode='r')
        index, step, pair = key
        params = ticket(self.run, step, pair)
        pixels = v26.transform(self.array[self.indices[index]], params)
        if self.run.ferret:
            centers, wide = training_centers(step, pair)
            patches = crop(pixels, centers, wide if self.run.dual else ())
        else:
            patches = np.stack([pixels[y:y+128, x:x+128] for y, x in params['coordinates_yx']])
        row = self.rows[index]
        return {'images': torch.from_numpy(patches).permute(0, 3, 1, 2).contiguous(),
                'label': int(row['label']), 'image_id': row['image_id'], 'step': step,
                'pair': pair, 'ticket': json.dumps(params, sort_keys=True)}


class ResidualBag(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Ferret(dim=32)
        assert count(self) == 126289
        self.register_buffer('mean', torch.tensor(old.MEAN).reshape(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(old.STD).reshape(1, 3, 1, 1))
        self.patch_std = 0.

    def patch_logits(self, bags):
        batch, patches = bags.shape[:2]
        with torch.autocast('cuda', enabled=False):
            images = (bags.flatten(0, 1).float() - self.mean) / self.std
            residual = images - self.encoder.lpd(images)
        enc = self.encoder
        features = enc.feature(enc.cbr2(enc.cbr1(residual)))
        return enc.logit(enc.avg_pool(features).flatten(1)).reshape(batch, patches).float()

    def forward(self, bags):
        logits = self.patch_logits(bags)
        return logits.mean(dim=1)


def count(model):
    return sum(p.numel() for p in model.parameters())


def make(run):
    return ResidualBag() if run.ferret else LocalRGBBag()


def panel_file(name, condition):
    rows = role(name)
    identity = hashlib.sha256(json.dumps([(r['image_id'], int(r['label'])) for r in rows]).encode()).hexdigest()
    archived = old.ARCHIVE / identity[:12] / f'{condition}.npy'
    if archived.exists():
        receipt = old.load(archived.with_suffix('.json'))
        assert receipt['role'] == name and receipt['condition'] == condition and receipt['images'] == len(rows)
        assert receipt['bytes'] == archived.stat().st_size
        assert receipt['source_sha256'] == old.sha(ROOT / 'scripts/history_control_v22/data.py')
        return archived
    path = STATE / 'panels' / name / f'{condition}.npy'
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    source = np.load(old.NATIVE, mmap_mode='r')
    index = v26.native_indices()
    temporary = path.with_suffix('.tmp')
    output = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.uint8, shape=(len(rows), 512, 512, 3))
    for pos, row in enumerate(rows):
        output[pos] = panel_pixels(source[index[row['image_id']]], condition)
    output.flush()
    del output
    old.replace(temporary, path)
    return path


def panel_pixels(pixels, condition):
    if condition == 'P0_RAW':
        return pixels
    image = Image.fromarray(pixels)
    bilinear = Image.Resampling.BILINEAR
    if condition == 'G2':
        return np.asarray(v26.jpeg(image.crop((38, 38, 473, 473)).resize((512, 512), bilinear), 80, 2))
    if condition in ('Q80_PRE400', 'Q80_MID400'):
        if condition == 'Q80_PRE400':
            image = v26.jpeg(image, 80, 2)
        image = image.resize((400, 400), bilinear)
        if condition == 'Q80_MID400':
            image = v26.jpeg(image, 80, 2)
    elif condition == 'P3_MID384':
        image = v26.jpeg(image.resize((384, 384), bilinear), 75, 2)
    elif condition == 'U6':
        image = v26.jpeg(image.resize((384, 384), Image.Resampling.BOX), 85, 2)
    else:
        raise ValueError(f'Missing historical panel {condition}')
    return np.asarray(image.resize((512, 512), bilinear))


class EvaluationImages(Dataset):
    def __init__(self, run, name, condition, intervention=False):
        self.run, self.intervention = run, intervention
        self.test = name == 'test1000'
        if self.test:
            assert (STATE / 'decisions/final_before_test.json').exists()
            self.rows = old.read_rows(ROOT / 'research/competition_update_20261125/test_manifest.csv')
            assert [r['image_id'] for r in self.rows] == [r['image_id'] for r in role(name)]
            self.path = None
        else:
            self.rows = role(name)
            self.path = panel_file(name, condition)
        self.array = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        if self.test:
            base = ROOT / 'data/versions/ai_detection_20261125'
            path = (base / row['image_path']).resolve()
            assert path.is_relative_to((base / 'dataset/test').resolve())
            with Image.open(path) as image:
                pixels = np.array(image.convert('RGB'), copy=True)
        else:
            if self.array is None:
                self.array = np.load(self.path, mmap_mode='r')
            pixels = self.array[index]
        assert pixels.shape == (512, 512, 3)
        if self.run.ferret:
            wide = GRID_WIDE if self.run.dual and not self.intervention else ()
            inputs = torch.from_numpy(crop(pixels, GRID_CENTERS, wide)).permute(0, 3, 1, 2)
        else:
            inputs = torch.from_numpy(np.array(pixels, copy=True)).permute(2, 0, 1)
        return {'images': inputs.contiguous(), 'label': -1 if self.test else int(row['label']),
                'image_id': row['image_id'], 'historical_size': row.get('historical_size', '')}


def measure(rows):
    y = np.array([int(r['label']) for r in rows])
    score = np.array([float(r['logit']) for r in rows])
    result = metrics(y, score)
    fpr, tpr, _ = roc_curve(y, score, drop_intermediate=False)
    result['AI_at_FPR10'] = float(np.interp(.10, fpr, tpr))
    result['AI_groups'] = {}
    for size in ('128x128', '256x256', '512x512', '1024x1024'):
        group = (y == 1) & np.array([r['historical_size'] == size for r in rows])
        if group.any():
            result['AI_groups'][size] = {'n': int(group.sum()), 'recall': float((score[group] >= 0).mean())}
    return result


def evaluate(run, model, name, conditions, tag, checkpoint_sha, intervention=False):
    path = run.folder / 'predictions' / name / f'{tag}.csv'
    receipt = path.with_suffix('.json')
    if receipt.exists():
        saved = old.load(receipt)
        assert saved['checkpoint_sha256'] == checkpoint_sha and saved['conditions'] == list(conditions)
        assert old.sha(path) == saved['prediction_sha256']
        return saved['metrics']
    original_rng = old.rng_state()
    model.eval()
    records, summary = [], {}
    try:
        with torch.inference_mode():
            for condition in conditions:
                current = []
                dataset = EvaluationImages(run, name, condition, intervention)
                for batch in v26.loader(dataset, batch_size=8, workers=0):
                    tensor = batch['images'].cuda(non_blocking=True).float().div_(255)
                    if run.ferret:
                        patches = model.patch_logits(tensor)
                        output = patches.mean(dim=1)
                        small = patches[:, [i for i in range(16) if i not in GRID_WIDE]].mean(1).tolist()
                        wide = patches[:, list(GRID_WIDE)].mean(1).tolist()
                    else:
                        output = model(tensor)
                        small = wide = [None] * len(output)
                    for meta, logit, s, w in zip(batch['metadata'], output.tolist(), small, wide, strict=True):
                        assert math.isfinite(logit)
                        current.append({**meta, 'condition': condition, 'logit': logit,
                                        'prediction': int(logit >= 0), 'small_logit': s, 'wide_logit': w})
                assert [r['image_id'] for r in current] == [r['image_id'] for r in dataset.rows]
                records.extend(current)
                if name != 'test1000':
                    summary[condition] = measure(current)
    finally:
        old.restore_rng(original_rng)
    old.table(path, records)
    old.save(receipt, {'conditions': list(conditions), 'checkpoint_sha256': checkpoint_sha,
                       'prediction_sha256': old.sha(path), 'metrics': summary})
    return summary


def step_model(run, model, optimizer, batch, step, micro):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for group in optimizer.param_groups:
        group['lr'] = run.lr(step)
    objective = hard = 0.
    correct = 0
    for start in range(0, 32, micro):
        images = batch['images'][start:start + micro].cuda(non_blocking=True).float().div_(255)
        labels = batch['labels'][start:start + micro].cuda(non_blocking=True)
        assert int(labels.sum()) * 2 == len(labels)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            scores = model(images).float()
            loss = F.binary_cross_entropy_with_logits(scores, labels * .95 + .025, reduction='sum') / 32
        assert bool(torch.isfinite(loss))
        loss.backward()
        objective += float(loss.detach())
        hard += float(F.binary_cross_entropy_with_logits(scores.detach(), labels, reduction='sum')) / 32
        correct += int(((scores.detach() >= 0) == (labels >= .5)).sum())
    grad = float(nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True))
    optimizer.step()
    return objective, hard, correct, grad


def block_conditions(run, block):
    if run.fold:
        return ()
    if not run.ferret:
        return old.CONDITIONS
    return ('P0_RAW', 'P3_MID384', 'U6') if block % 2 == 0 else ('P0_RAW', 'P3_MID384')


def audit_tickets():
    base, treatment = Run('fold_rgb'), Run('rgb_midlow')
    changed = 0
    for step in range(256):
        for pair in range(16):
            a, b = ticket(base, step, pair), ticket(treatment, step, pair)
            assert all(a[k] == b[k] for k in a if k != 'edge')
            if a['edge'] != b['edge']:
                assert a['chain'] == 'mid' and 288 <= b['edge'] <= 384
                changed += 1
    assert .12 < changed / 4096 < .18
    rows = role('fit6800')
    a, b = v26.Sampler(rows, steps=215), Sampler(rows, 215)
    assert all(x == y for x, y in zip(a, b, strict=True))
    return changed / 4096


def preflight(run):
    old.setup()
    cv2.setNumThreads(1)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    rows = role('fit_F1024' if run.fold else 'fit6800')
    sampler = Sampler(rows, 4)
    dataset = TrainingBags(run, rows)
    batches = v26.loader(dataset, sampler=sampler, workers=0)
    options = [32, 16] if run.ferret else [32]
    for micro in options:
        try:
            old.setup()
            model = make(run).cuda()
            optimizer = optimizer_for(model)
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            for step, batch in enumerate(batches):
                step_model(run, model, optimizer, batch, step, micro)
            measured = (time.monotonic() - start) / 4
            peak = int(torch.cuda.max_memory_allocated())
            if not (STATE / 'checks' / f'{run.name}.json').exists():
                old.save(STATE / 'checks' / f'{run.name}.json', {'micro': micro, 'seconds_per_step': measured,
                         'peak_allocated_bytes': peak, 'parameters': count(model)})
            return micro
        except torch.OutOfMemoryError:
            if micro == options[-1]:
                raise
        finally:
            if 'optimizer' in locals():
                del optimizer
            if 'model' in locals():
                del model
            torch.cuda.empty_cache()


def train(run, micro):
    old.setup()
    cv2.setNumThreads(1)
    workers = 4
    paths = [Path(__file__), ROOT / 'scripts/architecture_methods_models_v1.py',
             *[ROOT / 'scripts/local_bag_v26' / key for key in ('data.py', 'models.py', 'common.py')]]
    paths += [FOLDS / 'fit_F1024.csv'] if run.fold else [old.ROLE_SOURCE / 'fit6800.csv', old.ROLE_SOURCE / 'select600.csv']
    contract = {'run': asdict(run), 'micro': micro, 'workers': workers, 'updates': run.steps,
                'files': {str(path.relative_to(ROOT)): old.sha(path) for path in paths}}
    old.freeze(run.folder / 'contract.json', contract)
    contract_sha = old.sha(run.folder / 'contract.json')
    last_path = run.folder / 'last.pt'
    model = make(run).cuda()
    optimizer = optimizer_for(model)
    history, start_block = [], 1
    pending = None
    if last_path.exists():
        saved = torch.load(last_path, map_location='cpu', weights_only=False)
        assert saved['contract_sha256'] == contract_sha
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        old.restore_rng(saved['rng'])
        history, start_block = saved['history'], saved['block'] + 1
        pending = saved.get('pending')
        del saved
    rows = role('fit_F1024' if run.fold else 'fit6800')
    sampler = Sampler(rows, run.block_steps)
    batches = v26.loader(TrainingBags(run, rows), sampler=sampler, workers=workers)

    def finalize(block, record):
        cp = run.checkpoint(block)
        conditions = block_conditions(run, block)
        started = time.monotonic()
        record['metrics'] = evaluate(run, model, 'select600', conditions, f'raw_b{block:03}', old.sha(cp)) if conditions else {}
        record['evaluation_seconds'] = time.monotonic() - started
        history.append(record)
        old.save(run.folder / 'history.json', history)
        old.checkpoint(last_path, {'model': old.cpu_state(model), 'optimizer': optimizer.state_dict(),
                                   'rng': old.rng_state(), 'history': history, 'block': block,
                                   'contract_sha256': contract_sha})
        status('block_complete', run=run.name, block=block, blocks=run.blocks,
               step=block * run.block_steps, updates=run.steps, metrics=record['metrics'],
               training_seconds=record['training_seconds'], evaluation_seconds=record['evaluation_seconds'])

    if pending:
        finalize(start_block - 1, pending)
    if start_block <= run.blocks:
        status('training_started', run=run.name, block=start_block, updates=run.steps, micro=micro)
    for block in range(start_block, run.blocks + 1):
        if (STATE / 'PAUSE').exists():
            status('paused', run=run.name, block=block)
            raise SystemExit(0)
        sampler.start_step = (block-1) * run.block_steps
        started = time.monotonic()
        accum = np.zeros(3)
        max_grad = 0.
        for offset, batch in enumerate(batches):
            step = sampler.start_step + offset
            meta = batch['metadata']
            assert all(a['step'] == b['step'] == step and a['ticket'] == b['ticket']
                       and (a['label'], b['label']) == (0, 1) for a, b in zip(meta[::2], meta[1::2]))
            objective, hard, correct, grad = step_model(run, model, optimizer, batch, step, micro)
            accum += (objective, hard, correct / 32)
            max_grad = max(max_grad, grad)
        record = {'block': block, 'step': block * run.block_steps,
                  'train_objective': float(accum[0] / run.block_steps),
                  'train_BCE': float(accum[1] / run.block_steps),
                  'train_accuracy': float(accum[2] / run.block_steps),
                  'max_grad': max_grad, 'learning_rate': run.lr(block * run.block_steps - 1),
                  'training_seconds': time.monotonic() - started}
        current = old.cpu_state(model)
        old.checkpoint(run.checkpoint(block), {'kind': 'raw', 'model': current, 'block': block,
                       'global_step': block * run.block_steps, 'contract_sha256': contract_sha})
        old.checkpoint(last_path, {'model': current, 'optimizer': optimizer.state_dict(),
                                   'rng': old.rng_state(), 'history': history, 'block': block,
                                   'pending': record, 'contract_sha256': contract_sha})
        finalize(block, record)
    old.save(run.folder / 'training_complete.json', {'updates': run.steps, 'blocks': run.blocks,
             'parameters': count(model), 'contract_sha256': contract_sha})
    status('training_complete', run=run.name, updates=run.steps)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('name', choices=NAMES)
    parser.add_argument('--micro', type=int, choices=(16, 32))
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    run = Run(args.name)
    if not (STATE / 'checks/roles.json').exists():
        old.save(STATE / 'checks/roles.json', {'sizes': audit_roles(), 'low_fraction': audit_tickets()})
    resource = STATE / 'checks' / f'{run.name}.json'
    micro = old.load(resource)['micro'] if resource.exists() else preflight(run)
    if not args.preflight_only:
        chosen = args.micro or micro
        assert chosen <= micro
        train(run, chosen)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        status('failed', traceback=traceback.format_exc())
        raise

"""Authorized real-data GPU checks; engineering updates are discarded."""
import copy
import io as buffers
import time

import numpy as np
import torch

from scripts.cross_scale_v28 import common as c
from scripts.cross_scale_v28.data import training_loader, Development, loader
from scripts.cross_scale_v28.models import build_model
from scripts.architecture_methods_models_v1 import Ferret


def equal(first, second):
    if isinstance(first, torch.Tensor):
        return isinstance(second, torch.Tensor) and torch.equal(first.cpu(), second.cpu())
    if isinstance(first, dict):
        return first.keys() == second.keys() and all(equal(first[k], second[k]) for k in first)
    if isinstance(first, (tuple, list)):
        return len(first) == len(second) and all(equal(x, y) for x, y in zip(first, second))
    if isinstance(first, np.ndarray):
        return np.array_equal(first, second)
    return first == second


def runtime_checks(config):
    old, train_step, _, io = c.legacy()
    old.setup()
    model = build_model().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sampling, batches = training_loader({**config, 'workers': 0})
    sampling.epoch = 0
    it = iter(batches)
    first, second = next(it), next(it)
    expected = c.rows(c.ROOT/'runs/V16_F_S_s17/exposure/block001.csv')[:32]
    fields = ('condition', 'chain', 'scale', 'kernel')
    c.require(first['image_ids'] == [r['image_id'] for r in expected], 'Historical first-batch IDs differ')
    for field in fields:
        c.require([str(x) for x in first[field]] == [r[field] for r in expected], 'Historical tickets differ: '+field)
    source_pixel_hash = __import__('hashlib').sha256(b''.join(x.numpy().tobytes() for x in first['images'])).hexdigest()
    began = time.perf_counter()
    train_step(model, opt, first, 0, microbatch=8)
    buffer = buffers.BytesIO()
    torch.save({'model': io.cpu_state(model), 'optimizer': opt.state_dict(), 'rng': io.rng_state()}, buffer)
    expected_step = train_step(model, opt, second, 1, microbatch=8)
    expected_model = io.cpu_state(model)
    expected_opt = copy.deepcopy(opt.state_dict())
    expected_rng = io.rng_state()
    buffer.seek(0)
    snapshot = torch.load(buffer, map_location='cpu', weights_only=False)
    rebuilt = build_model().cuda()
    restored_opt = torch.optim.AdamW(rebuilt.parameters(), lr=3e-4, weight_decay=1e-4)
    rebuilt.load_state_dict(snapshot['model'], strict=True)
    restored_opt.load_state_dict(snapshot['optimizer'])
    io.restore_rng(snapshot['rng'])
    actual_step = train_step(rebuilt, restored_opt, second, 1, microbatch=8)
    c.require(equal(expected_model, io.cpu_state(rebuilt)), 'Resume model differs after next step')
    c.require(equal(expected_opt, restored_opt.state_dict()), 'Resume optimizer differs')
    c.require(equal(expected_rng, io.rng_state()), 'Resume RNG differs')
    c.require(equal(expected_step, actual_step), 'Resume next-step outputs differ')
    seconds = time.perf_counter()-began
    del model, rebuilt, opt, restored_opt, batches, it
    # Reuse ordinary historical checkpoint for inference identity, never new control training.
    reference = Ferret().cuda().eval()
    checkpoint = c.ROOT/'runs/V16_F_S_s17/checkpoints/raw/block040.pt'
    reference.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=False)['model'], strict=True)
    prior = {r['image_id']: float(r['logit']) for r in c.rows(c.ROOT/'runs/V16_F_S_s17/select/raw/block040.csv')}
    batch = next(iter(loader(Development('select600', 'P0_RAW'), batch_size=32)))
    with torch.inference_mode():
        actual = reference(old.base.normalized(torch.stack(batch['images']).cuda())).flatten().cpu().numpy()
    expected = np.array([prior[i] for i in batch['image_ids']])
    error = float(np.max(np.abs(expected-actual)))
    c.require(error <= 1e-5 and np.array_equal(expected >= 0, actual >= 0), 'Historical input/normalization replay differs')
    c.save(c.STATE/'checks/runtime.json', {'status': 'PASSED', 'engineering_optimizer_updates_discarded': 3,
        'formal_updates': 0, 'first_batch_matches_legacy_tickets': True,
        'first_batch_pixels_sha256': source_pixel_hash, 'next_step_resume_exact': True,
        'reference_ordinary_checkpoint_sha256': c.sha(checkpoint), 'reference_max_logit_error_32_images': error,
        'three_engineering_updates_seconds': seconds, 'cuda_device': torch.cuda.get_device_name(0),
        'torch': torch.__version__, 'peak_cuda_bytes': torch.cuda.max_memory_allocated()})
    del reference
    torch.cuda.empty_cache()

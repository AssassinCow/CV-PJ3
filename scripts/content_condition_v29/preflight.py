"""Actual-data GPU checks; all optimizer executions are counted and discarded."""
from collections import Counter
import gc
import hashlib
import time

import torch

from scripts.content_condition_v29 import common as c
from scripts.content_condition_v29.data import training_loader
from scripts.content_condition_v29.models import build_model, parameter_report


def checks(config):
    old, train_step, unused_process, io = c.legacy()
    old.setup()
    sampler, batches = training_loader({**config, 'workers': 0})
    sampler.epoch = 0
    selected = []
    for index, batch in enumerate(batches):
        selected.append(batch)
        if index == 2:
            break
    first = selected[0]
    for label in (0., 1.):
        indices = [index for index, value in enumerate(first['labels'].tolist()) if value == label]
        c.require(Counter(first['chain'][index] for index in indices)
                  == {'raw': 6, 'direct': 4, 'pre': 3, 'mid': 3}, 'Original M slots changed')
    model = build_model().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    model.eval()
    normalized = old.base.normalized(torch.stack(first['images'][:8]).cuda())
    with torch.inference_mode():
        initial = model(normalized).flatten()
        repeated = model(normalized).flatten()
    c.require(torch.equal(initial, repeated) and torch.isfinite(initial).all(), 'Initial FP32 inference mismatch')
    torch.cuda.reset_peak_memory_stats()
    records = []
    for step, batch in enumerate(selected):
        for module in model.conditioners:
            module.capture_diagnostics = True
        if step == 1:
            io.checkpoint(c.STATE/'checks/preflight_before_step2.pt',
                {'model': io.cpu_state(model), 'optimizer': optimizer.state_dict(), 'rng': io.rng_state()})
        began = time.perf_counter()
        c.engineering_update(f'preflight_unique_step{step+1}')
        result = train_step(model, optimizer, batch, step, microbatch=8)
        row = {'step': step+1, 'BCE': result['hard_BCE'], 'seconds': time.perf_counter()-began,
               'gradient': result['gradient'], 'conditioners': []}
        for index, module in enumerate(model.conditioners):
            gradients = {name: float(getattr(module, name).weight.grad.norm())
                         for name in ('mean_projection', 'scale_projection', 'hidden_projection', 'output_projection')}
            c.require(gradients['output_projection'] > 0, 'Zero output-projection gradient')
            if step >= 1:
                c.require(gradients['mean_projection'] > 0 and gradients['hidden_projection'] > 0,
                          'New path failed to start')
            row['conditioners'].append({'index': index, **module.last_diagnostics, **gradients})
        if step == 1:
            expected = io.cpu_state(model)
            saved = torch.load(c.STATE/'checks/preflight_before_step2.pt', map_location='cpu', weights_only=False)
            model.load_state_dict(saved['model'], strict=True)
            optimizer.load_state_dict(saved['optimizer'])
            io.restore_rng(saved['rng'])
            c.engineering_update('preflight_step2_recovery_replay')
            replay = train_step(model, optimizer, batch, step, microbatch=8)
            c.require(replay['hard_BCE'] == result['hard_BCE'], 'Recovery loss differs')
            c.require(all(torch.equal(value, model.state_dict()[key].detach().cpu())
                          for key, value in expected.items()), 'Recovery model differs')
            row['recovery_replay_exact'] = True
        records.append(row)
    peak = torch.cuda.max_memory_allocated()
    c.require(peak < 10.5*1024**3, 'Pilot exceeded agreed GPU memory ceiling')
    c.save(c.STATE/'checks/GPU_preflight.json', {'passed': True, 'parameter_report': parameter_report(model),
        'peak_cuda_bytes': peak, 'discarded_optimizer_executions': 4,
        'first_batch_pixel_sha256': hashlib.sha256(torch.stack(first['images']).numpy().tobytes()).hexdigest(),
        'recovery_replay_exact': True, 'initial_FP32_repeat_exact': True, 'records': records,
        'formal_training_reinitializes_everything': True})
    del model, optimizer, batches, selected, normalized
    gc.collect()
    torch.cuda.empty_cache()
    c.event('GPU_preflight_complete', discarded_updates=4, peak_cuda_bytes=peak)

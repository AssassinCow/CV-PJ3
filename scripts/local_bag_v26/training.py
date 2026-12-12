import gc
import time
import torch
from torch.nn import functional as F

from local_bag_v26 import common as c
from local_bag_v26.data import TrainingBags, Sampler, loader
from local_bag_v26.evaluation import evaluate
from local_bag_v26.models import make, optimizer_for


def train_step(model, optimizer, batch, step, micro):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for group in optimizer.param_groups:
        group['lr'] = c.rate(step)
    labels_cpu = batch['labels']
    c.require(len(labels_cpu) == 32 and int(labels_cpu.sum()) == 16, 'batch balance')
    logits_out, objective, hard = [], 0., 0.
    for start in range(0, 32, micro):
        bags = batch['images'][start:start+micro].cuda(non_blocking=True).float().div_(255)
        labels = labels_cpu[start:start+micro].cuda(non_blocking=True)
        c.require(int(labels.sum()) * 2 == len(labels), 'physical microbatch balance')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(bags).float()
            loss = F.binary_cross_entropy_with_logits(logits, labels * .95 + .025, reduction='sum') / 32
        c.require(bool(torch.isfinite(loss)), 'nonfinite objective')
        loss.backward()
        objective += float(loss.detach())
        hard += float(F.binary_cross_entropy_with_logits(logits.detach(), labels, reduction='sum')) / 32
        logits_out.append(logits.detach().cpu())
    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
    stem_gradient = float(model.stem[0].weight.grad.norm())
    optimizer.step()
    return {'objective': objective, 'hard_BCE': hard, 'gradient': float(gradient),
            'stem_gradient': stem_gradient, 'logits': torch.cat(logits_out), 'patch_logit_std': model.patch_std}


def finalize_block(model, optimizer, block, step, history, sums, training_seconds):
    checkpoint = c.RUN/f'checkpoints/raw/block{block:03d}.pt'
    c.status('block_evaluation', block=block, global_step=step)
    evaluation_started = time.perf_counter()
    measured = evaluate(model, 'select600', f'block{block:03d}_raw_grid16', c.sha(checkpoint),
                        previous_tag=f'block{block-1:03d}_raw_grid16' if block>1 else None)
    record = {'block': block, 'global_step': step, 'time': c.now(),
        'train_objective': sums['objective']/c.BLOCK_STEPS, 'train_BCE': sums['hard_BCE']/c.BLOCK_STEPS,
        'train_accuracy': sums['correct']/(c.BLOCK_STEPS*32), 'gradient_max': sums['gradient_max'],
        'stem_gradient_mean': sums['stem_gradient']/c.BLOCK_STEPS, 'patch_logit_std_mean': sums['patch_std']/c.BLOCK_STEPS,
        'data_wait_seconds': sums['data_wait_seconds'], 'train_step_seconds': sums['step_seconds'],
        'training_seconds': training_seconds, 'evaluation_seconds': time.perf_counter()-evaluation_started,
        'peak_cuda_bytes': torch.cuda.max_memory_allocated(), 'learning_rate': c.rate(step-1),
        'summary': measured, 'checkpoint_sha256': c.sha(checkpoint)}
    history.append(record)
    c.save(c.RUN/'history.json', history)
    c.checkpoint(c.RUN/'last.pt', {'model': c.cpu_state(model), 'optimizer': optimizer.state_dict(),
        'rng': c.rng_state(), 'block': block, 'global_step': step, 'history': history,
        'data_stream_next_step': step, 'contract_sha256': c.sha(c.STATE/'contract.json')})
    c.status('block_complete', block=block, global_step=step, raw=measured['raw'], pressure=measured['pressure'],
             training_seconds=training_seconds, evaluation_seconds=record['evaluation_seconds'])


def train():
    if (c.RUN / 'training_complete.json').exists():
        c.verify_contract()
        c.require(c.load(c.RUN / 'training_complete.json')['global_step'] == c.UPDATES, 'incomplete cached training')
        return
    config = c.load(c.STATE / 'checks/preflight.json')
    c.setup()
    model = make().cuda()
    optimizer = optimizer_for(model)
    micro = config['microbatch']
    history, step, start_block = [], 0, 0
    saved = None
    for path in (c.RUN/'last.pt', c.RUN/'pending_block.pt'):
        if not path.exists():
            continue
        candidate = torch.load(path, map_location='cpu', weights_only=False)
        if saved is None or candidate['global_step'] > saved['global_step']:
            saved = candidate
        del candidate
    if saved is not None:
        c.require(saved['contract_sha256'] == c.sha(c.STATE / 'contract.json'), 'resume contract differs')
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        history, step, start_block = saved['history'], saved['global_step'], saved['block']
        c.restore_rng(saved['rng'])
        if len(history) < start_block:
            c.require('sums' in saved and len(history) == start_block-1, 'invalid pending block')
            c.status('resuming_pending_evaluation', block=start_block, global_step=step)
            finalize_block(model, optimizer, start_block, step, history, saved['sums'], saved['training_seconds'])
        del saved
    sampler = Sampler(c.role('fit6800'), start_step=step, steps=c.BLOCK_STEPS)
    batches = loader(TrainingBags(c.role('fit6800')), sampler=sampler, workers=config['workers'])
    c.status('training_started', start_block=start_block, global_step=step, microbatch=micro,
             workers=config['workers'], parameters=sum(p.numel() for p in model.parameters()))
    for block in range(start_block + 1, c.BLOCKS+1):
        c.pause_requested()
        c.verify_contract()
        sampler.start_step = (block-1)*c.BLOCK_STEPS
        sums = {'objective': 0., 'hard_BCE': 0., 'correct': 0, 'data_wait_seconds': 0.,
                'step_seconds': 0., 'gradient_max': 0., 'stem_gradient': 0., 'patch_std': 0.}
        exposures, started = [], time.perf_counter()
        previous = started
        torch.cuda.reset_peak_memory_stats()
        for offset, batch in enumerate(batches):
            c.require(step == sampler.start_step+offset, 'update stream mismatch')
            sums['data_wait_seconds'] += time.perf_counter()-previous
            c.require(all(m['step'] == step for m in batch['metadata']), 'exposure step mismatch')
            for pair in range(16):
                a, b = batch['metadata'][pair*2:pair*2+2]
                c.require(a['label'] == 0 and b['label'] == 1 and a['ticket'] == b['ticket'], 'class ticket asymmetry')
            update_start = time.perf_counter()
            result = train_step(model, optimizer, batch, step, micro)
            sums['step_seconds'] += time.perf_counter()-update_start
            step += 1
            for key in ('objective', 'hard_BCE', 'stem_gradient'):
                sums[key] += result[key]
            sums['patch_std'] += result['patch_logit_std']
            sums['correct'] += int(((result['logits']>=0) == (batch['labels']>=.5)).sum())
            sums['gradient_max'] = max(sums['gradient_max'], result['gradient'])
            exposures.extend(batch['metadata'])
            if offset % 25 == 0 or offset == c.BLOCK_STEPS-1:
                elapsed = time.perf_counter()-started
                c.status('training', block=block, global_step=step, total_updates=c.UPDATES,
                    loss=result['objective'], learning_rate=c.rate(step-1), microbatch=micro,
                    seconds_per_update=elapsed/(offset+1), data_wait_fraction=sums['data_wait_seconds']/max(elapsed,1e-9),
                    estimated_remaining_training_seconds=(c.UPDATES-step)*sums['step_seconds']/(offset+1))
            previous = time.perf_counter()
        training_seconds = time.perf_counter()-started
        c.require(step == block*c.BLOCK_STEPS and len(exposures) == c.BLOCK_STEPS*32, 'block accounting')
        c.table(c.RUN/f'exposure/block{block:03d}.csv', exposures)
        checkpoint = c.RUN/f'checkpoints/raw/block{block:03d}.pt'
        c.checkpoint(checkpoint, {'model': c.cpu_state(model), 'global_step': step, 'block': block,
                                'kind': 'raw', 'contract_sha256': c.sha(c.STATE/'contract.json')})
        # Save complete recovery BEFORE evaluation; a failed evaluation can be replayed without repeating optimizer updates.
        c.checkpoint(c.RUN/'pending_block.pt', {'model': c.cpu_state(model), 'optimizer': optimizer.state_dict(),
            'rng': c.rng_state(), 'block': block, 'global_step': step, 'history': history, 'sums': sums,
            'training_seconds': training_seconds, 'contract_sha256': c.sha(c.STATE/'contract.json')})
        finalize_block(model, optimizer, block, step, history, sums, training_seconds)
    c.save(c.RUN/'training_complete.json', {'complete': True, 'global_step': step, 'blocks': c.BLOCKS,
        'image_exposures': step*32, 'patch_exposures': step*32*4,
        'parameters': sum(p.numel() for p in model.parameters()), 'time': c.now(),
        'contract_sha256': c.sha(c.STATE/'contract.json')})
    del batches, optimizer, model
    gc.collect()
    torch.cuda.empty_cache()

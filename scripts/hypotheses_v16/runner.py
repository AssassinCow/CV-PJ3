import torch
from torch.nn import functional

from domain_v15 import runner as previous
from hypotheses_v16 import common as shared
from hypotheses_v16.models import margin_loss, model_for


def microbatch_order(labels):
    real = torch.nonzero(labels == 0).flatten().tolist()
    generated = torch.nonzero(labels == 1).flatten().tolist()
    shared.require(len(real) == len(generated), 'Ferret batch must be class balanced')
    return [index for pair in zip(real, generated) for index in pair]


def train_step(model, optimizer, batch, step, smoothing=0., microbatch=None, amp=True, rate_override=None):
    model.train()
    if microbatch is None:
        path = shared.STATE / 'checks/training_preflight.json'
        microbatch = shared.load(path)['ferret_microbatch'] if hasattr(model, 'lpd') and path.exists() else 8
    for group in optimizer.param_groups:
        group['lr'] = shared.rate_for(step) if rate_override is None else rate_override
    optimizer.zero_grad(set_to_none=True)
    count = len(batch['labels'])
    outputs = torch.empty(count)
    order = microbatch_order(batch['labels']) if hasattr(model, 'lpd') else list(range(count))
    objective, hard_BCE = 0., 0.
    for offset in range(0, count, microbatch):
        indices = order[offset:offset + microbatch]
        images = torch.stack([batch['images'][index] for index in indices]).cuda(non_blocking=True)
        labels = batch['labels'][indices].cuda(non_blocking=True)
        if hasattr(model, 'lpd'):
            shared.require(int(labels.sum()) * 2 == len(indices), 'Single-class BN microbatch')
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
            logits = shared.forward(model, images).float()
            loss = (margin_loss(model.last_similarity, labels).sum() if getattr(model, 'v16_recipe', '') == 'G2'
                    else functional.binary_cross_entropy_with_logits(logits, labels, reduction='sum')) / count
            hard = functional.binary_cross_entropy_with_logits(logits.detach(), labels, reduction='sum') / count
        shared.require(bool(torch.isfinite(loss)), 'Nonfinite V16 objective')
        loss.backward()
        objective += float(loss.detach())
        hard_BCE += float(hard)
        outputs[indices] = logits.detach().cpu()
    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
    optimizer.step()
    return {'objective': objective, 'hard_BCE': hard_BCE, 'logits': outputs, 'gradient': float(gradient)}


NAMESPACE = {**previous.__dict__, 'shared': shared, 'model_for': model_for, 'train_step': train_step, 'scales_for': lambda variant: None}
train = shared.bind(previous.train, NAMESPACE)

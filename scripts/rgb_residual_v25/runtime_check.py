"""Engineering-only resume and TTA checks; no formal trajectory updates."""
import gc
import time
import torch

from rgb_residual_v25 import common as c
from rgb_residual_v25.data import TrainingImages, Sampler, collate
from rgb_residual_v25.models import make, optimizer_for, d4
from rgb_residual_v25.training import train_step
from rgb_residual_v25.evaluation import predict_batch


def run():
    c.setup(17)
    c.status('engineering_resume_check')
    source_receipt = c.ROOT / 'research/competition_update_20261125/rgb_cache.json'
    reference = c.load(source_receipt)
    c.require(c.sha(c.NATIVE) == reference['cache_sha256'], 'native cache full digest changed')
    c.require(c.sha(c.METADATA) == reference['metadata_sha256'], 'native metadata full digest changed')
    dataset = TrainingImages(c.role('fit6800'))
    keys = next(iter(Sampler(dataset.rows)))
    batch = collate([dataset[key] for key in keys])
    model = make().cuda()
    optimizer = optimizer_for(model)
    micro = c.load(c.STATE / 'checks/preflight.json')['microbatch']
    train_step(model, optimizer, batch, 0, micro)
    temporary = c.STATE / 'engineering/resume_test.pt'
    c.checkpoint(temporary, {'model': c.cpu_state(model), 'optimizer': optimizer.state_dict(), 'rng': c.rng_state()})
    first = train_step(model, optimizer, batch, 1, micro)
    expected = c.cpu_state(model)
    del optimizer
    gc.collect()
    saved = torch.load(temporary, map_location='cpu', weights_only=False)
    model.load_state_dict(saved['model'], strict=True)
    optimizer = optimizer_for(model)
    optimizer.load_state_dict(saved['optimizer'])
    c.restore_rng(saved['rng'])
    second = train_step(model, optimizer, batch, 1, micro)
    actual = c.cpu_state(model)
    mismatches = [key for key in expected if not torch.equal(expected[key], actual[key])]
    c.require(not mismatches and first['objective'] == second['objective'], 'optimizer/RNG resume is not exact: ' + str(mismatches[:4]))
    model.eval()
    images = batch['images'][:2].cuda().float().div_(255)
    with torch.inference_mode():
        pooled = torch.sigmoid(predict_batch(model, images, True))
        explicit = torch.stack([torch.sigmoid(model(d4(images, v)).float().double()) for v in range(8)]).mean(0)
    max_error = float((pooled - explicit).abs().max())
    c.require(max_error < 1e-12, 'D4 probability mean differs')
    c.save(c.STATE / 'checks/runtime.json', {'passed': True, 'resume_model_optimizer_RNG_exact': True,
           'all_state_tensors_compared': len(actual), 'engineering_updates': 3,
           'TTA_probability_mean_max_abs_error': max_error,
           'native_cache_full_SHA256': reference['cache_sha256'], 'source_cache_receipt_SHA256': c.sha(source_receipt),
           'formal_training_steps': 0})
    del model, optimizer, expected, actual, saved
    gc.collect()
    torch.cuda.empty_cache()
    c.status('engineering_checks_passed', exact_resume=True, TTA_error=max_error)


if __name__ == '__main__':
    run()

"""Train the combined MSCR model with the F_S recipe. No test data or EMA."""
import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from mscr_ferret import build_model
from scripts.mscr_data import BalancedBatches, Images, ROOT, ROLES, SPLITS, read_roles
from src.data import RGB_MEAN, RGB_STD, file_sha256

CONFIG = ROOT / 'configs/final/fs_s17.json'


def learning_rate(step, cfg):
    peak, warm = cfg['learning_rate'], cfg['warmup_updates']
    if step < warm:
        return peak * (step + 1) / warm
    progress = (step - warm) / (cfg['cosine_horizon'] - warm - 1)
    rate = 1e-6 + .5 * (peak - 1e-6) * (1 + math.cos(math.pi * progress))
    return rate * (.25 if step >= cfg['quarter_LR_step'] else 1.)


def normalized(x, device):
    x = x.to(device, non_blocking=True)
    return (x - x.new_tensor(RGB_MEAN)[None, :, None, None]) / x.new_tensor(RGB_STD)[None, :, None, None]


def update(model, optimizer, batch, device, step, cfg):
    model.train()
    images, labels = batch
    if labels.tolist() != [0, 1] * 16:
        raise ValueError('Expected 16 interleaved pairs')
    for group in optimizer.param_groups:
        group['lr'] = learning_rate(step, cfg)
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device=device)
    for x, y in zip(images.split(8), labels.split(8)):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            logits = model(normalized(x, device)).flatten().float()
            loss = F.binary_cross_entropy_with_logits(logits, y.to(device).float(), reduction='sum') / 32
        loss.backward()
        total += loss.detach()
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip'], error_if_nonfinite=True)
    if not torch.isfinite(total):
        raise FloatingPointError('Nonfinite loss')
    optimizer.step()
    return total.item()


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    loss = correct = seen = 0
    for x, y in loader:
        z = model(normalized(x, device)).flatten().float().cpu()
        if not torch.isfinite(z).all():
            raise FloatingPointError('Nonfinite evaluation')
        loss += F.binary_cross_entropy_with_logits(z, y.float(), reduction='sum').item()
        correct += int(((z >= 0) == y.bool()).sum())
        seen += len(y)
    return {'n': seen, 'accuracy': correct / seen, 'bce': loss / seen}


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def checkpoint(run, block):
    return run / f'block{block:03d}.pt'


def train(args, model, batches, sampler, select, cal, cfg, device):
    run = args.run
    sources = [CONFIG, Path(__file__), ROOT/'scripts/mscr_data.py', ROOT/'src/data.py',
               ROOT/'mscr_ferret/model.py', ROOT/'scripts/cross_scale_v28/models.py',
               ROOT/'scripts/architecture_methods_models_v1.py',
               *(ROLES/(name + '.csv') for name in SPLITS)]
    contract = {'architecture': 'MSCR-Ferret', 'seed': cfg['seed'], 'device': str(device),
                'parameters': 147809, 'policy': 'select600 native: max accuracy, min BCE, earliest',
                'sha256': {p.relative_to(ROOT).as_posix(): file_sha256(p) for p in sources}}
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    history = []
    if args.resume:
        if (run/'result.json').exists():
            raise ValueError('This run is already complete')
        latest = max(run.glob('block[0-9][0-9][0-9].pt'))
        saved = torch.load(latest, map_location='cpu', weights_only=True)
        history = saved['history']
        if (saved['contract'] != contract or saved['kind'] != 'raw' or
                latest != checkpoint(run, len(history)) or saved['global_step'] != len(history) * len(sampler)):
            raise ValueError('Checkpoint, code or split mismatch')
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['cpu_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(saved['cuda_rng'])
    else:
        run.mkdir(parents=True, exist_ok=False)
        write_json(run/'contract.json', contract)

    for block in range(len(history) + 1, cfg['blocks'] + 1):
        sampler.block = block - 1
        losses = []
        for i, batch in enumerate(batches):
            step = sampler.block * len(sampler) + i
            losses.append(update(model, optimizer, batch, device, step, cfg))
        if len(losses) != cfg['updates_per_block']:
            raise RuntimeError('Unexpected step count')
        record = {'block': block, 'train_bce': sum(losses) / len(losses),
                  'select600': evaluate(model, select, device)}
        history.append(record)
        path = checkpoint(run, block)
        temp = path.with_suffix('.tmp')
        torch.save({'kind': 'raw', 'contract': contract, 'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(), 'global_step': block * len(sampler),
                    'history': history, 'cpu_rng': torch.get_rng_state(),
                    'cuda_rng': torch.cuda.get_rng_state() if device.type == 'cuda' else None}, temp)
        temp.replace(path)
        write_json(run/'history.json', history)
        print(json.dumps(record), flush=True)

    best = min(history, key=lambda r: (-r['select600']['accuracy'], r['select600']['bce'], r['block']))
    path = checkpoint(run, best['block'])
    result = {'file': path.name, 'sha256': file_sha256(path), 'selected': best}
    write_json(run/'selected.json', result)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model'], strict=True)
    result['cal600'] = evaluate(model, cal, device)
    write_json(run/'result.json', result)
    print(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--check-only', action='store_true', help='Check data and forward pass, no training')
    action.add_argument('--train', action='store_true', help='Create a new from-scratch run')
    action.add_argument('--resume', action='store_true', help='Resume last complete block of a trusted run')
    parser.add_argument('--run', type=Path, default=ROOT/'runs/MSCR_s17')
    parser.add_argument('--data', type=Path, default=ROOT/'data/versions/ai_detection_20261125')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--workers', type=int, default=0)
    args = parser.parse_args()
    if args.workers < 0:
        parser.error('Expected nonnegative workers')
    device = torch.device(args.device)
    if device.type == 'cuda' and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        parser.error('CUDA with BF16 required, or specify --device cpu')
    cfg = json.loads(CONFIG.read_text(encoding='utf-8-sig'))
    if (cfg['seed'], cfg['batch_size'], cfg['microbatch'], cfg['updates'], cfg['blocks'],
        cfg['updates_per_block'], cfg['processing'], cfg['EMA']) != (17, 32, 8, 7000, 40, 175, 'B1', False):
        raise ValueError('Incompatible base protocol')
    torch.manual_seed(cfg['seed'])
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    roles = read_roles()
    sampler = BalancedBatches(roles['fit6800'], cfg['seed'])
    def loader(name, **kwargs):
        return DataLoader(Images(args.data, roles[name]), num_workers=args.workers,
                          persistent_workers=args.workers > 0 and name == 'fit6800',
                          pin_memory=device.type == 'cuda', generator=torch.Generator().manual_seed(10017),
                          **kwargs)
    batches = loader('fit6800', batch_sampler=sampler)
    select, cal = (loader(name, batch_size=8) for name in ('select600', 'cal600'))
    model = build_model(cfg['seed']).to(device)
    if sum(p.numel() for p in model.parameters()) != 147809:
        raise ValueError('Unexpected MSCR parameter count')
    if args.check_only:
        images, labels = next(iter(batches))
        if labels.tolist() != [0, 1] * 16 or images.shape != (32, 3, 512, 512):
            raise ValueError('Invalid training batch')
        probe = evaluate(model, [(images[:8], labels[:8])], device)
        print(json.dumps({'checked': list(SPLITS), 'forward_images': probe['n'], 'updates': 0}))
        return
    train(args, model, batches, sampler, select, cal, cfg, device)


if __name__ == '__main__':
    main()

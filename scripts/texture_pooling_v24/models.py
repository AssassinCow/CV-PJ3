import hashlib

import numpy as np
import torch
from torch import nn

from architecture_methods_models_v1 import Ferret
from texture_pooling_v24 import common as shared


def texture_scores(raw):
    with torch.autocast('cuda', enabled=False):
        patches = raw.detach().float().reshape(-1, 3, 64, 8, 64, 8).permute(0, 2, 4, 1, 3, 5)
        horizontal = (patches[..., :, 1:] - patches[..., :, :-1]).abs().sum((-1, -2, -3))
        vertical = (patches[..., 1:, :] - patches[..., :-1, :]).abs().sum((-1, -2, -3))
        diagonal = (patches[..., 1:, 1:] - patches[..., :-1, :-1]).abs().sum((-1, -2, -3))
        opposite = (patches[..., 1:, :-1] - patches[..., :-1, 1:]).abs().sum((-1, -2, -3))
        return ((horizontal + vertical + diagonal + opposite) / 630).flatten(1)


def spatial_order(device):
    seed = int.from_bytes(hashlib.sha256(b'V24-spatial-ties').digest()[:8], 'little')
    return torch.as_tensor(np.random.default_rng(seed).permutation(4096), device=device)


def masks(raw, scores=None):
    scores = texture_scores(raw) if scores is None else scores
    permutation = spatial_order(raw.device)
    ordered = permutation[torch.argsort(scores[:, permutation], dim=1, stable=True)]
    poor, rich = ordered[:, :1024], ordered[:, -1024:]
    support = torch.sort(torch.cat((poor, rich), 1), dim=1).values
    fingerprints = raw.detach()[:, :, ::64, ::64].mul(255).round().clamp(0, 255).byte().cpu().numpy()
    orders = []
    for fingerprint in fingerprints:
        seed = int.from_bytes(hashlib.sha256(b'V24-pixel-group|' + fingerprint.tobytes()).digest()[:8], 'little')
        orders.append(np.random.default_rng(seed).permutation(2048))
    random_support = support.gather(1, torch.as_tensor(np.stack(orders), device=raw.device))
    flat = (scores.max(1).values - scores.min(1).values) <= 1e-8
    return {'scores': scores, 'rich': rich, 'poor': poor, 'random_A': random_support[:, :1024],
            'random_B': random_support[:, 1024:], 'flat': flat}


def masked_difference(features, selected, kind):
    first, second = ('rich', 'poor') if kind == 'RP_CONTRAST' else ('random_A', 'random_B')
    values = features.flatten(2)
    channels = values.shape[1]
    high = values.gather(2, selected[first][:, None].expand(-1, channels, -1)).mean(2)
    low = values.gather(2, selected[second][:, None].expand(-1, channels, -1)).mean(2)
    return (high - low).masked_fill(selected['flat'][:, None], 0)


class TextureFerret(Ferret):
    def __init__(self, kind):
        super().__init__(dim=32)
        self.texture_kind = kind
        original = self.logit[1]
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
            expanded = nn.Linear(256, 1)
            with torch.no_grad():
                expanded.weight[:, :128].copy_(original.weight)
                expanded.weight[:, 128:].zero_()
                expanded.bias.copy_(original.bias)
        self.logit[1] = expanded

    def components(self, images):
        mean = images.new_tensor((.485, .456, .406)).view(1, 3, 1, 1)
        std = images.new_tensor((.229, .224, .225)).view(1, 3, 1, 1)
        raw = (images * std + mean).clamp(0, 1)
        selected = masks(raw)
        features = self.feature(self.cbr2(self.cbr1(images - self.lpd(images))))
        shared.require(features.shape[1:] == (128, 64, 64), 'V24 feature geometry changed')
        difference = masked_difference(features, selected, self.texture_kind)
        return self.avg_pool(features).flatten(1), difference, selected

    def forward(self, images):
        pooled, difference, selected = self.components(images)
        pooled = self.logit[0](pooled)
        if getattr(self, 'zero_texture_difference', False):
            difference = torch.zeros_like(difference)
        return self.logit[1](torch.cat((pooled, difference), dim=1))


def model_for(kind='F_S'):
    shared.require(kind in ('F_S', 'RP_RAND', 'RP_CONTRAST'), 'Unknown V24 model')
    model = Ferret(dim=32) if kind == 'F_S' else TextureFerret(kind)
    shared.require(sum(parameter.numel() for parameter in model.parameters()) == (126289 if kind == 'F_S' else 126417),
                   'V24 parameter count differs')
    return model


def forward(model, images):
    return model(shared.normalized(images)).flatten()


def load_run(name, block=40):
    folder = shared.run_path(name)
    config = shared.load(folder / 'config.json')
    saved = torch.load(folder / f'checkpoints/raw/block{block:03d}.pt', map_location='cpu', weights_only=False)
    shared.require(saved.get('kind', 'raw') == 'raw', 'V24 requires ordinary checkpoint')
    model = model_for(config.get('model', 'F_S'))
    model.load_state_dict(saved['model'], strict=True)
    return model.cuda().eval(), config

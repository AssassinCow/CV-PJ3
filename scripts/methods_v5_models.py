import hashlib
from pathlib import Path
import sys
import warnings

import numpy as np
import torch
from torch import nn
from torch.nn import functional
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as vision
with warnings.catch_warnings():
    warnings.simplefilter('ignore', UserWarning)
    try:
        import pkg_resources
    except ModuleNotFoundError:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'research/methods_v5_20261127/runtime_compat'))
        try:
            import pkg_resources
        finally:
            sys.path.pop(0)
    from pytorch_wavelets import DWTForward

import next_round_v3 as frozen
from src.data import RGB_MEAN, RGB_STD
from src.models.npr import NPR


VARIANTS = ('W0', 'W1', 'T0', 'T1', 'T2', 'C0', 'C1', 'C2', 'C3')


def identity_rng(identity, step, purpose):
    digest = hashlib.sha256(f'17|{identity}|{step}|{purpose}'.encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], 'little'))


def normalized(images):
    mean = images.new_tensor(RGB_MEAN).view(1, 3, 1, 1)
    std = images.new_tensor(RGB_STD).view(1, 3, 1, 1)
    return (images - mean) / std


def decoded(images):
    mean = images.new_tensor(RGB_MEAN).view(1, 3, 1, 1)
    std = images.new_tensor(RGB_STD).view(1, 3, 1, 1)
    return images * std + mean


class MethodDetector(NPR):
    def __init__(self, variant):
        if variant not in VARIANTS:
            raise ValueError(variant)
        super().__init__()
        if frozen.replace_bn(self) != 24:
            raise ValueError('Expected24GroupNorm replacements')
        self.variant = variant
        self.identities = None
        self.context_step = 0
        self.capture = False
        self.last_diagnostic = {}
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(51701)
            if variant.startswith('W'):
                self.wavelet = DWTForward(J=1, mode='symmetric', wave='bior1.3')
            if variant in ('T1', 'T2'):
                self.relation_head = nn.Sequential(nn.Linear(1024, 128), nn.ReLU(), nn.Linear(128, 1))
                nn.init.zeros_(self.relation_head[-1].weight)
                nn.init.zeros_(self.relation_head[-1].bias)
            if variant.startswith('C'):
                self.content_encoder = nn.Sequential(
                    nn.Conv2d(3, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.ReLU(),
                    nn.Conv2d(32, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.ReLU())
                self.content_projection = nn.Conv2d(64, 512, 1)
                nn.init.zeros_(self.content_projection.weight)
                nn.init.zeros_(self.content_projection.bias)

    def context(self, identities, step=None):
        self.identities = list(identities)
        self.context_step = -1 if step is None else int(step)

    def detail_map(self, images):
        if self.variant.startswith('W'):
            with torch.autocast('cuda', enabled=False):
                _, bands = self.wavelet(images.float())
                residual = functional.interpolate(bands[0][:, :, 2], size=images.shape[-2:],
                                                  mode='bilinear', align_corners=False, antialias=True)
        else:
            reference = images[:, :, 0::2, 0::2].repeat_interleave(2, -2).repeat_interleave(2, -1)
            residual = (images - reference) * 2.0 / 3.0
        features = self.maxpool(self.relu(self.bn1(self.conv1(residual))))
        return self.layer2(self.layer1(features))

    @staticmethod
    def smooth(images):
        return vision.gaussian_blur(images, [13, 13], [2.0, 2.0])

    @classmethod
    def texture_scores(cls, images):
        with torch.autocast('cuda', enabled=False):
            raw = decoded(images.float())
            luminance = (raw * raw.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)).sum(1, keepdim=True)
            smooth = cls.smooth(luminance)
            horizontal = smooth.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).view(1, 1, 3, 3)
            vertical = horizontal.transpose(-1, -2)
            padded = functional.pad(smooth, (1, 1, 1, 1), mode='reflect')
            energy = functional.conv2d(padded, horizontal).square() + functional.conv2d(padded, vertical).square()
            return functional.adaptive_avg_pool2d(energy, (4, 4)).flatten(1)

    def groups(self, scores):
        indices = torch.argsort(scores, dim=1, stable=True)
        low, high = indices[:, :4], indices[:, -4:]
        if self.variant == 'T2':
            selected = torch.cat((low, high), dim=1)
            orders = [identity_rng(identity, self.context_step, 'texture-groups').permutation(8)
                      for identity in self.identities]
            order = torch.as_tensor(np.stack(orders), device=scores.device)
            shuffled = selected.gather(1, order)
            low, high = shuffled[:, :4], shuffled[:, 4:]
        return low, high

    def permute_content(self, content):
        batch, channels, height, width = content.shape
        blocks = content.reshape(batch, channels, 4, height // 4, 4, width // 4)
        blocks = blocks.permute(0, 2, 4, 1, 3, 5).reshape(batch, 16, channels, height // 4, width // 4)
        permutations = []
        for identity in self.identities:
            random = identity_rng(identity, self.context_step, 'content-blocks')
            while True:
                order = random.permutation(16)
                if bool(np.all(order != np.arange(16))):
                    permutations.append(order)
                    break
        order = torch.as_tensor(np.stack(permutations), device=content.device)
        selected = blocks[torch.arange(batch, device=content.device)[:, None], order]
        return selected.reshape(batch, 4, 4, channels, height // 4, width // 4).permute(0, 3, 1, 4, 2, 5).reshape_as(content)

    def forward(self, images):
        if self.identities is None or len(self.identities) != len(images):
            raise ValueError('Explicit per-image context required')
        features = self.detail_map(images)
        if self.variant.startswith('T'):
            scores = self.texture_scores(images)
            regions = functional.adaptive_avg_pool2d(features, (4, 4)).flatten(2).transpose(1, 2)
            low_indices, high_indices = self.groups(scores)
            owners = torch.arange(len(images), device=images.device)[:, None]
            low = regions[owners, low_indices].mean(1)
            high = regions[owners, high_indices].mean(1)
            mean = (low + high) / 2
            base = self.fc1(mean)
            relation = self.relation_head(torch.cat((mean, high - low), dim=1)) if self.variant != 'T0' else torch.zeros_like(base)
            if self.capture:
                self.last_diagnostic = {'scores': scores.detach().float().cpu().tolist(),
                                        'low_indices': low_indices.cpu().tolist(), 'high_indices': high_indices.cpu().tolist(),
                                        'base_logits': base.detach().float().cpu().flatten().tolist(),
                                        'relation_logits': relation.detach().float().cpu().flatten().tolist()}
            return base + relation
        if self.variant.startswith('C'):
            with torch.autocast('cuda', enabled=False):
                content = functional.avg_pool2d(self.smooth(images.float()), 8)
            content = self.content_encoder(content)
            if self.variant == 'C0':
                content = content.mean((-1, -2), keepdim=True).expand_as(content)
            elif self.variant == 'C2':
                content = self.permute_content(content)
            adjustment = 0.1 * torch.tanh(self.content_projection(content))
            if features.shape != adjustment.shape:
                raise ValueError('Content/detail feature geometry differs')
            adjusted = features + adjustment if self.variant == 'C3' else features * (1 + adjustment)
            if self.capture:
                self.last_diagnostic = {'adjustment_abs_mean': float(adjustment.detach().abs().mean()),
                                        'adjustment_abs_max': float(adjustment.detach().abs().max())}
            features = adjusted
        return self.fc1(self.avgpool(features).flatten(1))


def author_augment(image, identity, step):
    random = identity_rng(identity, step, 'SAFE-author-augmentation')
    angle = float(random.uniform(-180, 180))
    image = vision.rotate(image, angle, interpolation=InterpolationMode.NEAREST, expand=False, fill=0)
    factors = {name: float(random.uniform(0.5, 1.5)) for name in ('brightness', 'contrast', 'saturation')}
    operations = list(random.permutation(('brightness', 'contrast', 'saturation')))
    functions = {'brightness': vision.adjust_brightness, 'contrast': vision.adjust_contrast, 'saturation': vision.adjust_saturation}
    for operation in operations:
        image = functions[operation](image, factors[operation])
    tensor = vision.to_tensor(image)
    applied = bool(random.random() < 0.5)
    ratio = float(random.uniform(0, 0.75)) if applied else 0.0
    count = int(1024 * ratio)
    indices = random.choice(1024, size=count, replace=False).tolist() if count else []
    for index in indices:
        top, left = (index // 32) * 16, (index % 32) * 16
        tensor[:, top:top + 16, left:left + 16] = 0
    return tensor, {'angle': angle, 'jitter_factors': factors, 'jitter_order': operations,
                    'mask_applied': applied, 'mask_ratio_requested': ratio, 'masked_blocks': indices}

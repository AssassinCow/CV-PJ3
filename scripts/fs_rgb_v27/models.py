"""The original F_S trunk, with an optional 720-parameter RGB supplement.

Inputs: float RGB in [0,1], NCHW. Fixed normalization is performed exactly once.
No pretrained weights or historical checkpoints are loaded by this module.
"""
import torch
from torch import nn

from architecture_methods_models_v1 import Ferret

MEAN = (.485, .456, .406)
STD = (.229, .224, .225)
VARIANTS = ('control', 'rgb')


class FSWithRGB(nn.Module):
    def __init__(self, trunk, with_rgb=False, bn_momentum=.01):
        super().__init__()
        if not isinstance(trunk, Ferret) or trunk.cbr1[0].out_channels != 16:
            raise ValueError('Expected the original Ferret(dim=32) F_S trunk')
        self.trunk = trunk
        self.with_rgb = bool(with_rgb)
        self.register_buffer('mean', torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(STD).view(1, 3, 1, 1))
        if self.with_rgb:
            # Preserve the parent RNG stream; the additional branch must not alter shared initialization.
            with torch.random.fork_rng(devices=[]):
                self.rgb_stem = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1, bias=False),
                                              nn.BatchNorm2d(16), nn.ReLU(inplace=True))
                self.rgb_projection = nn.Conv2d(16, 16, 1, bias=False)
                nn.init.kaiming_normal_(self.rgb_stem[0].weight, mode='fan_out', nonlinearity='relu')
                nn.init.zeros_(self.rgb_projection.weight)
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.momentum = float(bn_momentum)
        self.capture_stats = False
        self.last_stats = {}

    def input_and_residual(self, images):
        if images.ndim != 4 or images.shape[1] != 3 or not images.is_floating_point():
            raise ValueError('Expected floating-point RGB NCHW input in [0,1]')
        # Median, constant-zero masked center, and subtraction keep FP32 even under BF16 autocast.
        with torch.autocast(device_type=images.device.type, enabled=False):
            normalized = (images.float() - self.mean.float()) / self.std.float()
            residual = normalized - self.trunk.lpd(normalized)
        return normalized, residual

    def features(self, images):
        normalized, residual = self.input_and_residual(images)
        med = self.trunk.cbr1(residual)
        if self.with_rgb:
            rgb = self.rgb_stem(normalized)
            correction = self.rgb_projection(rgb)
            fused = med + correction
        else:
            fused = med
        if self.capture_stats:
            with torch.no_grad():
                self.last_stats = {'normalized_dtype': str(normalized.dtype), 'residual_dtype': str(residual.dtype),
                    'median_stem_RMS': float(med.float().square().mean().sqrt())}
                if self.with_rgb:
                    self.last_stats.update(RGB_stem_RMS=float(rgb.float().square().mean().sqrt()),
                        RGB_correction_RMS=float(correction.float().square().mean().sqrt()))
        return self.trunk.feature(self.trunk.cbr2(fused))

    def forward(self, images):
        features = self.features(images)
        return self.trunk.logit(self.trunk.avg_pool(features).flatten(1)).flatten()


def make_model(variant='control', seed=17, bn_momentum=.01):
    if variant not in VARIANTS:
        raise ValueError(f'Unknown variant: {variant}')
    # CPU-only generator seeding avoids changing a caller's CUDA/dropout RNG state.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        trunk = Ferret(dim=32)
        result = FSWithRGB(trunk, with_rgb=variant == 'rgb', bn_momentum=bn_momentum)
    expected = 127009 if variant == 'rgb' else 126289
    if sum(p.numel() for p in result.parameters()) != expected:
        raise RuntimeError('F_S parameter contract changed')
    return result


def make_pair(seed=17, bn_momentum=.01):
    control = make_model('control', seed, bn_momentum)
    candidate = make_model('rgb', seed, bn_momentum)
    return control, candidate


def optimizer_for(model, learning_rate=3e-4, weight_decay=.01):
    decay, no_decay = [], []
    for parameter in model.parameters():
        (decay if parameter.ndim > 1 else no_decay).append(parameter)
    return torch.optim.AdamW([{'params': decay, 'weight_decay': weight_decay},
                             {'params': no_decay, 'weight_decay': 0.}], lr=learning_rate, betas=(.9, .999))

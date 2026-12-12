"""Complete A4_CSR backbone, with the frozen F_S frontend and classifier.

Inputs must already be normalized exactly once. No RGB branch or patch bag.
Construction is from scratch; no checkpoint or pretrained weights are read.
"""
import hashlib

import torch
from torch import nn
from torch.nn import functional as F

from scripts.architecture_methods_models_v1 import Ferret


class CSRConv(nn.Module):
    """Keep dilation responses distinct until local nonlinear comparison."""

    def __init__(self, original, channels, q):
        super().__init__()
        # Keep the original shared parameters and state-dict names unchanged.
        self.conv1 = original.conv1
        self.conv2 = original.conv2
        self.conv3 = original.conv3
        self.relation_q = nn.Conv2d(channels, q, 1, bias=False)
        self.relation_in = nn.Conv2d(3*q, 2*q, 1, bias=False)
        self.relation_mid = nn.Conv2d(2*q, q, 1, bias=False)
        self.relation_out = nn.Conv2d(q, channels, 1, bias=False)
        # Only this projection starts at zero. Avoid a second zero gate.
        nn.init.zeros_(self.relation_out.weight)
        self.capture_diagnostics = False
        self.last_diagnostics = {}

    def forward(self, features):
        a, b = self.conv1(features), self.conv2(features)
        u, v = self.relation_q(a), self.relation_q(b)
        # Conv autocast may be BF16; descriptors and pointwise activations FP32.
        u, v = u.float(), v.float()
        relation = torch.cat((u+v, u-v, torch.tanh(u)*torch.tanh(v)), dim=1)
        hidden = F.silu(self.relation_in(relation).float())
        residual = self.relation_out(self.relation_mid(hidden))
        base = self.conv3(a+b)
        if self.capture_diagnostics:
            with torch.no_grad():
                def rms(x):
                    return x.detach().float().square().mean().sqrt()
                sample = torch.cat((u.detach().flatten(), v.detach().flatten()))
                sample = sample[::max(1, sample.numel()//16384)][:16384].abs()
                values = torch.stack((rms(u), rms(v), sample.quantile(.5), sample.quantile(.95),
                    (sample > 3).float().mean(), rms(u+v), rms(u-v),
                    rms(torch.tanh(u)*torch.tanh(v)), rms(base), rms(residual),
                    rms(residual)/rms(base).clamp_min(1e-12))).cpu().tolist()
                self.last_diagnostics = dict(zip(('u_RMS', 'v_RMS', 'abs_uv_sample_p50',
                    'abs_uv_sample_p95', 'abs_uv_sample_fraction_gt3', 'sum_RMS', 'difference_RMS',
                    'product_RMS', 'base_RMS', 'relation_RMS', 'relation_to_base_RMS'), values))
        return base + residual


def build_model(seed=17):
    """Original construction order for shared weights; isolated extra RNG.

    This seeds the ordinary fresh F_S constructor, just like the archived run.
    Extra modules restore the CPU RNG, so they cannot shift shared weights or
    the subsequent Dropout RNG. Call before moving the model to a GPU.
    """
    torch.manual_seed(seed)
    model = Ferret(dim=32)
    for stage, block, channels, q in ((0, 0, 64, 8), (0, 1, 64, 8),
                                       (1, 0, 128, 16), (1, 1, 128, 16)):
        name = f'feature.{stage}.{block}.layers.0'
        key = f'V28.1|{seed}|{name}'.encode()
        extra_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], 'little') % (2**63-1)
        # Seeding CPU's generator directly avoids changing CUDA RNG streams.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(extra_seed)
            old = model.feature[stage][block].layers[0]
            model.feature[stage][block].layers[0] = CSRConv(old, channels, q)
    model.v28_variant = 'A4_CSR'
    return model


def parameter_report(model):
    extra = {name: p.numel() for name, p in model.named_parameters() if '.relation_' in name}
    return {'variant': 'A4_CSR', 'parameters': sum(p.numel() for p in model.parameters()),
            'relation_parameters': sum(extra.values()),
            'BN_count': sum(isinstance(m, nn.BatchNorm2d) for m in model.modules()),
            'relation_blocks': sum(isinstance(m, CSRConv) for m in model.modules()),
            'extra_parameters': extra}

"""Inputs are already normalized once; retain the original F_S parameter names."""
import hashlib
import math

import torch
from torch import nn
from torch.nn import functional

from scripts.architecture_methods_models_v1 import Ferret


def extra_module(seed, name, factory):
    derived = int.from_bytes(hashlib.sha256(f'V29|{seed}|{name}'.encode()).digest()[:8], 'little') % (2**63-1)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(derived)
        return factory()


def context_stem(input_channels, output_channels, stride):
    return nn.Sequential(nn.Conv2d(input_channels, output_channels, 3, stride, 1, bias=False),
                         nn.BatchNorm2d(output_channels), nn.ReLU(inplace=True))


def context_block(input_channels, output_channels, stride):
    return nn.Sequential(nn.Conv2d(input_channels, input_channels, 3, stride, 1,
                                   groups=input_channels, bias=False),
                         nn.Conv2d(input_channels, output_channels, 1, bias=False),
                         nn.BatchNorm2d(output_channels), nn.ReLU(inplace=True))


class Conditioner(nn.Module):
    def __init__(self, context_channels, residual_channels, hidden_channels, variant):
        super().__init__()
        self.variant = variant
        self.mean_projection = nn.Conv2d(context_channels, residual_channels, 1, bias=False)
        self.scale_projection = nn.Conv2d(context_channels, residual_channels, 1, bias=False)
        self.hidden_projection = nn.Conv2d(2*residual_channels, hidden_channels, 1, bias=False)
        self.output_projection = nn.Conv2d(hidden_channels, residual_channels, 1, bias=False)
        nn.init.zeros_(self.output_projection.weight)
        self.capture_diagnostics = False
        self.last_diagnostics = {}

    def forward(self, residual, context):
        if self.variant == 'SHIFT':
            context = torch.roll(context, (context.shape[-2]//2, context.shape[-1]//2), (-2, -1))
        mean = self.mean_projection(context).float()
        scale_logit = self.scale_projection(context).float()
        original = residual.float()
        scale = .5 + 1.5*torch.sigmoid(scale_logit-math.log(2))
        descriptor = ((original-mean)/(scale+1e-6) if self.variant != 'FUSE'
                      else mean+functional.silu(scale_logit))
        hidden = functional.silu(self.hidden_projection(torch.cat((original, descriptor), dim=1)).float())
        correction = self.output_projection(hidden)
        if self.capture_diagnostics:
            with torch.no_grad():
                def rms(values):
                    return values.detach().float().square().mean().sqrt()
                sampled = scale.detach().flatten()
                sampled = sampled[::max(1, sampled.numel()//16384)][:16384]
                values = torch.stack((rms(original), rms(context), rms(mean), rms(descriptor), rms(correction),
                    rms(correction)/rms(original).clamp_min(1e-12), sampled.min(), sampled.max(),
                    sampled.quantile(.05), sampled.quantile(.5), sampled.quantile(.95),
                    (sampled < .55).float().mean(), (sampled > 1.95).float().mean())).cpu().tolist()
                self.last_diagnostics = dict(zip(('residual_RMS', 'context_RMS', 'mu_RMS', 'descriptor_RMS',
                    'correction_RMS', 'correction_to_residual_RMS', 'scale_sample_min', 'scale_sample_max',
                    'scale_sample_p05', 'scale_sample_p50', 'scale_sample_p95',
                    'scale_sample_fraction_lt055', 'scale_sample_fraction_gt195'), values))
                self.last_diagnostics.update(residual_shape=list(residual.shape), context_shape=list(context.shape))
        return residual+correction


class ContentConditionedFerret(Ferret):
    def __init__(self, seed=17, variant='COND'):
        super().__init__(dim=32)
        if variant not in ('COND', 'FUSE', 'SHIFT'):
            raise ValueError('Unknown V29 variant')
        self.v29_variant = variant
        self.context_stem1 = extra_module(seed, 'context_stem1', lambda: context_stem(3, 8, 1))
        self.context_stem2 = extra_module(seed, 'context_stem2', lambda: context_stem(8, 16, 2))
        self.context_blocks = nn.ModuleList()
        self.conditioners = nn.ModuleList()
        specifications = ((16, 32, 64, 16, 2), (32, 32, 64, 16, 1),
                          (32, 64, 128, 32, 2), (64, 64, 128, 32, 1))
        for index, (context_in, context_out, residual_out, hidden, stride) in enumerate(specifications):
            self.context_blocks.append(extra_module(seed, f'context_blocks.{index}',
                lambda: context_block(context_in, context_out, stride)))
            self.conditioners.append(extra_module(seed, f'conditioners.{index}',
                lambda: Conditioner(context_out, residual_out, hidden, variant)))

    def forward(self, images):
        with torch.autocast(device_type=images.device.type, enabled=False):
            context = self.lpd(images.float())
            residual = images.float()-context
        residual = self.cbr2(self.cbr1(residual))
        context = self.context_stem2(self.context_stem1(context))
        for index, (stage_index, block_index) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
            residual = self.feature[stage_index][block_index](residual)
            context = self.context_blocks[index](context)
            residual = self.conditioners[index](residual, context)
        residual = self.feature[2](residual)
        return self.logit(self.avg_pool(residual).flatten(1))


def build_model(seed=17, variant='COND'):
    torch.manual_seed(seed)
    return ContentConditionedFerret(seed, variant)


def parameter_report(model):
    context = sum(parameter.numel() for name, parameter in model.named_parameters() if name.startswith('context_'))
    interaction = sum(parameter.numel() for name, parameter in model.named_parameters() if name.startswith('conditioners.'))
    total = sum(parameter.numel() for parameter in model.parameters())
    return {'variant': model.v29_variant, 'parameters': total, 'context_parameters': context,
            'interaction_parameters': interaction, 'parent_parameters': total-context-interaction,
            'BN_count': sum(isinstance(module, nn.BatchNorm2d) for module in model.modules()),
            'conditioner_count': len(model.conditioners)}

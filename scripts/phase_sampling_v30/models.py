"""Shared polyphase origins with unchanged convolution parameters and BN batches."""
import torch
from torch import nn
from torch.nn import functional

from scripts.architecture_methods_models_v1 import Ferret


class PhaseSelector(nn.Module):
    def __init__(self):
        super().__init__()
        self.forced_phase = None
        self.capture = False
        self.last_diagnostics = {}

    def forward(self, features):
        if features.shape[-2] % 2 or features.shape[-1] % 2:
            raise ValueError('V30 requires even spatial sizes at all three reductions')
        with torch.no_grad(), torch.autocast(features.device.type, enabled=False):
            values = features.detach().float()
            energies = torch.stack([values[:, :, dy::2, dx::2].square().mean((1, 2, 3))
                                    for dy in (0, 1) for dx in (0, 1)], dim=1)
            phases = energies.argmax(1)
            if self.forced_phase is not None:
                phases = torch.full_like(phases, self.forced_phase)
            if self.capture:
                top = energies.topk(2, dim=1).values
                margin = (top[:, 0]-top[:, 1])/top[:, 0].clamp_min(1e-12)
                self.last_diagnostics = {
                    'counts': torch.bincount(phases, minlength=4).cpu().tolist(),
                    'relative_margin_mean': float(margin.mean()),
                    'exact_ties': int((top[:, 0] == top[:, 1]).sum()),
                    'input_shape': list(features.shape)}
        return phases


def phase_convolution(layer, features, phases, fixed_zero=False):
    if layer.stride != (2, 2) or layer.padding_mode != 'zeros':
        raise ValueError('Only original zero-padded stride2 convolutions are supported')
    if fixed_zero:
        return layer(features)
    padding_y, padding_x = layer.padding
    height, width = features.shape[-2:]
    padded = functional.pad(features, (padding_x, padding_x+1, padding_y, padding_y+1))
    rows = torch.arange(height+2*padding_y, device=features.device)[None, :]+phases[:, None]//2
    selected = padded.gather(2, rows[:, None, :, None].expand(-1, features.shape[1], -1, padded.shape[-1]))
    columns = torch.arange(width+2*padding_x, device=features.device)[None, :]+phases[:, None]%2
    selected = selected.gather(3, columns[:, None, None, :].expand(-1, features.shape[1], selected.shape[-2], -1))
    return functional.conv2d(selected, layer.weight, layer.bias, layer.stride, 0,
                             layer.dilation, layer.groups)


class PhaseStem(nn.Sequential):
    def __init__(self, original):
        super().__init__(*list(original.children()))
        self.selector = PhaseSelector()

    def forward(self, features):
        phases = self.selector(features)
        sampled = phase_convolution(self[0], features, phases, self.selector.forced_phase == 0)
        return self[2](self[1](sampled))


class PhaseBlock(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.layers, self.shortcut, self.relu = original.layers, original.shortcut, original.relu
        self.selector = PhaseSelector()

    def forward(self, features):
        phases = self.selector(features)
        fixed = self.selector.forced_phase == 0
        dilated = self.layers[0]
        first = phase_convolution(dilated.conv1, features, phases, fixed)
        second = phase_convolution(dilated.conv2, features, phases, fixed)
        main = dilated.conv3(first+second)
        for layer in list(self.layers.children())[1:]:
            main = layer(main)
        shortcut = self.shortcut[1](phase_convolution(self.shortcut[0], features, phases, fixed))
        return self.relu(main+shortcut)


class PhaseFerret(Ferret):
    def __init__(self):
        super().__init__(dim=32)
        self.cbr2 = PhaseStem(self.cbr2)
        for stage in list(self.feature.children())[:2]:
            stage[0] = PhaseBlock(stage[0])


def selectors(model):
    return [(name, module) for name, module in model.named_modules() if isinstance(module, PhaseSelector)]


def build_model(variant):
    if variant == 'APS':
        return PhaseFerret()
    if variant == 'SHIFT':
        return Ferret(dim=32)
    raise ValueError('Unknown V30 variant')

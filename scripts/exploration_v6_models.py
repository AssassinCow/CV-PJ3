import hashlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from architecture_methods_models_v1 import Ferret, MaskMedianValues
import next_round_v3 as frozen
from src.data import RGB_MEAN, RGB_STD
from src.models.npr import NPR


CORE = ('M1', 'F1', 'R0', 'R1')
VARIANTS = CORE + ('M2', 'M2D', 'R2')


def normalized(images):
    repeats = images.shape[1] // 3
    if repeats not in (1, 2):
        raise ValueError('Expected one or two RGB views')
    mean = images.new_tensor(list(RGB_MEAN) * repeats).view(1, -1, 1, 1)
    std = images.new_tensor(list(RGB_STD) * repeats).view(1, -1, 1, 1)
    return (images - mean) / std


def replace_gn8(module):
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            replacement = nn.GroupNorm(8, child.num_features, eps=child.eps)
            with torch.no_grad():
                replacement.weight.copy_(child.weight)
                replacement.bias.copy_(child.bias)
            setattr(module, name, replacement)
            count += 1
        else:
            count += replace_gn8(child)
    return count


class Context:
    def set_context_defaults(self, variant):
        self.variant = variant
        self.identities = None
        self.context_step = -1
        self.capture = False
        self.last_diagnostic = {}
        self.last_captured_batches = []

    def context(self, identities, step=None):
        self.identities = list(identities)
        self.context_step = -1 if step is None else int(step)


class FerretGN(Ferret, Context):
    def __init__(self):
        super().__init__()
        self.normalization_replacements = replace_gn8(self)
        self.set_context_defaults('F1')


class ResidualDetector(NPR, Context):
    def __init__(self, variant):
        super().__init__()
        if frozen.replace_bn(self) != 24:
            raise ValueError('NPR normalization count differs')
        self.set_context_defaults(variant)
        self.median = MaskMedianValues()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(61701)
            if variant in ('M2', 'M2D'):
                self.conv1 = nn.Conv2d(6, 64, 3, stride=2, padding=1, bias=False)
                nn.init.kaiming_normal_(self.conv1.weight, mode='fan_out', nonlinearity='relu')
            if variant.startswith('R'):
                del self.fc1
                self.response_head = nn.Sequential(nn.Linear(1024, 128), nn.ReLU(), nn.Linear(128, 1))

    @staticmethod
    def npr_residual(images):
        reference = images[:, :, 0::2, 0::2].repeat_interleave(2, -2).repeat_interleave(2, -1)
        return images - reference

    def features(self, residual):
        features = self.maxpool(self.relu(self.bn1(self.conv1(residual * 2.0 / 3.0))))
        return self.layer2(self.layer1(features))

    def permuted(self, features):
        batch, channels, height, width = features.shape
        blocks = features.reshape(batch, channels, 4, height // 4, 4, width // 4)
        blocks = blocks.permute(0, 2, 4, 1, 3, 5).reshape(batch, 16, channels, height // 4, width // 4)
        orders = []
        for identity in self.identities:
            digest = hashlib.sha256(f'17|{identity}|{self.context_step}|response-blocks'.encode()).digest()
            random = np.random.default_rng(int.from_bytes(digest[:8], 'little'))
            order = random.permutation(16)
            while bool(np.any(order == np.arange(16))):
                order = random.permutation(16)
            orders.append(order)
        order = torch.as_tensor(np.stack(orders), device=features.device)
        selected = blocks[torch.arange(batch, device=features.device)[:, None], order]
        return selected.reshape(batch, 4, 4, channels, height // 4, width // 4).permute(0, 3, 1, 4, 2, 5).reshape_as(features)

    def response_representation(self, first, second):
        if self.variant == 'R0':
            return torch.cat((first.mean((-1, -2)), second.mean((-1, -2))), dim=1)
        compared = self.permuted(second) if self.variant == 'R2' else second
        mean = (first + compared) / 2
        change = (compared - first).abs()
        if self.capture:
            self.last_diagnostic = {'spatial_change_mean': change.detach().mean((-1, -2)).cpu().tolist()}
        return torch.cat((mean.mean((-1, -2)), change.mean((-1, -2))), dim=1)

    def forward(self, images):
        if self.variant.startswith('R'):
            if images.shape[1] != 6:
                raise ValueError('Paired response detector requires six input channels')
            first = self.features(self.npr_residual(images[:, :3]))
            second = self.features(self.npr_residual(images[:, 3:]))
            return self.response_head(self.response_representation(first, second))
        if self.variant == 'M1':
            residual = images - self.median(images)
        elif self.variant in ('M2', 'M2D'):
            first = self.npr_residual(images)
            second = images - self.median(images) if self.variant == 'M2' else first
            residual = torch.cat((first, second), dim=1)
        else:
            raise ValueError(self.variant)
        return self.fc1(self.avgpool(self.features(residual)).flatten(1))


def model_for(variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    return FerretGN() if variant == 'F1' else ResidualDetector(variant)

import hashlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from training_pool_v7 import Baseline
from exploration_v6_models import normalized


class CrossScale(Baseline):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(101701)
            self.projection = nn.Conv2d(512, 64, 1, bias=False)
            self.relation = nn.Sequential(nn.Conv2d(192, 64, 1), nn.GroupNorm(8, 64), nn.GELU(),
                                          nn.ReflectionPad2d(1), nn.Conv2d(64, 64, 3), nn.GroupNorm(8, 64),
                                          nn.GELU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 1))
            nn.init.zeros_(self.relation[-1].weight)
            nn.init.zeros_(self.relation[-1].bias)
        self.last_components = None

    def encode(self, images):
        features = self.conv1(self.residual(images) * (2 / 3))
        return self.layer2(self.layer1(self.maxpool(self.relu(self.bn1(features)))))

    def permutation(self, identities, step, device):
        orders = []
        for identity in identities:
            key = hashlib.sha256(f'17|{identity}|{step}|V10-cross-scale'.encode()).digest()
            random = np.random.default_rng(int.from_bytes(key[:8], 'little'))
            while True:
                order = random.permutation(16)
                if bool((order != np.arange(16)).all()):
                    orders.append(order)
                    break
        return torch.as_tensor(np.stack(orders), device=device)

    @staticmethod
    def rearrange(features, orders):
        batch, channels, height, width = features.shape
        blocks = features.reshape(batch, channels, 4, height // 4, 4, width // 4)
        blocks = blocks.permute(0, 2, 4, 1, 3, 5).reshape(batch, 16, channels, height // 4, width // 4)
        selected = blocks[torch.arange(batch, device=features.device)[:, None], orders]
        return selected.reshape(batch, 4, 4, channels, height // 4, width // 4).permute(0, 3, 1, 4, 2, 5).reshape_as(features)

    def forward(self, images, raw_images=None):
        if raw_images is None or self.identities is None or len(self.identities) != len(images):
            raise ValueError('Cross-scale inference requires original pixels and explicit owner IDs')
        high = self.encode(images)
        low = self.encode(normalized(functional.avg_pool2d(raw_images, 2, 2)))
        first = functional.normalize(self.projection(functional.avg_pool2d(high, 2, 2)), dim=1, eps=1e-6)
        second = functional.normalize(self.projection(low), dim=1, eps=1e-6)
        if first.shape != second.shape or first.shape[-2:] != (32, 32):
            raise ValueError('Cross-scale feature geometry differs from64x32x32')
        if self.variant == 'X0':
            first = first.mean((-1, -2), keepdim=True).expand_as(first)
            second = second.mean((-1, -2), keepdim=True).expand_as(second)
        elif self.variant in ('X2', 'X3'):
            orders = self.permutation(self.identities, self.context_step, images.device)
            second = self.rearrange(second, orders)
            if self.variant == 'X3':
                first = self.rearrange(first, orders)
        representation = torch.cat(((first + second) / 2, (first - second).abs(), first * second), 1)
        base = self.fc1(self.avgpool(high).flatten(1))
        relation = self.relation(representation)
        if self.capture:
            self.last_components = {'base': base.detach().float().cpu(), 'relation': relation.detach().float().cpu()}
        return base + relation


def model_for(variant):
    result = CrossScale(variant) if variant.startswith('X') else Baseline()
    result.variant = variant
    return result

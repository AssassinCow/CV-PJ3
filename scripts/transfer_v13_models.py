import hashlib
import math

import torch
from torch import nn
from torch.nn import functional

from exploration_v11_models import EvidenceDetector, EvidenceHead
from training_pool_v7 import Baseline


def rms_normalized(images):
    return images / (images.square().mean((-2, -1), keepdim=True) + 1e-6).sqrt()


def highpass_kernels():
    kernels = torch.zeros(3, 1, 5, 5)
    kernels[0, 0, 1:4, 1:4] = torch.tensor([[-1., 2., -1.], [2., -4., 2.], [-1., 2., -1.]]) / 4
    kernels[1, 0] = torch.tensor([[-1., 2., -2., 2., -1.], [2., -6., 8., -6., 2.],
                                 [-2., 8., -12., 8., -2.], [2., -6., 8., -6., 2.],
                                 [-1., 2., -2., 2., -1.]]) / 12
    kernels[2, 0, 1:4, 1:4] = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]]) / 4
    return kernels


class Supplement(Baseline):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.register_buffer('highpass', highpass_kernels())
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(131701)
            self.supplement = nn.Sequential(
                nn.Conv2d(9, 16, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, 16), nn.ReLU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, 32), nn.ReLU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, 64), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1))
            self.supplement_classifier = nn.Linear(64, 1, bias=False)
            nn.init.uniform_(self.supplement_classifier.weight, -1 / math.sqrt(576), 1 / math.sqrt(576))
        self.intervention = None
        self.last_components = None

    def supplement_input(self, raw_images):
        with torch.autocast(device_type=raw_images.device.type, enabled=False):
            if self.variant == 'N1':
                values = self.residual(raw_images.float()).repeat(1, 3, 1, 1)
            else:
                values = torch.cat([functional.conv2d(functional.pad(raw_images.float(), (2, 2, 2, 2), mode='reflect'),
                                                       kernel[None].repeat(3, 1, 1, 1), groups=3)
                                    for kernel in self.highpass], dim=1)
            return rms_normalized(values)

    def forward(self, images, raw_images=None):
        if raw_images is None or images.shape != raw_images.shape:
            raise ValueError('Supplement requires identical raw and normalized geometry')
        features = self.conv1(self.residual(images) * (2 / 3))
        features = self.layer2(self.layer1(self.maxpool(self.relu(self.bn1(features)))))
        base = self.fc1(self.avgpool(features).flatten(1))
        values = self.supplement(self.supplement_input(raw_images)).flatten(1)
        correction = self.supplement_classifier(values)
        if self.intervention == 'off':
            correction = torch.zeros_like(correction)
        if self.capture:
            self.last_components = {'base': base.detach().float().cpu(), 'correction': correction.detach().float().cpu()}
        return base + correction


class FineEvidenceHead(EvidenceHead):
    def __init__(self):
        super().__init__('P1')

    def tokens(self, features):
        return self.norm(self.projection(features.flatten(2).transpose(1, 2)))

    def aggregate(self, tokens, capture=False):
        values = tokens + self.local(tokens)
        attention = (torch.einsum('qd,bnd->bqn', self.queries, tokens) / math.sqrt(128)).float().softmax(-1)
        if self.intervention in ('drop_top', 'drop_random'):
            importance = attention.mean(1)
            count = math.ceil(tokens.shape[1] * .1)
            if self.intervention == 'drop_top':
                indices = importance.topk(count, dim=-1).indices
            else:
                if self.identities is None or len(self.identities) != len(tokens):
                    raise ValueError('Random feature deletion requires original IDs')
                orders = []
                for identity in self.identities:
                    seed = int.from_bytes(hashlib.sha256(('V13-drop|' + identity).encode()).digest()[:8], 'little')
                    generator = torch.Generator(device='cpu').manual_seed(seed)
                    orders.append(torch.randperm(tokens.shape[1], generator=generator)[:count])
                indices = torch.stack(orders).to(tokens.device)
            mask = torch.ones_like(importance).scatter_(1, indices, 0)
            attention = attention * mask[:, None]
            attention = attention / attention.sum(-1, keepdim=True).clamp_min(1e-12)
        query_features = attention.to(values.dtype) @ values
        if capture:
            self.last_attention = attention.detach().float().cpu()
            self.last_query_features = query_features.detach().float().cpu()
        return query_features.mean(1)


class FineEvidenceDetector(EvidenceDetector):
    def __init__(self):
        super().__init__('P1')
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(111701)
            self.evidence = FineEvidenceHead()
        self.variant = 'A1'


def model_for(variant):
    if variant in ('N1', 'S1'):
        return Supplement(variant)
    if variant == 'A1':
        return FineEvidenceDetector()
    model = Baseline()
    model.variant = variant
    return model

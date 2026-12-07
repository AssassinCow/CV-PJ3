import hashlib
import math

import torch
from torch import nn
from torch.nn import functional

from training_pool_v7 import Baseline


class EvidenceHead(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.projection = nn.Linear(512, 128)
        self.norm = nn.LayerNorm(128)
        if variant == 'P2':
            self.attention_norm = nn.LayerNorm(128)
            self.qkv = nn.Linear(128, 384)
            self.output_projection = nn.Linear(128, 128)
            self.local_norm = nn.LayerNorm(128)
            self.local = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 128))
        else:
            self.local = nn.Sequential(nn.Linear(128, 512), nn.GELU(), nn.Linear(512, 128))
            if variant in ('P1', 'P3'):
                self.queries = nn.Parameter(torch.empty(4 if variant == 'P3' else 1, 128))
                nn.init.normal_(self.queries, std=.02)
        self.classifier = nn.Linear(128, 1)
        nn.init.zeros_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)
        self.intervention = None
        self.identities = None
        self.last_attention = None
        self.last_query_features = None

    def tokens(self, features):
        values = functional.adaptive_avg_pool2d(features, (16, 16)).flatten(2).transpose(1, 2)
        return self.norm(self.projection(values))

    def aggregate(self, tokens, capture=False):
        if self.variant == 'P2':
            batch, positions, dimensions = tokens.shape
            packed = self.qkv(self.attention_norm(tokens)).reshape(batch, positions, 3, 4, 32)
            query, key, value = packed.permute(2, 0, 3, 1, 4).unbind(0)
            scores = (query @ key.transpose(-1, -2)) / math.sqrt(32)
            weights = scores.float().softmax(-1).to(value.dtype)
            mixed = (weights @ value).transpose(1, 2).reshape(batch, positions, dimensions)
            if self.intervention == 'interaction_off':
                mixed = value.transpose(1, 2).reshape(batch, positions, dimensions)
            values = tokens + self.output_projection(mixed)
            values = values + self.local(self.local_norm(values))
            pooled = values.mean(1)
            attention = None
            query_features = pooled[:, None]
        else:
            values = tokens + self.local(tokens)
            if self.variant == 'P0':
                pooled = values.mean(1)
                attention = tokens.new_full((len(tokens), 1, tokens.shape[1]), 1 / tokens.shape[1])
                query_features = pooled[:, None]
            else:
                scores = torch.einsum('qd,bnd->bqn', self.queries, tokens) / math.sqrt(128)
                attention = scores.float().softmax(-1)
                if self.intervention in ('drop_top', 'drop_random'):
                    importance = attention.mean(1)
                    count = 26
                    if self.intervention == 'drop_top':
                        indices = importance.topk(count, dim=-1).indices
                    else:
                        if self.identities is None or len(self.identities) != len(tokens):
                            raise ValueError('Random-token intervention requires original IDs')
                        orders = []
                        for identity in self.identities:
                            seed = int.from_bytes(hashlib.sha256(('V11-drop|' + identity).encode()).digest()[:8], 'little')
                            generator = torch.Generator(device='cpu').manual_seed(seed)
                            orders.append(torch.randperm(tokens.shape[1], generator=generator)[:count])
                        indices = torch.stack(orders).to(tokens.device)
                    mask = torch.ones_like(importance).scatter_(1, indices, 0)
                    attention = attention * mask[:, None]
                    attention = attention / attention.sum(-1, keepdim=True).clamp_min(1e-12)
                query_features = attention.to(values.dtype) @ values
                if self.intervention is not None and self.intervention.startswith('drop_query_'):
                    excluded = int(self.intervention.rsplit('_', 1)[1])
                    chosen = [index for index in range(query_features.shape[1]) if index != excluded]
                    pooled = query_features[:, chosen].mean(1)
                else:
                    pooled = query_features.mean(1)
        if capture:
            self.last_attention = attention.detach().float().cpu() if attention is not None else None
            self.last_query_features = query_features.detach().float().cpu()
        return pooled

    def forward(self, features, capture=False):
        return self.classifier(self.aggregate(self.tokens(features), capture))


class EvidenceDetector(Baseline):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(111701)
            self.evidence = EvidenceHead(variant)
        self.last_components = None

    def forward(self, images):
        features = self.conv1(self.residual(images) * (2 / 3))
        features = self.layer2(self.layer1(self.maxpool(self.relu(self.bn1(features)))))
        base = self.fc1(self.avgpool(features).flatten(1))
        self.evidence.identities = self.identities
        correction = self.evidence(features, self.capture)
        if self.capture:
            self.last_components = {'base': base.detach().float().cpu(), 'correction': correction.detach().float().cpu()}
        return base + correction


def model_for(variant):
    return EvidenceDetector(variant)

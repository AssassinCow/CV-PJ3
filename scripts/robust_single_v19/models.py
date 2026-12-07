import copy

import torch
from torch import nn
from torch.nn import functional

from architecture_methods_models_v1 import Ferret
from history_v17.common import NearestReconstruction
from representation_v18.models import covariance_root


class BranchBatchNorm(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.native = copy.deepcopy(original)
        self.encoded = copy.deepcopy(original)
        self.branch = 'native'

    def forward(self, values):
        return getattr(self, self.branch)(values)


def convert_batch_norm(module):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            setattr(module, name, BranchBatchNorm(child))
        else:
            convert_batch_norm(child)


class Detector(Ferret):
    def __init__(self, config):
        super().__init__(dim=32)
        self.config = config
        self.pooling = config['pooling']
        self.auxiliary = config['normalization'] == 'auxiliary'
        if config['operator'] == 'nearest':
            self.lpd = NearestReconstruction()
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.momentum = config['BN_momentum']
        if self.pooling != 'original':
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(18000 + config['seed'])
                self.projection = nn.Conv2d(128, 32, 1, bias=False)
                if self.pooling == 'gap32':
                    self.logit = nn.Sequential(nn.Dropout(.2), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
                else:
                    dimensions = {'cov32_ns5': 528, 'mean_std32': 64, 'mean_cov32_ns5': 560}[self.pooling]
                    self.logit = nn.Sequential(nn.Dropout(.2), nn.Linear(dimensions, 1))
            self.register_buffer('triangle', torch.triu_indices(32, 32), persistent=False)
        if self.auxiliary:
            convert_batch_norm(self)

    def set_branch(self, branch):
        if self.auxiliary:
            if branch not in ('native', 'encoded'):
                raise ValueError('Unknown normalization branch')
            for module in self.modules():
                if isinstance(module, BranchBatchNorm):
                    module.branch = branch

    def feature_map(self, images, branch='native'):
        self.set_branch(branch)
        residual = images - self.lpd(images)
        return self.feature(self.cbr2(self.cbr1(residual)))

    def describe(self, images, branch='native'):
        features = self.feature_map(images, branch)
        pooled = self.avg_pool(features).flatten(1)
        output = {'alignment': pooled.clone() if self.pooling == 'original' else pooled}
        if self.pooling == 'original':
            representation = pooled
        else:
            projected = self.projection(features)
            with torch.autocast(features.device.type, enabled=False):
                values = projected.float().flatten(2)
                mean = values.mean(2)
                centered = values - mean[:, :, None]
                variance = centered.square().sum(2) / (values.shape[2] - 1)
                standard = (variance.clamp_min(0) + 1e-6).sqrt()
                output.update(mean=mean, std=standard)
                if self.pooling in ('cov32_ns5', 'mean_cov32_ns5'):
                    covariance = covariance_root(projected)
                    packed = covariance[:, self.triangle[0], self.triangle[1]]
                    multipliers = torch.where(self.triangle[0] == self.triangle[1], 1., 2. ** .5)
                    output['cov'] = packed * multipliers
                if self.pooling == 'gap32':
                    representation = projected.mean((-2, -1))
                elif self.pooling == 'cov32_ns5':
                    representation = output['cov']
                elif self.pooling == 'mean_std32':
                    representation = torch.cat((mean, standard), 1)
                else:
                    representation = torch.cat((mean, output['cov']), 1)
        output['representation'] = representation
        output['logits'] = self.logit(representation).flatten()
        return output

    def forward(self, images, branch='native'):
        return self.describe(images, branch)['logits']


def alignment_loss(native, encoded, kind='asymmetric', space='gap128'):
    fields = ('alignment',) if space == 'gap128' else ('mean', 'cov' if 'cov' in native else 'std')
    terms = []
    for field in fields:
        anchor = native[field].float()
        if kind == 'shuffled':
            anchor = anchor.roll(2, 0)
        if kind != 'symmetric':
            anchor = anchor.detach()
        source = functional.normalize(encoded[field].float(), dim=1, eps=1e-6)
        target = functional.normalize(anchor, dim=1, eps=1e-6)
        terms.append(1 - (source * target).sum(1))
    return torch.stack(terms).mean(0)


class DualDetector(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.auxiliary = False
        branch_config = {**config, 'operator': 'median', 'pooling': 'original', 'normalization': 'shared'}
        self.first = Detector(branch_config)
        self.second = Detector(branch_config)
        del self.first.logit
        del self.second.logit
        if config.get('dual_operator') == 'nearest':
            self.first.lpd = NearestReconstruction()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19100 + config['seed'])
            self.logit = nn.Sequential(nn.Dropout(.2), nn.Linear(256, 1))
            if config.get('dynamic_gate', False):
                self.gate = nn.Sequential(nn.Linear(256, 16), nn.ReLU(), nn.Linear(16, 1))
                nn.init.zeros_(self.gate[-1].weight)
                nn.init.zeros_(self.gate[-1].bias)

    def describe(self, images, branch='native'):
        first = self.first.avg_pool(self.first.feature_map(images)).flatten(1)
        second = self.second.avg_pool(self.second.feature_map(images)).flatten(1)
        joined = torch.cat((first, second), 1)
        if hasattr(self, 'gate'):
            weight = self.gate(joined).sigmoid()
            joined = torch.cat((2 * weight * first, 2 * (1 - weight) * second), 1)
        return {'alignment': joined, 'representation': joined, 'logits': self.logit(joined).flatten()}

    def forward(self, images, branch='native'):
        return self.describe(images, branch)['logits']


def model_for(config):
    return DualDetector(config) if config.get('architecture') == 'dual' else Detector(config)

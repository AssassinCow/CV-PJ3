import torch
from torch import nn
from torch.nn import functional

from architecture_methods_models_v1 import Ferret
from history_v17.common import NearestReconstruction


class Median8(nn.Module):
    def forward(self, images):
        outputs = []
        for selected in images.split(2):
            patches = functional.unfold(functional.pad(selected, (1, 1, 1, 1)), 3)
            patches = patches.reshape(len(selected), 3, 9, -1)
            neighbors = torch.cat((patches[:, :, :4], patches[:, :, 5:]), 2).sort(dim=2).values
            outputs.append(((neighbors[:, :, 3] + neighbors[:, :, 4]) * .5).reshape_as(selected))
        return torch.cat(outputs)


class PredictionReference(nn.Module):
    def __init__(self, learnable):
        super().__init__()
        self.neighbors = nn.Parameter(torch.zeros(3, 8), requires_grad=learnable)

    def forward(self, images):
        surrounding = self.neighbors - self.neighbors.mean(1, keepdim=True) + 1 / 8
        weights = torch.cat((surrounding[:, :4], surrounding.new_full((3, 1), -1), surrounding[:, 4:]), 1)
        residual = functional.conv2d(functional.pad(images, (1, 1, 1, 1)), weights.reshape(3, 1, 3, 3), groups=3)
        return images - residual


def covariance_root(features):
    with torch.autocast(features.device.type, enabled=False):
        values = features.float().flatten(2)
        values = values - values.mean(2, keepdim=True)
        covariance = values @ values.transpose(1, 2) / (values.shape[2] - 1)
        covariance = (covariance + covariance.transpose(1, 2)) * .5
        identity = torch.eye(values.shape[1], device=values.device).expand(len(values), -1, -1)
        trace = covariance.diagonal(dim1=1, dim2=2).sum(1)
        covariance = covariance + (1e-4 * trace / values.shape[1])[:, None, None] * identity
        scale = covariance.diagonal(dim1=1, dim2=2).sum(1).clamp_min(1e-12)
        current, inverse = covariance / scale[:, None, None], identity
        for iteration in range(5):
            update = (3 * identity - inverse @ current) * .5
            current, inverse = current @ update, update @ inverse
        result = scale.sqrt()[:, None, None] * current
        return (result + result.transpose(1, 2)) * .5


class StatisticalFerret(Ferret):
    def __init__(self, operator='median', pooling='original', initialization_seed=17):
        super().__init__(dim=32)
        self.pooling = pooling
        if operator == 'nearest':
            self.lpd = NearestReconstruction()
        elif operator == 'median8':
            self.lpd = Median8()
        elif operator in ('fixed_predictor', 'learned_predictor'):
            self.lpd = PredictionReference(operator == 'learned_predictor')
        if pooling != 'original':
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(18000 + initialization_seed)
                self.projection = nn.Conv2d(128, 32, 1, bias=False)
                if pooling == 'gap32':
                    self.logit = nn.Sequential(nn.Dropout(.2), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
                else:
                    self.logit = nn.Sequential(nn.Dropout(.2), nn.Linear(528, 1))
            self.register_buffer('triangle', torch.triu_indices(32, 32), persistent=False)

    def forward(self, images):
        residual = images - self.lpd(images)
        features = self.feature(self.cbr2(self.cbr1(residual)))
        if self.pooling == 'original':
            representation = self.avg_pool(features).flatten(1)
        elif self.pooling == 'gap32':
            representation = self.projection(features).mean((-2, -1))
        else:
            covariance = covariance_root(self.projection(features))
            representation = covariance[:, self.triangle[0], self.triangle[1]]
            multipliers = torch.where(self.triangle[0] == self.triangle[1], 1., 2. ** .5)
            representation = representation * multipliers
        return self.logit(representation)

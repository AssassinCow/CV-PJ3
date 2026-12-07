import torch
from torch import nn
from torch.nn import functional

from architecture_methods_models_v1 import Ferret
from exploration_v6_models import Context, replace_gn8
from training_pool_v7 import Baseline


class NormHead:
    def initialize_norm(self, mode):
        self.norm_mode = mode
        self.register_buffer('feature_radius', torch.tensor(1.0))
        self.register_buffer('weight_radius', torch.tensor(1.0))
        self.probe_features = None
        self.collect_features = False

    def classify(self, features, head, dropout=None):
        if self.collect_features:
            self.probe_features = features.detach().float().cpu()
        if self.norm_mode != 'linear':
            features = self.feature_radius * functional.normalize(features, dim=1, eps=1e-6)
        if dropout is not None:
            features = dropout(features)
        if self.norm_mode == 'angle':
            weights = self.weight_radius * functional.normalize(head.weight, dim=1, eps=1e-6)
            return functional.linear(features, weights, head.bias)
        return head(features)


class NormNPR(Baseline, NormHead):
    def __init__(self, mode):
        super().__init__()
        self.family = 'npr'
        self.initialize_norm(mode)

    def forward(self, images, reference=None):
        features = self.conv1(self.residual(images, reference) * 2.0 / 3.0)
        features = self.maxpool(self.relu(self.bn1(features)))
        features = self.avgpool(self.layer2(self.layer1(features))).flatten(1)
        return self.classify(features, self.fc1)


class NormFerret(Ferret, Context, NormHead):
    def __init__(self, group_norm=False, mode='linear'):
        super().__init__()
        self.family = 'ferret'
        self.set_context_defaults('FRB68' if not group_norm else 'FGN')
        if group_norm:
            self.normalization_replacements = replace_gn8(self)
        self.initialize_norm(mode)

    def forward(self, images):
        residual = images - self.lpd(images)
        features = self.feature(self.cbr2(self.cbr1(residual)))
        features = self.avg_pool(features).flatten(1)
        return self.classify(features, self.logit[1], self.logit[0])


def model_for(variant):
    if variant == 'FRB68':
        result = NormFerret()
    elif variant in ('FN68', 'AN68'):
        result = NormNPR('feature' if variant == 'FN68' else 'angle')
    elif variant in ('FGN_FN', 'FGN_AN'):
        result = NormFerret(True, 'feature' if variant == 'FGN_FN' else 'angle')
    else:
        raise ValueError(variant)
    result.variant = variant
    return result


def final_head(model):
    return model.logit[1] if model.family == 'ferret' else model.fc1

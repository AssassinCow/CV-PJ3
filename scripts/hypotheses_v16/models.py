import torch
from torch import nn
from torch.nn import functional

from architecture_methods_models_v1 import Ferret
from training_pool_v7 import Baseline
from hypotheses_v16 import common as shared


class ModifiedNPR(Baseline):
    def __init__(self, variant):
        super().__init__()
        self.v16_recipe = shared.recipe(variant)
        self.last_similarity = None
        if self.v16_recipe.startswith('G'):
            del self.fc1
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(16017)
                self.real_center = nn.Parameter(torch.randn(512) / 512 ** .5)

    def features(self, images):
        features = self.relu(self.bn1(self.conv1(self.residual(images) * (2 / 3))))
        if self.v16_recipe == 'N_D1':
            features = self.maxpool(self.layer1[0](features))
            for block in self.layer1[1:]:
                features = block(features)
        else:
            features = self.layer1(self.maxpool(features))
        return self.layer2(features)

    def embedding(self, images):
        return self.avgpool(self.features(images)).flatten(1)

    def forward(self, images):
        features = self.embedding(images)
        if not self.v16_recipe.startswith('G'):
            return self.fc1(features)
        with torch.autocast(images.device.type, enabled=False):
            normalized = functional.normalize(features.float(), dim=1, eps=1e-6)
            direction = functional.normalize(self.real_center.float(), dim=0, eps=1e-6)
            self.last_similarity = normalized @ direction
            return (8 * (.3 - self.last_similarity))[:, None]


def model_for(variant, unused=None):
    name = shared.recipe(variant)
    if name in ('F_S', 'F_B'):
        return Ferret(dim=32 if name == 'F_S' else 96)
    return ModifiedNPR(variant)


def margin_loss(similarity, labels, real_margin=.5, AI_margin=.1, alpha=8):
    return ((1 - labels) * functional.softplus(alpha * (real_margin - similarity))
            + labels * functional.softplus(alpha * (similarity - AI_margin)))

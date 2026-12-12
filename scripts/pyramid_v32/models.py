import math

import torch
from torch import nn
from torch.nn import functional as F

from scripts.architecture_methods_models_v1 import Ferret


class EvidencePool(nn.Module):
    def __init__(self, channels, uniform):
        super().__init__()
        self.value = nn.Conv2d(channels, 64, 1)
        self.gate = nn.Conv2d(channels, 64, 1)
        self.score = nn.Conv2d(64, 1, 1, bias=False)
        self.beta = nn.Parameter(torch.tensor(math.log(.15 / .85)))
        if uniform:
            nn.init.zeros_(self.score.weight)
        else:
            nn.init.normal_(self.score.weight, std=.02)

    def forward(self, features, mode, generator, diagnostics):
        with torch.autocast(features.device.type, enabled=False):
            values = features.float()
            gap = F.adaptive_avg_pool2d(values, 1).flatten(1)
        if mode == "uniform":
            return gap, None

        scores = self.score(self.value(features).tanh() * self.gate(features).sigmoid())
        with torch.autocast(features.device.type, enabled=False):
            scores = scores.float().flatten(1).tanh()
            weights = scores.softmax(dim=1)
            if mode == "shuffle":
                permutations = torch.rand(weights.shape, device=weights.device, generator=generator).argsort(dim=1)
                weights = weights.gather(1, permutations)
            count = weights.shape[1]
            centered = weights - 1 / count
            shift = torch.bmm(values.flatten(2), centered.unsqueeze(-1)).squeeze(-1)
            gamma = self.beta.sigmoid()
            pooled = gap + gamma * shift
            if not diagnostics:
                return pooled, None
            entropy = -(weights * weights.log()).sum(dim=1) / math.log(count)
            relative = shift.norm(dim=1) / gap.norm(dim=1).clamp_min(1e-8)
            span = scores.amax(dim=1) - scores.amin(dim=1)
            return pooled, (gamma.expand_as(entropy), entropy, relative, span)


class PyramidFerret(Ferret):
    def __init__(self):
        super().__init__(dim=32)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(32017)
            self.deep_pool = EvidencePool(128, uniform=True)
            self.shallow_pool = EvidencePool(64, uniform=False)
            self.shallow_head = nn.Sequential(
                nn.Linear(64, 128), nn.ReLU(), nn.Dropout(.2), nn.Linear(128, 1, bias=False),
            )
            nn.init.zeros_(self.shallow_head[-1].weight)

    def evidence(self, images, mode="learned", generator=None, diagnostics=False):
        with torch.autocast(images.device.type, enabled=False):
            images = images.float()
            residual = images - self.lpd(images)
        shallow = self.feature[0](self.cbr2(self.cbr1(residual)))
        deep = self.feature[2](self.feature[1](shallow))
        pool_mode = "learned" if mode == "deep_only" else mode
        deep_values, deep_stats = self.deep_pool(deep, pool_mode, generator, diagnostics)
        deep_logit = self.logit(deep_values).float()
        if mode == "deep_only":
            return deep_logit, torch.zeros_like(deep_logit), deep_stats, None
        shallow_values, shallow_stats = self.shallow_pool(shallow, pool_mode, generator, diagnostics)
        return deep_logit, self.shallow_head(shallow_values).float(), deep_stats, shallow_stats

    def forward(self, images):
        deep, shallow, _, _ = self.evidence(images)
        return deep + shallow


def check_initialization(original, model, inputs):
    assert sum(parameter.numel() for parameter in model.parameters()) == 159699
    norms = sum(isinstance(layer, nn.BatchNorm2d) for layer in original.modules())
    assert sum(isinstance(layer, nn.BatchNorm2d) for layer in model.modules()) == norms
    assert all(torch.equal(value, model.state_dict()[name]) for name, value in original.state_dict().items())
    with torch.inference_mode():
        original.eval()
        model.eval()
        expected = original(inputs)
        output = model(inputs)
        torch.testing.assert_close(expected, output, rtol=0, atol=0)
        example = torch.tensor([-1., 1.], device=inputs.device).softmax(0)
        torch.testing.assert_close(example.sum(), torch.ones_like(example[0]))
        torch.testing.assert_close(example[1] / example[0], torch.full_like(example[0], math.exp(2)))
    return {"parameters": 159699, "BN_layers": norms, "initial_FP32_exact": True}

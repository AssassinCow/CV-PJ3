import torch
from torch import nn

from robust_single_v19.models import Detector as ParentDetector

class SplitNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.half = channels // 2
        self.bn = nn.BatchNorm2d(self.half, eps=1e-5, momentum=.1)
        self.gn = nn.GroupNorm(self.half // 8, self.half, eps=1e-5)

    def forward(self, values):
        return torch.cat((self.bn(values[:, :self.half]), self.gn(values[:, self.half:])), 1)

def convert(module, kind):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            setattr(module, name, SplitNorm(child.num_features) if kind == 'split' else nn.GroupNorm(child.num_features // 8, child.num_features, eps=1e-5))
        else:
            convert(child, kind)

class Detector(ParentDetector):
    def __init__(self, config):
        super().__init__(config)
        if config['normalization'] in ('group', 'split'):
            convert(self, config['normalization'])
        self.energy_relative = config.get('energy_relative', False)
        if config.get('energy', False):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(21000 + config['seed'])
                self.energy_head = nn.Sequential(nn.Linear(3, 8), nn.SiLU(), nn.Linear(8, 1))
                nn.init.zeros_(self.energy_head[-1].weight)
                nn.init.zeros_(self.energy_head[-1].bias)

    def describe(self, images, branch='native'):
        residual = images - self.lpd(images)
        features = self.feature(self.cbr2(self.cbr1(residual)))
        pooled = self.avg_pool(features).flatten(1)
        result = {'alignment': pooled.clone(), 'representation': pooled}
        base = self.logit(pooled).flatten().float()
        result['gn_logit'] = base
        if hasattr(self, 'energy_head'):
            with torch.autocast(images.device.type, enabled=False):
                energy = .5 * (residual.float().square().mean((-2, -1)) + 1e-12).log()
                if self.energy_relative:
                    energy = energy - energy.mean(1, keepdim=True)
                hidden = self.energy_head[0](energy)
                activation = self.energy_head[1](hidden)
                delta = self.energy_head[2](activation).flatten()
            result.update(energy=energy, energy_pre=hidden, energy_hidden=activation, energy_logit=delta)
            base = base + delta
        result['logits'] = base
        return result

def model_for(config):
    return Detector(config)

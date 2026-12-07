from pathlib import Path

import torch
from torch import nn
from torch.nn import functional

from domain_v15 import common
from pyramid_v14.models import pyramid
from training_pool_v7 import Baseline


class DirectExpert(Baseline):
    def __init__(self, variant, scales=None):
        super().__init__()
        self.v15_raw_input = True
        self.v15_recipe = common.recipe(variant)
        if self.v15_recipe == 'E1':
            previous = self.fc1
            self.fc1 = nn.Linear(1024, 1)
            with torch.no_grad():
                self.fc1.weight.zero_()
                self.fc1.weight[:, :512].copy_(previous.weight)
                self.fc1.bias.copy_(previous.bias)
        if self.v15_recipe == 'E2':
            self.register_buffer('band_scales', torch.tensor(scales or [1., 1., 1.], dtype=torch.float32))

    def mid_frequency(self, images):
        with torch.autocast(images.device.type, enabled=False):
            luminance = (images.float() * images.new_tensor([.299, .587, .114]).view(1, 3, 1, 1)).sum(1, keepdim=True)
            bands, unused = pyramid(luminance.expand(-1, 3, -1, -1))
            return torch.cat([functional.interpolate(value[:, :1], size=(512, 512), mode='bilinear', align_corners=False)
                              / self.band_scales[index] for index, value in enumerate(bands[1:])], 1)

    def forward(self, images):
        inputs = self.mid_frequency(images) if self.v15_recipe == 'E2' else common.base.normalized(images.float())
        features = self.maxpool(self.relu(self.bn1(self.conv1(inputs * (2 / 3)))))
        features = self.layer2(self.layer1(features))
        with torch.autocast(images.device.type, enabled=False):
            values = features.float()
            mean = values.mean((-2, -1))
            if self.v15_recipe == 'E1':
                values = torch.cat((mean, (values.var((-2, -1), unbiased=False) + 1e-6).sqrt()), 1)
            else:
                values = mean
        return self.fc1(values)


def model_for(variant, scales=None):
    if common.recipe(variant).startswith('E'):
        return DirectExpert(variant, scales)
    return Baseline()


def historical_asset(name):
    from evidence_v9_existing import location
    if name in ('B0', 'FR18'):
        from architecture_methods_models_v1 import Ferret
        return (Baseline() if name == 'B0' else Ferret()), location(name, 'checkpoint')
    if name.startswith('V14_'):
        from pyramid_v14.models import model_for as previous
        variant, block = name[4:].rsplit('_', 1)
        return previous(variant), common.base.run_path(variant) / f'checkpoints/raw/block{int(block):03d}.pt'
    if name.startswith('V13_'):
        from transfer_v13_models import model_for as previous
        variant, block = name[4:].rsplit('_', 1)
        return previous(variant), common.ROOT / f'runs/V13_{variant}_s17/checkpoints/raw/epoch{int(block):03d}.pt'
    if name == 'F1':
        from exploration_v6_models import FerretGN
        return FerretGN(), common.ROOT / 'runs/P68_F1_s17/checkpoints/raw/epoch038.pt'
    if name == 'FRB26':
        from mechanism_v8_models import model_for as previous
        return previous('FRB68'), location(name, 'checkpoint')
    if name.startswith('W0_'):
        from methods_v5_models import MethodDetector
        return MethodDetector('W0'), common.ROOT / f'runs/MV5_W0_s17/checkpoints/raw/epoch{int(name[3:]):03d}.pt'
    raise ValueError(name)


def load_historical(name):
    model, path = historical_asset(name)
    common.require(path.exists(), 'Missing historical weight: ' + str(path))
    saved = torch.load(path, map_location='cpu', weights_only=False)
    model.load_state_dict(saved['model'], strict=True)
    return model.cuda().eval().requires_grad_(False), path

import torch
from torch import nn
from torch.nn import functional

from training_pool_v7 import Baseline
from pyramid_v14 import common


def chroma(images):
    red, green, blue = images.unbind(1)
    return torch.stack((-.168736 * red - .331264 * green + .5 * blue,
                        .5 * red - .418688 * green - .081312 * blue, torch.zeros_like(red)), 1)


def pyramid(images):
    with torch.autocast(images.device.type, enabled=False):
        images = images.float()
        kernel = images.new_tensor([1, 4, 6, 4, 1]) / 16
        horizontal = kernel.view(1, 1, 1, 5).expand(3, 1, 1, 5)
        vertical = kernel.view(1, 1, 5, 1).expand(3, 1, 5, 1)
        levels = [images]
        for unused in range(4):
            value = functional.conv2d(functional.pad(levels[-1], (2, 2, 0, 0), mode='reflect'), horizontal, groups=3)
            value = functional.conv2d(functional.pad(value, (0, 0, 2, 2), mode='reflect'), vertical, groups=3)
            levels.append(value[..., 0::2, 0::2])
        coarse = [functional.interpolate(levels[index + 1], size=levels[index].shape[-2:], mode='bilinear', align_corners=False)
                  for index in range(4)]
        return [levels[index] - coarse[index] for index in range(4)], coarse


class ResBlock(nn.Module):
    def __init__(self, inputs, outputs, stride=1):
        super().__init__()
        self.main = nn.Sequential(nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False), nn.GroupNorm(8, outputs), nn.ReLU(),
                                  nn.Conv2d(outputs, outputs, 3, 1, 1, bias=False), nn.GroupNorm(8, outputs))
        self.shortcut = (nn.Sequential(nn.Conv2d(inputs, outputs, 1, stride, bias=False), nn.GroupNorm(8, outputs))
                         if inputs != outputs or stride != 1 else nn.Identity())
        self.relu = nn.ReLU()

    def forward(self, images):
        return self.relu(self.main(images) + self.shortcut(images))


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.paths = nn.ModuleList([nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(3, 16, 3), nn.ReLU(),
                                                  nn.ReflectionPad2d(1), nn.Conv2d(16, 16, 3), nn.ReLU(),
                                                  nn.ReflectionPad2d(1), nn.Conv2d(16, 3, 3)) for unused in range(4)])

    def forward(self, coarse):
        return [network(images) for network, images in zip(self.paths, coarse)]


class PyramidDetector(nn.Module):
    def __init__(self, recipe, scales, predictor=None):
        super().__init__()
        self.v14_recipe = recipe
        self.register_buffer('scales', torch.tensor(scales, dtype=torch.float32))
        self.entries = nn.ModuleList([nn.Sequential(nn.Conv2d(3, 32, 3, 2 if index == 0 else 1, 1, bias=False),
                                                    nn.GroupNorm(8, 32), nn.ReLU()) for index in range(4)])
        self.merges = nn.ModuleList([ResBlock(64, 64, 2), ResBlock(96, 128, 2), ResBlock(160, 256, 2)])
        self.tail = ResBlock(256, 256)
        self.classifier = nn.Linear(256, 1)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(module, nn.GroupNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.normal_(self.classifier.weight, 0, .01)
        nn.init.zeros_(self.classifier.bias)
        self.predictor = predictor

    def forward(self, images):
        with torch.autocast(images.device.type, enabled=False):
            detail, coarse = pyramid(chroma(images.float()) if self.v14_recipe == 'C1' else images.float())
            if self.predictor is not None:
                self.predictor.eval()
                with torch.no_grad():
                    correction = self.predictor(coarse)
                detail = [value - predicted for value, predicted in zip(detail, correction)]
            detail = [value / self.scales[index] for index, value in enumerate(detail)]
            if self.v14_recipe == 'P0':
                detail = [detail[0]] + [torch.zeros_like(value) for value in detail[1:]]
        features = self.entries[0](detail[0])
        for index, merge in enumerate(self.merges, 1):
            features = merge(torch.cat((features, self.entries[index](detail[index])), 1))
        return self.classifier(self.tail(features).mean((-2, -1)))


def model_for(variant, use_predictor=True):
    recipe = common.recipe(variant)
    if recipe == 'H1':
        model = Baseline()
        model.v14_recipe = 'H1'
        return model
    scales = common.load(common.STATE / 'scales.json')['scales']
    predictor = None
    model = PyramidDetector(recipe, scales)
    if recipe == 'G1' and use_predictor:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(141701)
            predictor = Predictor()
        payload = torch.load(common.STATE / 'predictor/final.pt', map_location='cpu', weights_only=False)
        predictor.load_state_dict(payload['model'], strict=True)
        model.predictor = predictor.eval().requires_grad_(False)
    return model

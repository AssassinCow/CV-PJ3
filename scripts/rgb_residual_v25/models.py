import torch
from torch import nn
from torchvision.models import resnet18

from architecture_methods_models_v1 import MaskMedianValues
from rgb_residual_v25 import common as c


class RGBMedianResNet(nn.Module):
    def __init__(self, fallback=False):
        super().__init__()
        stride = 2 if fallback else 1
        def branch():
            return nn.Sequential(nn.Conv2d(3, 32, 3, stride, 1, bias=False),
                                 nn.BatchNorm2d(32, momentum=.01), nn.ReLU(inplace=True))
        self.rgb_stem = branch()
        self.residual_stem = branch()
        self.fusion = nn.Sequential(nn.Conv2d(64, 64, 3, 1 if fallback else 2, 1, bias=False),
                                    nn.BatchNorm2d(64, momentum=.01), nn.ReLU(inplace=True))
        source = resnet18(weights=None)
        self.layer1, self.layer2, self.layer3, self.layer4 = source.layer1, source.layer2, source.layer3, source.layer4
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Dropout(.25), nn.Linear(512, 1))
        self.median = MaskMedianValues(chunk_images=2)
        self.register_buffer('input_mean', torch.tensor(c.MEAN).reshape(1, 3, 1, 1))
        self.register_buffer('input_std', torch.tensor(c.STD).reshape(1, 3, 1, 1))
        self.fallback = fallback
        self.capture_stats = False
        self.last_stats = {}
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.momentum = .01
            if isinstance(module, nn.Conv2d) and module in list(self.rgb_stem.modules()) + list(self.residual_stem.modules()) + list(self.fusion.modules()):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, images):
        # All callers supply RGB in [0,1]. Residual extraction is always FP32.
        with torch.autocast(images.device.type, enabled=False):
            normalized = (images.float() - self.input_mean) / self.input_std
            residual = normalized - self.median(normalized)
        rgb = self.rgb_stem(normalized)
        med = self.residual_stem(residual)
        if self.capture_stats:
            with torch.no_grad():
                self.last_stats = {'RGB_input_RMS': float(normalized.square().mean().sqrt()),
                                   'residual_input_RMS': float(residual.square().mean().sqrt()),
                                   'RGB_stem_RMS': float(rgb.float().square().mean().sqrt()),
                                   'residual_stem_RMS': float(med.float().square().mean().sqrt())}
        features = self.fusion(torch.cat((rgb, med), dim=1))
        features = self.layer4(self.layer3(self.layer2(self.layer1(features))))
        return self.head(self.pool(features).flatten(1)).flatten()


def make(fallback=None):
    if fallback is None:
        fallback = c.load(c.STATE / 'checks/preflight.json')['fallback']
    return RGBMedianResNet(fallback=fallback)


def optimizer_for(model):
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        (decay if parameter.ndim > 1 else no_decay).append(parameter)
    return torch.optim.AdamW([{'params': decay, 'weight_decay': .01},
                             {'params': no_decay, 'weight_decay': 0.}], lr=3e-4, betas=(.9, .999))


def d4(images, index):
    images = torch.rot90(images, index % 4, (-2, -1))
    return images.flip(-1) if index >= 4 else images

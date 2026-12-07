import math

import torch
from torch import nn

from training_pool_v7 import Baseline


def phase_image(images):
    with torch.autocast(device_type=images.device.type, enabled=False):
        centered = images.float() - images.float().mean((-2, -1), keepdim=True)
        spectrum = torch.fft.fft2(centered, norm='ortho')
        magnitude = spectrum.abs()
        floor = (1e-6 * magnitude.mean((-2, -1), keepdim=True)).clamp_min(1e-12)
        spectrum = spectrum / torch.maximum(magnitude, floor)
        spectrum = spectrum.clone()
        spectrum[..., 0, 0] = 0
        reconstructed = torch.fft.ifft2(spectrum, norm='ortho').real
        return rms_normalized(reconstructed)


def rms_normalized(images):
    return images / (images.square().mean((-2, -1), keepdim=True) + 1e-6).sqrt()


class Supplement(Baseline):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(121701)
            self.supplement = nn.Sequential(
                nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, 16), nn.ReLU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, 32), nn.ReLU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, 64), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1))
            self.supplement_classifier = nn.Linear(64, 1, bias=False)
            nn.init.uniform_(self.supplement_classifier.weight, -1 / math.sqrt(576), 1 / math.sqrt(576))
        self.intervention = None
        self.last_components = None

    def forward(self, images, raw_images=None):
        if raw_images is None or raw_images.shape != images.shape:
            raise ValueError('Supplement requires identical raw and normalized RGB views')
        features = self.conv1(self.residual(images) * (2 / 3))
        features = self.layer2(self.layer1(self.maxpool(self.relu(self.bn1(features)))))
        base = self.fc1(self.avgpool(features).flatten(1))
        with torch.autocast(device_type=images.device.type, enabled=False):
            inputs = phase_image(raw_images) if self.variant in ('P0', 'P68') else rms_normalized(self.residual(raw_images.float()))
        values = self.supplement(inputs).flatten(1)
        if self.intervention == 'off':
            values = torch.zeros_like(values)
        correction = self.supplement_classifier(values)
        if self.capture:
            self.last_components = {'base': base.detach().float().cpu(), 'correction': correction.detach().float().cpu(),
                                    'supplement_features': values.detach().float().cpu()}
        return base + correction


def model_for(variant):
    if variant in ('C0', 'D0'):
        model = Baseline()
        model.variant = variant
        return model
    if variant in ('N0', 'P0', 'N68', 'P68'):
        return Supplement(variant)
    raise ValueError('Unknown V12 variant: ' + variant)

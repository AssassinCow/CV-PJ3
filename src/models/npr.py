from torch import nn
from torch.nn import functional as functional

from .residual import ResidualStages, validate_rgb_batch


class NPR(ResidualStages):
    def __init__(self):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 3)
        self.layer2 = self._make_layer(128, 4, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(512, 1)
        self._initialize_convolutions()

    def forward(self, images):
        validate_rgb_batch(images)
        if images.shape[-2] % 2 or images.shape[-1] % 2:
            raise ValueError("NPR requires even height and width; crop explicitly before inference")
        downsampled = functional.interpolate(
            images, scale_factor=0.5, mode="nearest", recompute_scale_factor=True
        )
        reconstructed = functional.interpolate(
            downsampled, scale_factor=2.0, mode="nearest", recompute_scale_factor=True
        )
        residual = images - reconstructed
        features = self.conv1(residual * 2.0 / 3.0)
        features = self.maxpool(self.relu(self.bn1(features)))
        features = self.layer2(self.layer1(features))
        features = self.avgpool(features).flatten(1)
        return self.fc1(features)

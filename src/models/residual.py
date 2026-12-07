import torch
from torch import nn


def conv3x3(input_channels, output_channels, stride=1):
    return nn.Conv2d(input_channels, output_channels, 3, stride, padding=1, bias=False)


def conv1x1(input_channels, output_channels, stride=1):
    return nn.Conv2d(input_channels, output_channels, 1, stride, bias=False)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, input_channels, channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = conv1x1(input_channels, channels)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = conv3x3(channels, channels, stride)
        self.bn2 = nn.BatchNorm2d(channels)
        self.conv3 = conv1x1(channels, channels * self.expansion)
        self.bn3 = nn.BatchNorm2d(channels * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, features):
        identity = features
        result = self.relu(self.bn1(self.conv1(features)))
        result = self.relu(self.bn2(self.conv2(result)))
        result = self.bn3(self.conv3(result))
        if self.downsample is not None:
            identity = self.downsample(features)
        result += identity
        return self.relu(result)


class ResidualStages(nn.Module):
    def _make_layer(self, channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != channels * Bottleneck.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, channels * Bottleneck.expansion, stride),
                nn.BatchNorm2d(channels * Bottleneck.expansion),
            )
        layers = [Bottleneck(self.inplanes, channels, stride, downsample)]
        self.inplanes = channels * Bottleneck.expansion
        for block_index in range(1, blocks):
            layers.append(Bottleneck(self.inplanes, channels))
        return nn.Sequential(*layers)

    def _initialize_convolutions(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)


def validate_rgb_batch(images: torch.Tensor):
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError("Expected a batch of normalized RGB tensors with shape [B, 3, H, W]")
    if min(images.shape[-2:]) < 16:
        raise ValueError("Image dimensions must be at least 16 pixels")
    if not images.is_floating_point():
        raise TypeError("The model expects floating-point normalized RGB inputs")

import torch
from torch import nn
from torch.nn import functional as functional

from .residual import ResidualStages, conv1x1, validate_rgb_batch


class FreqNet(ResidualStages):
    def __init__(self):
        super().__init__()
        self.weight1 = nn.Parameter(torch.randn(64, 3, 1, 1))
        self.bias1 = nn.Parameter(torch.randn(64))
        self.realconv1 = conv1x1(64, 64)
        self.imagconv1 = conv1x1(64, 64)
        self.weight2 = nn.Parameter(torch.randn(64, 64, 1, 1))
        self.bias2 = nn.Parameter(torch.randn(64))
        self.realconv2 = conv1x1(64, 64)
        self.imagconv2 = conv1x1(64, 64)
        self.weight3 = nn.Parameter(torch.randn(256, 256, 1, 1))
        self.bias3 = nn.Parameter(torch.randn(256))
        self.realconv3 = conv1x1(256, 256)
        self.imagconv3 = conv1x1(256, 256)
        self.weight4 = nn.Parameter(torch.randn(256, 256, 1, 1))
        self.bias4 = nn.Parameter(torch.randn(256))
        self.realconv4 = conv1x1(256, 256)
        self.imagconv4 = conv1x1(256, 256)
        self.inplanes = 64
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 3)
        self.layer2 = self._make_layer(128, 4, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(512, 1)
        self._initialize_convolutions()

    @staticmethod
    def hfreqWH(features, scale):
        spectrum = torch.fft.fft2(features, norm="ortho")
        spectrum = torch.fft.fftshift(spectrum, dim=(-2, -1))
        height, width = spectrum.shape[-2:]
        spectrum[
            :,
            :,
            height // 2 - height // scale : height // 2 + height // scale,
            width // 2 - width // scale : width // 2 + width // scale,
        ] = 0.0
        spectrum = torch.fft.ifftshift(spectrum, dim=(-2, -1))
        reconstructed = torch.fft.ifft2(spectrum, norm="ortho")
        return functional.relu(reconstructed.real, inplace=True)

    @staticmethod
    def hfreqC(features, scale):
        spectrum = torch.fft.fft(features, dim=1, norm="ortho")
        spectrum = torch.fft.fftshift(spectrum, dim=1)
        channels = spectrum.shape[1]
        spectrum[:, channels // 2 - channels // scale : channels // 2 + channels // scale] = 0.0
        spectrum = torch.fft.ifftshift(spectrum, dim=1)
        reconstructed = torch.fft.ifft(spectrum, dim=1, norm="ortho")
        return functional.relu(reconstructed.real, inplace=True)

    @staticmethod
    def frequency_convolution(features, real_convolution, imaginary_convolution):
        spectrum = torch.fft.fft2(features, norm="ortho")
        spectrum = torch.fft.fftshift(spectrum, dim=(-2, -1))
        spectrum = torch.complex(real_convolution(spectrum.real), imaginary_convolution(spectrum.imag))
        spectrum = torch.fft.ifftshift(spectrum, dim=(-2, -1))
        reconstructed = torch.fft.ifft2(spectrum, norm="ortho")
        return functional.relu(reconstructed.real, inplace=True)

    def _forward_float32(self, images):
        features = self.hfreqWH(images, 4)
        features = functional.relu(functional.conv2d(features, self.weight1, self.bias1), inplace=True)
        features = self.hfreqC(features, 4)
        features = self.frequency_convolution(features, self.realconv1, self.imagconv1)
        features = self.hfreqWH(features, 4)
        features = functional.relu(
            functional.conv2d(features, self.weight2, self.bias2, stride=2), inplace=True
        )
        features = self.hfreqC(features, 4)
        features = self.frequency_convolution(features, self.realconv2, self.imagconv2)
        features = self.layer1(self.maxpool(features))
        features = self.hfreqWH(features, 4)
        features = functional.relu(functional.conv2d(features, self.weight3, self.bias3), inplace=True)
        features = self.frequency_convolution(features, self.realconv3, self.imagconv3)
        features = self.hfreqWH(features, 4)
        features = functional.relu(
            functional.conv2d(features, self.weight4, self.bias4, stride=2), inplace=True
        )
        features = self.frequency_convolution(features, self.realconv4, self.imagconv4)
        features = self.layer2(features)
        return self.fc1(self.avgpool(features).flatten(1))

    def forward(self, images):
        validate_rgb_batch(images)
        with torch.autocast(device_type=images.device.type, enabled=False):
            return self._forward_float32(images.float())

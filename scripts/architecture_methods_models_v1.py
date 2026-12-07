import torch
from torch import nn
from torch.nn import functional


class MaskMedianValues(nn.Module):
    def __init__(self, kernel_size=3, chunk_images=2):
        super().__init__()
        self.kernel_size = kernel_size
        self.chunk_images = chunk_images

    def forward(self, images):
        outputs = []
        for selected in images.split(self.chunk_images):
            padded = functional.pad(selected, (1, 1, 1, 1), mode='constant', value=0.0)
            patches = functional.unfold(padded, kernel_size=3).reshape(selected.shape[0], 3, 9, -1)
            patches[:, :, 4, :] = 0.0
            outputs.append(patches.median(dim=2).values.reshape_as(selected))
        return torch.cat(outputs)


class SeparableConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=0):
        super().__init__()
        self.depth_wise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding=padding,
                                    groups=in_channels, bias=False)
        self.point_wise = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=False)

    def forward(self, features):
        return self.point_wise(self.depth_wise(features))


class DilatedConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, padding=1, groups=in_channels,
                               dilation=1, bias=False)
        self.conv2 = nn.Conv2d(in_channels, out_channels, 3, stride, padding=2, groups=in_channels,
                               dilation=2, bias=False)
        self.conv3 = nn.Conv2d(out_channels, out_channels, 1, 1, bias=False)

    def forward(self, features):
        return self.conv3(self.conv1(features) + self.conv2(features))


class DSBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.layers = nn.Sequential(DilatedConv2d(in_channels, out_channels, stride),
                                    nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
                                    SeparableConv2d(out_channels, out_channels, 3, 1, 1),
                                    nn.BatchNorm2d(out_channels))
        self.shortcut = (nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, stride), nn.BatchNorm2d(out_channels))
                         if stride != 1 or in_channels != out_channels else nn.Identity())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, features):
        return self.relu(self.layers(features) + self.shortcut(features))


class Ferret(nn.Module):
    def __init__(self, in_channels=3, num_classes=1, dim=32, depths=(2, 2),
                 lpd_func='median', window_size=3, lpd_dict=None):
        super().__init__()
        if lpd_func != 'median' or window_size != 3:
            raise ValueError('This frozen adaptation supports the archived S-Median-3 configuration only')
        self.dim = dim
        self.cbr1 = nn.Sequential(nn.Conv2d(in_channels, self.dim // 2, 3, 1, 1, bias=False),
                                  nn.BatchNorm2d(self.dim // 2), nn.ReLU(inplace=True))
        self.cbr2 = nn.Sequential(nn.Conv2d(self.dim // 2, self.dim, 3, 2, 1, bias=False),
                                  nn.BatchNorm2d(self.dim), nn.ReLU(inplace=True))
        self.feature = nn.Sequential()
        for depth in depths:
            self.feature.append(nn.Sequential(DSBlock(self.dim, self.dim * 2, 2),
                                 *[DSBlock(self.dim * 2, self.dim * 2, 1) for block in range(depth - 1)]))
            self.dim *= 2
        self.feature.append(nn.Conv2d(self.dim, self.dim, 1, 1, bias=False))
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.logit = nn.Sequential(nn.Dropout(0.2, inplace=True), nn.Linear(self.dim, num_classes))
        self.lpd = MaskMedianValues(window_size)

    def forward(self, images):
        residual = images - self.lpd(images)
        features = self.feature(self.cbr2(self.cbr1(residual)))
        return self.logit(self.avg_pool(features).flatten(1))


def build_model(method):
    if method == 'MR':
        import timm
        if timm.__version__ != '1.0.31':
            raise ValueError('Expected frozen timm1.0.31')
        return timm.create_model('mambaout_femto', pretrained=False, num_classes=1,
                                 drop_path_rate=0.1, drop_rate=0.0)
    if method == 'FR':
        return Ferret()
    raise ValueError('Unknown architecture experiment')

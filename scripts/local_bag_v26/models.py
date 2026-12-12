import torch
from torch import nn
from torchvision.models.resnet import BasicBlock

from local_bag_v26 import common as c


def grid_patches(images):
    c.require(images.ndim == 4 and images.shape[1:] == (3, 512, 512), 'grid requires RGB512')
    # B,C,row,col,h,w -> B,row,col,C,h,w; no interpolation or padding.
    return images.unfold(2, 128, 128).unfold(3, 128, 128).permute(0, 2, 3, 1, 4, 5).reshape(-1, 16, 3, 128, 128)


class LocalRGBBag(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean', torch.tensor(c.MEAN).reshape(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(c.STD).reshape(1, 3, 1, 1))
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, 1, 1, bias=False),
                                  nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        layers = []
        channels = 32
        for width, stride in ((32, 1), (64, 2), (128, 2), (256, 2)):
            down = (nn.Sequential(nn.Conv2d(channels, width, 1, stride, bias=False), nn.BatchNorm2d(width))
                    if stride != 1 or channels != width else None)
            layers.append(nn.Sequential(BasicBlock(channels, width, stride, down), BasicBlock(width, width)))
            channels = width
        self.layers = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Dropout(.2), nn.Linear(256, 1))
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(module, nn.BatchNorm2d):
                module.momentum = .01
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        self.patch_std = 0.

    def patch_logits(self, patches):
        patches = (patches - self.mean) / self.std
        features = self.layers(self.stem(patches))
        return self.head(self.pool(features).flatten(1)).flatten()

    def forward(self, images):
        patches = grid_patches(images) if images.ndim == 4 else images
        c.require(patches.ndim == 5 and patches.shape[2:] == (3, 128, 128), 'invalid image bag')
        b, k = patches.shape[:2]
        logits = self.patch_logits(patches.flatten(0, 1)).reshape(b, k).float()
        if self.training:
            self.patch_std = float(logits.detach().std(dim=1, unbiased=False).mean())
        return logits.mean(dim=1)


def make():
    return LocalRGBBag()


def optimizer_for(model):
    decay, no_decay = [], []
    for parameter in model.parameters():
        (decay if parameter.ndim > 1 else no_decay).append(parameter)
    return torch.optim.AdamW([{'params': decay, 'weight_decay': .01},
                             {'params': no_decay, 'weight_decay': 0.}], lr=3e-4, betas=(.9, .999))

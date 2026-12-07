import math

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as functional

from .data import sample_rng


class StructureDescriptor(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        sigma = input_size / 64
        radius = math.ceil(3 * sigma)
        positions = torch.arange(-radius, radius + 1, dtype=torch.float32)
        kernel = torch.exp(-positions.square() / (2 * sigma * sigma))
        kernel = kernel / kernel.sum()
        self.register_buffer("horizontal", kernel.reshape(1, 1, 1, -1).repeat(3, 1, 1, 1))
        self.register_buffer("vertical", kernel.reshape(1, 1, -1, 1).repeat(3, 1, 1, 1))
        self.radius = radius

    def forward(self, images):
        smooth = functional.conv2d(functional.pad(images.float(), (self.radius, self.radius, 0, 0),
                                                  mode="reflect"), self.horizontal, groups=3)
        smooth = functional.conv2d(functional.pad(smooth, (0, 0, self.radius, self.radius),
                                                  mode="reflect"), self.vertical, groups=3)
        colour = functional.adaptive_avg_pool2d(smooth, (8, 8)).flatten(1)
        gray = smooth[:, 0:1] * 0.299 + smooth[:, 1:2] * 0.587 + smooth[:, 2:3] * 0.114
        horizontal = functional.adaptive_avg_pool2d(torch.diff(gray, dim=3), (4, 4)).flatten(1)
        vertical = functional.adaptive_avg_pool2d(torch.diff(gray, dim=2), (4, 4)).flatten(1)
        return torch.cat([colour, horizontal, vertical], dim=1)


def normalized_descriptors(values, statistics):
    normalized = (values - statistics["mean"].to(values.device)) / statistics["std"].to(values.device)
    return torch.cat([normalized[:, :192] / math.sqrt(192), normalized[:, 192:] / math.sqrt(32)], dim=1)


def pairing_loss(logits, labels, descriptors, pairing, seed, epoch, batch_index, margin=0.0):
    real = torch.where(labels == 0)[0]
    fake = torch.where(labels == 1)[0]
    if len(real) != len(fake):
        raise ValueError("Pairing expects balanced batches")
    distance = torch.cdist(descriptors[fake], descriptors[real]).detach().cpu().numpy()
    if pairing == "matched":
        row_indices, column_indices = linear_sum_assignment(distance)
    elif pairing == "random":
        row_indices = np.arange(len(fake))
        column_indices = sample_rng(seed, epoch, batch_index, 307).permutation(len(real))
    else:
        raise ValueError(pairing)
    fake_indices = fake[torch.as_tensor(row_indices, device=fake.device)]
    real_indices = real[torch.as_tensor(column_indices, device=real.device)]
    loss = functional.softplus(margin - logits[fake_indices] + logits[real_indices]).mean()
    return loss, float(distance[row_indices, column_indices].mean())

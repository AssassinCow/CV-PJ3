import torch
from torch import nn
from torch.nn import functional

from mechanism_v8_models import NormFerret


class LocalMeanReference(nn.Module):
    def __init__(self, chunk_images=2):
        super().__init__()
        self.chunk_images = chunk_images

    def forward(self, images):
        outputs = []
        for selected in images.split(self.chunk_images):
            patches = functional.unfold(functional.pad(selected, (1, 1, 1, 1), mode='constant', value=0.0), kernel_size=3)
            patches = patches.reshape(selected.shape[0], 3, 9, -1)
            reference = (patches.sum(dim=2) - patches[:, :, 4, :]) / 8
            patches[:, :, 4, :] = reference
            outputs.append(patches.median(dim=2).values.reshape_as(selected))
        return torch.cat(outputs)


def local_reference_detector():
    model = NormFerret()
    model.lpd = LocalMeanReference()
    model.variant = 'LMR68'
    return model

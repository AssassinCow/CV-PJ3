import torch
from torch import nn
from robust_single_v19.models import Detector as ParentDetector, BranchBatchNorm, alignment_loss

def convert_group_norm(module):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            replacement = nn.GroupNorm(child.num_features // 8, child.num_features, eps=1e-5, affine=True)
            setattr(module, name, replacement)
        else:
            convert_group_norm(child)

class Detector(ParentDetector):
    def __init__(self, config):
        super().__init__(config)
        if config['normalization'] == 'group':
            convert_group_norm(self)

def model_for(config):
    return Detector(config)

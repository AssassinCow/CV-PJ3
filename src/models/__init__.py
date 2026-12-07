from torch import nn
from torchvision.models import convnext_tiny, swin_t

from .freqnet import FreqNet
from .npr import NPR


MODEL_NAMES = ("npr", "freqnet", "convnext_tiny", "swin_t")
INPUT_MEAN = (0.485, 0.456, 0.406)
INPUT_STD = (0.229, 0.224, 0.225)


def build_model(name: str) -> nn.Module:
    if name == "npr":
        return NPR()
    if name == "freqnet":
        return FreqNet()
    if name == "convnext_tiny":
        return convnext_tiny(weights=None, num_classes=1)
    if name == "swin_t":
        return swin_t(weights=None, num_classes=1)
    raise ValueError(f"Unknown model {name!r}; expected one of {MODEL_NAMES}")

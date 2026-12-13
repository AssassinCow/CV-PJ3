"""Compose the V35-B front end with the V28 CSR backbone."""

import torch

from scripts.architecture_methods_models_v1 import Ferret
from scripts.cross_scale_v28.models import CSRConv
from mscr_ferret.model import FrontDualFerret, build_model


@torch.inference_mode()
def self_check():
    """Verify structure and identity reductions on an even synthetic input."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        baseline = Ferret(dim=32).eval()
        torch.random.default_generator.manual_seed(17)
        front_only = FrontDualFerret().eval()
        combined = build_model().eval()
        images = torch.randn(2, 3, 32, 32)

    assert sum(p.numel() for p in combined.parameters()) == 147_809
    assert sum(isinstance(module, CSRConv) for module in combined.modules()) == 4
    torch.testing.assert_close(combined(images), front_only(images), rtol=0, atol=0)
    combined.intervention = 'off'
    torch.testing.assert_close(combined(images), baseline(images), rtol=0, atol=0)
    combined.intervention = 'normal'
    logits = combined(torch.zeros(1, 3, 512, 512))
    assert logits.shape == (1, 1) and torch.isfinite(logits).all()
    print('OK: 147809 parameters, four CSR blocks, exact initialization reductions, finite 512x512 output')


if __name__ == '__main__':
    self_check()

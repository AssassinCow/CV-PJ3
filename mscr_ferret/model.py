"""Multi-scale residual frontend and cross-scale Ferret backbone."""
import torch
from torch import nn
from torch.nn import functional as F

from scripts.architecture_methods_models_v1 import Ferret
from scripts.cross_scale_v28.models import build_model as build_csr


def align_coarse(features):
    # Fine grid j has source centre 2j; coarse index j starts at 2j + 0.5.
    horizontal = F.pad(features, (1, 0, 0, 0), mode='replicate')[..., :-1]
    x = .75 * features + .25 * horizontal
    vertical = F.pad(x, (0, 0, 1, 0), mode='replicate')[..., :-1, :]
    return .75 * x + .25 * vertical


class FrontDualFerret(Ferret):
    def __init__(self):
        super().__init__(dim=32)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(35017)
            self.coarse_stem = nn.Sequential(
                nn.Conv2d(3, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU(inplace=True),
                nn.Conv2d(16, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            )
            self.coarse_projection = nn.Conv2d(32, 32, 1, bias=False)
            nn.init.kaiming_uniform_(self.coarse_projection.weight, nonlinearity='linear')
        self.intervention = 'normal'
        self.capture_shapes = False
        self.last_ratio = None

    def forward(self, images):
        with torch.autocast(images.device.type, enabled=False):
            images = images.float()
            residual = images - self.lpd(images)
            if self.intervention == 'swap':
                coarse = F.avg_pool2d(residual, 2)
            elif self.intervention == 'normal':
                # Averaging normalized float RGB commutes with fixed affine normalization.
                pooled = F.avg_pool2d(images, 2)
                coarse = pooled - self.lpd(pooled)
        fine = self.cbr2(self.cbr1(residual))
        if self.intervention != 'off':
            injection = .15 * self.coarse_projection(align_coarse(self.coarse_stem(coarse)))
            if self.capture_shapes:
                self.last_shapes = [list(x.shape[1:]) for x in (coarse, fine, injection)]
                self.last_ratio = float(injection.detach().float().norm() /
                                        fine.detach().float().norm().clamp_min(1e-12))
            fine = fine + injection
        return self.logit(self.avg_pool(self.feature(fine)).flatten(1))


def build_model(seed=17) -> FrontDualFerret:
    """Build random weights for normalized NCHW RGB input and one logit per image."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = FrontDualFerret()
        # V28 preserves the same seeded Ferret feature weights.
        model.feature = build_csr(seed).feature
    return model

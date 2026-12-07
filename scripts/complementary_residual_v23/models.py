import torch
from torch import nn
from torch.nn import functional

from architecture_methods_models_v1 import Ferret
from complementary_residual_v23 import common as shared


def npr_residual(images):
    reconstructed = functional.interpolate(functional.interpolate(images, scale_factor=.5, mode='nearest',
                                           recompute_scale_factor=True), scale_factor=2., mode='nearest',
                                           recompute_scale_factor=True)
    return (images - reconstructed) * (2 / 3)


class ComplementaryFerret(Ferret):
    def __init__(self, kind):
        super().__init__(dim=32)
        self.residual_kind = kind
        original = self.cbr1[0]
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
            expanded = nn.Conv2d(6, 16, 3, 1, 1, bias=False)
            with torch.no_grad():
                expanded.weight[:, :3].copy_(original.weight)
                expanded.weight[:, 3:].zero_()
        self.cbr1[0] = expanded

    def residual_input(self, images):
        median = images - self.lpd(images)
        second = median if self.residual_kind == 'C_DUP' else npr_residual(images)
        if getattr(self, 'zero_second_input', False):
            second = torch.zeros_like(second)
        return torch.cat((median, second), dim=1)

    def forward(self, images):
        features = self.feature(self.cbr2(self.cbr1(self.residual_input(images))))
        return self.logit(self.avg_pool(features).flatten(1))


def model_for(kind='F_S'):
    shared.require(kind in ('F_S', 'C_DUP', 'C_COMP'), 'Unknown V23 architecture')
    model = Ferret(dim=32) if kind == 'F_S' else ComplementaryFerret(kind)
    expected = 126289 if kind == 'F_S' else 126721
    shared.require(sum(parameter.numel() for parameter in model.parameters()) == expected, 'Wrong V23 parameter count')
    return model


def forward(model, images):
    return model(shared.normalized(images)).flatten()


def load_run(name, block=40):
    folder = shared.run_path(name)
    config = shared.load(folder / 'config.json')
    saved = torch.load(folder / f'checkpoints/raw/block{block:03d}.pt', map_location='cpu', weights_only=False)
    shared.require(saved.get('kind', 'raw') == 'raw', 'Only ordinary checkpoints are allowed')
    model = model_for(config.get('model', 'F_S'))
    model.load_state_dict(saved['model'], strict=True)
    return model.cuda().eval(), config

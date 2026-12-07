import torch

from architecture_methods_models_v1 import Ferret
from history_control_v22 import common as shared


def model_for():
    model = Ferret(dim=32)
    shared.require(sum(parameter.numel() for parameter in model.parameters()) == 126289, 'Wrong Ferret parameter count')
    return model


def historical(asset):
    folder = shared.ROOT / asset['run']
    saved = torch.load(shared.ROOT / asset['checkpoint'], map_location='cpu', weights_only=False)
    config = shared.load(folder / 'config.json')
    family = asset['family']
    if family == 'ferret':
        model = model_for()
    elif family == 'npr':
        from training_pool_v7 import Baseline
        model = Baseline()
    elif family == 'p3':
        from exploration_v11_models import model_for as factory
        model = factory('P3')
    elif family == 'v18':
        from representation_v18.common import model_for as factory
        model = factory(config)
    elif family == 'v19':
        from robust_single_v19.models import model_for as factory
        model = factory(config)
    elif family == 'v20':
        from normalization_v20.models import model_for as factory
        model = factory(config)
    elif family == 'v21':
        from normalization_v21.models import model_for as factory
        model = factory(config)
    else:
        raise RuntimeError('Unknown historical family')
    shared.require('model' in saved and not str(saved.get('kind', 'raw')).lower().startswith('ema'), 'Ordinary historical checkpoint required')
    model.load_state_dict(saved['model'], strict=True)
    return model.cuda().eval(), config


def forward(model, images, branch='native'):
    images = shared.normalized(images)
    result = model(images, branch=branch) if hasattr(model, 'set_branch') or hasattr(model, 'energy_relative') else model(images)
    return result.flatten()

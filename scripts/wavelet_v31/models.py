import torch
from torch import nn

from scripts.architecture_methods_models_v1 import Ferret


class BandEncoder(nn.Module):
    def __init__(self, channels, magnitude=False):
        super().__init__()
        self.channels = channels
        self.magnitude = magnitude
        self.conv = nn.Conv2d(4 * channels, 4 * channels, 3, padding=1, groups=4, bias=False)
        self.bn = nn.BatchNorm2d(4 * channels)
        self.relu = nn.ReLU(inplace=True)
        self.capture = False
        self.stats = {}

    def analysis(self, features):
        if features.shape[-2] % 2 or features.shape[-1] % 2:
            raise ValueError("Haar analysis requires even dimensions")
        with torch.autocast(features.device.type, enabled=False):
            features = features.float()
            upper_left = features[..., ::2, ::2]
            upper_right = features[..., ::2, 1::2]
            lower_left = features[..., 1::2, ::2]
            lower_right = features[..., 1::2, 1::2]
            upper_sum, lower_sum = upper_left + upper_right, lower_left + lower_right
            upper_diff, lower_diff = upper_left - upper_right, lower_left - lower_right
            high = ((upper_diff + lower_diff) * .5, (upper_sum - lower_sum) * .5,
                    (upper_diff - lower_diff) * .5)
            if self.magnitude:
                high = tuple(band.abs() for band in high)
            return torch.cat(((upper_sum + lower_sum) * .5, *high), dim=1)

    def forward(self, features):
        bands = self.analysis(features)
        encoded = self.relu(self.bn(self.conv(bands)))
        if self.capture:
            with torch.no_grad():
                axes = (0, 2, 3, 4)
                split = encoded.detach().float().unflatten(1, (4, self.channels))
                self.stats = {
                    "input_RMS": bands.detach().unflatten(1, (4, self.channels)).square().mean(axes).sqrt().tolist(),
                    "encoded_RMS": split.square().mean(axes).sqrt().tolist(),
                    "zero_fraction": (split == 0).float().mean(axes).tolist(),
                }
        return encoded


class SubbandBlock(nn.Module):
    def __init__(self, original, in_channels, out_channels, magnitude):
        super().__init__()
        self.encoder = BandEncoder(in_channels, magnitude)
        self.layers = original.layers
        self.layers[0] = nn.Conv2d(4 * in_channels, out_channels, 1, bias=False)
        self.shortcut = original.shortcut
        self.shortcut[0] = nn.Conv2d(4 * in_channels, out_channels, 1)
        self.relu = original.relu

    def forward(self, features):
        encoded = self.encoder(features)
        return self.relu(self.layers(encoded) + self.shortcut(encoded))


class SubbandFerret(Ferret):
    def __init__(self, magnitude=False):
        super().__init__(dim=32)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(31017)
            self.cbr2 = nn.Sequential(BandEncoder(16, magnitude), nn.Conv2d(64, 32, 1, bias=False),
                                      self.cbr2[1], self.cbr2[2])
            for stage, width in zip(list(self.feature)[:2], (32, 64)):
                stage[0] = SubbandBlock(stage[0], width, 2 * width, magnitude)

    def forward(self, images):
        with torch.autocast(images.device.type, enabled=False):
            images = images.float()
            residual = images - self.lpd(images)
        features = self.feature(self.cbr2(self.cbr1(residual)))
        return self.logit(self.avg_pool(features).flatten(1))


def encoders(model):
    return [(name, layer) for name, layer in model.named_modules() if isinstance(layer, BandEncoder)]


def cpu_check():
    torch.set_num_threads(2)
    torch.manual_seed(17)
    original = Ferret()
    rng = torch.get_rng_state()
    torch.manual_seed(17)
    signed = SubbandFerret()
    assert torch.equal(torch.get_rng_state(), rng)
    for name in ("cbr1.0.weight", "feature.0.1.layers.0.conv1.weight", "logit.1.weight"):
        assert torch.equal(original.state_dict()[name], signed.state_dict()[name])
    torch.manual_seed(17)
    magnitude = SubbandFerret(magnitude=True)
    assert all(torch.equal(value, magnitude.state_dict()[name]) for name, value in signed.state_dict().items())
    assert sum(parameter.numel() for parameter in signed.parameters()) == 365905
    norms = [layer for layer in signed.modules() if isinstance(layer, nn.BatchNorm2d)]
    assert len(norms) == 15
    encoder = signed.cbr2[0]
    patterns = torch.tensor([[[1, 1], [1, 1]], [[1, -1], [1, -1]],
                             [[1, 1], [-1, -1]], [[1, -1], [-1, 1]]], dtype=torch.float32)
    patterns = patterns[:, None].repeat(1, 16, 1, 1)
    actual = encoder.analysis(patterns).reshape(4, 4, 16)
    torch.testing.assert_close(actual, (2 * torch.eye(4))[:, :, None].expand_as(actual), atol=0, rtol=0)
    data = torch.randn(2, 16, 16, 16)
    bands = encoder.analysis(data)
    torch.testing.assert_close(bands.square().sum(), data.square().sum())
    torch.testing.assert_close(magnitude.cbr2[0].analysis(data)[:, 16:], bands[:, 16:].abs())
    encoder.eval()
    with torch.no_grad():
        assert torch.count_nonzero(encoder.conv(bands * (torch.arange(64) < 16)[None, :, None, None])[:, 16:]) == 0
    encoder.train()
    output = signed(torch.randn(2, 3, 32, 32))
    output.square().mean().backward()
    assert all(int(layer.num_batches_tracked) == 1 for layer in norms)
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in signed.parameters())
    return {"parameters": 365905, "BN": 15, "shape": list(output.shape), "passed": True}

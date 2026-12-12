"""Numerical architecture and paired-ticket checks, without optimizer updates."""
import torch
from torch import nn
from torch.nn import functional

from scripts.architecture_methods_models_v1 import Ferret
from scripts.phase_sampling_v30 import common as c
from scripts.phase_sampling_v30.models import PhaseFerret, phase_convolution, selectors
from scripts.phase_sampling_v30.data import Tickets
from scripts.cross_scale_v28.selection import bn_choice


def main():
    torch.set_num_threads(2)
    torch.manual_seed(17)
    original = Ferret().eval()
    original_rng = torch.get_rng_state().clone()
    torch.manual_seed(17)
    model = PhaseFerret().eval()
    assert torch.equal(original_rng, torch.get_rng_state())
    assert set(original.state_dict()) == set(model.state_dict())
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in original.state_dict().items())
    assert sum(parameter.numel() for parameter in model.parameters()) == 126289
    assert sum(isinstance(module, nn.BatchNorm2d) for module in model.modules()) == 12
    for _, selector in selectors(model):
        selector.forced_phase = 0
    images = torch.randn(4, 3, 64, 64)
    with torch.no_grad():
        assert torch.equal(original(images), model(images))
    errors = []
    phases = torch.arange(4)
    for channels, groups, kernel, padding, dilation in ((4, 1, 3, 1, 1), (4, 4, 3, 2, 2), (4, 1, 1, 0, 1)):
        layer = nn.Conv2d(channels, channels, kernel, 2, padding, dilation, groups=groups)
        inputs = torch.randn(4, channels, 12, 14, requires_grad=True)
        sampled = phase_convolution(layer, inputs, phases)
        dense = functional.conv2d(inputs, layer.weight, layer.bias, 1, padding, dilation, groups)
        expected = torch.cat([dense[index:index+1, :, int(phase)//2::2, int(phase)%2::2]
                              for index, phase in enumerate(phases)])
        error = float((sampled-expected).abs().max().detach())
        assert torch.allclose(sampled, expected, atol=1e-6, rtol=1e-5), error
        sampled.square().mean().backward()
        assert torch.isfinite(inputs.grad).all() and torch.isfinite(layer.weight.grad).all()
        errors.append(error)
    for _, selector in selectors(model):
        selector.forced_phase = None
        selector.capture = True
    model.train()
    loss = model(images).square().mean()
    loss.backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    assert all(sum(selector.last_diagnostics['counts']) == 4 for _, selector in selectors(model))
    old, _, _, _ = c.legacy()
    parent = old.Sampler(c.rows(c.old_io.ROLES/'fit6800.csv'), 'F_S')
    tickets = Tickets('SHIFT')
    for epoch in (0, 39, 49):
        tickets.epoch = parent.epoch = epoch
        for original_batch, candidate_batch in zip(parent, tickets):
            assert [key[:8] for key in candidate_batch] == original_batch
            assert [key[-2:] for key in candidate_batch[:16]] == [key[-2:] for key in candidate_batch[16:]]
    raw = {'raw': {'BA': .95, 'BCE': .10}, 'G': {'BA': .75, 'AUC': .90}}
    cma = {'raw': {'BA': .95, 'BCE': .11}, 'G': {'BA': .79, 'AUC': .90}}
    assert bn_choice(raw, cma)['state'] == 'CMA'
    c.save(c.STATE/'checks/CPU.json', {'passed': True, 'parameters': 126289, 'BN_count': 12,
        'initialization_and_RNG_exact': True, 'fixed_phase0_replay_exact': True,
        'dense_phase_reference_max_errors': errors, 'gradient_check': True,
        'paired_ticket_check': True, 'optimizer_updates': 0, 'sources': c.sources()})
    print('CPU checks passed: state/RNG/phase0, all four phases, gradients and paired tickets.', flush=True)


if __name__ == '__main__':
    main()

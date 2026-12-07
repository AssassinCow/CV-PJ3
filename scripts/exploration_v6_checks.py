import copy
import json
from pathlib import Path

import torch
from torch.nn import functional

from exploration_v6_models import VARIANTS, model_for, normalized


def main():
    torch.set_num_threads(2)
    checks, states = [], {}
    for variant in VARIANTS:
        torch.manual_seed(17)
        model = model_for(variant).double().eval()
        states[variant] = {name: value.detach().clone() for name, value in model.state_dict().items()}
        reference = copy.deepcopy(model)
        channels = 6 if variant.startswith('R') else 3
        images = normalized(torch.rand(4, channels, 128, 128, dtype=torch.float64))
        labels = torch.tensor([0.0, 1.0, 0.0, 1.0], dtype=torch.float64)
        identities = ['fit-probe-0', 'fit-probe-1', 'fit-probe-2', 'fit-probe-3']
        model.context(identities, 9)
        logits = model(images).flatten()
        loss = functional.binary_cross_entropy_with_logits(logits, labels)
        loss.backward()
        partial_values, partial_loss = [], 0.0
        for index in range(4):
            reference.context(identities[index:index + 1], 9)
            partial = reference(images[index:index + 1]).flatten()
            local = functional.binary_cross_entropy_with_logits(partial, labels[index:index + 1], reduction='sum') / 4
            local.backward()
            partial_loss += float(local.detach())
            partial_values.extend(partial.detach().tolist())
        maximum_error = 0.0
        for first, second in zip(model.parameters(), reference.parameters()):
            if first.grad is None:
                if second.grad is not None:
                    raise AssertionError('Unexpected accumulated gradient')
            else:
                if not torch.allclose(first.grad, second.grad, atol=1e-8, rtol=1e-6):
                    raise AssertionError(f'{variant}: gradient accumulation mismatch')
                maximum_error = max(maximum_error, float((first.grad - second.grad).abs().max()))
        if not torch.allclose(logits.detach(), torch.tensor(partial_values, dtype=torch.float64), atol=1e-8, rtol=1e-6):
            raise AssertionError('Batch ownership or output mismatch')
        if variant == 'R1':
            leaf = images[:2].detach().requires_grad_(True)
            model.zero_grad(set_to_none=True)
            model.context(identities[:2], 9)
            model(leaf).sum().backward()
            if not bool((leaf.grad[:, :3].abs().sum() > 0) & (leaf.grad[:, 3:].abs().sum() > 0)):
                raise AssertionError('Missing paired-branch gradient')
            features = model.features(model.npr_residual(leaf[:, :3])).detach()
            representation = model.response_representation(features, features)
            if torch.count_nonzero(representation[:, 512:]) != 0:
                raise AssertionError('Identical-view response mismatch')
        checks.append({'variant': variant, 'passed': True, 'device': 'CPU_FP64',
                       'geometry': '128x128_numerical_probe_only', 'dropout': 'eval_for_accumulation_check',
                       'loss_difference': abs(float(loss.detach()) - partial_loss),
                       'max_gradient_difference': maximum_error})
    for pair in [('R0', 'R1'), ('R1', 'R2'), ('M2', 'M2D')]:
        if set(states[pair[0]]) != set(states[pair[1]]) or not all(torch.equal(value, states[pair[1]][name]) for name, value in states[pair[0]].items()):
            raise AssertionError('Matched model initial states differ')
    output = Path(__file__).resolve().parents[1] / 'research/exploration_v6_20261128/independent_accumulation_check.json'
    output.write_text(json.dumps({'passed': True, 'checks': checks, 'formal_updates': 0}, indent=2), encoding='utf-8')
    print(json.dumps({'passed': True, 'checked_variants': len(checks), 'formal_updates': 0}))


if __name__ == '__main__':
    main()

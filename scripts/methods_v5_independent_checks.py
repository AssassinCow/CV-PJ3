import copy
import json
from pathlib import Path

import torch
from torch.nn import functional

from methods_v5_models import MethodDetector, VARIANTS, normalized


def main():
    torch.set_num_threads(2)
    checks = []
    for variant in VARIANTS:
        torch.manual_seed(17)
        model = MethodDetector(variant).train()
        reference = copy.deepcopy(model)
        images = normalized(torch.rand(4, 3, 128, 128))
        labels = torch.tensor([0.0, 1.0, 0.0, 1.0])
        identities = ['fit-probe-0', 'fit-probe-1', 'fit-probe-2', 'fit-probe-3']
        model.context(identities, 7)
        logits = model(images).flatten()
        loss = functional.binary_cross_entropy_with_logits(logits, labels)
        loss.backward()
        partial_logits, partial_loss = [], 0.0
        for index in range(4):
            reference.context(identities[index:index + 1], 7)
            partial = reference(images[index:index + 1]).flatten()
            local_loss = functional.binary_cross_entropy_with_logits(partial, labels[index:index + 1], reduction='sum') / 4
            local_loss.backward()
            partial_logits.extend(partial.detach().tolist())
            partial_loss += float(local_loss.detach())
        errors = []
        for original, accumulated in zip(model.parameters(), reference.parameters()):
            if original.grad is None:
                if accumulated.grad is not None:
                    raise AssertionError('Unexpected gradient')
                continue
            if not torch.allclose(original.grad, accumulated.grad, atol=2e-5, rtol=2e-3):
                raise AssertionError(f'{variant}: accumulated gradient mismatch')
            errors.append(float((original.grad - accumulated.grad).abs().max()))
        if not torch.allclose(logits.detach(), torch.tensor(partial_logits), atol=2e-5, rtol=1e-5):
            raise AssertionError(f'{variant}: accumulated output mismatch')
        checks.append({'variant': variant, 'passed': True, 'device': 'CPU_FP32', 'originals': 4,
                       'geometry': '128x128_numerical_probe_only', 'microbatch': 1,
                       'loss_difference': abs(float(loss.detach()) - partial_loss),
                       'maximum_gradient_difference': max(errors)})
    destination = Path(__file__).resolve().parents[1] / 'research/methods_v5_20261127/independent_accumulation_check.json'
    destination.write_text(json.dumps({'passed': True, 'formal_training_updates': 0, 'checks': checks}, indent=2), encoding='utf-8')
    print(json.dumps({'passed': True, 'checked_variants': len(checks), 'formal_training_updates': 0}))


if __name__ == '__main__':
    main()

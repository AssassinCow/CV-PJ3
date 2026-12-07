import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from . import MODEL_NAMES, build_model


def verify_forward_backward(name):
    torch.manual_seed(20261119)
    model = build_model(name).cpu().train()
    image_size = 128 if name in ("npr", "freqnet") else 256
    images = torch.randn(2, 3, image_size, image_size)
    labels = torch.tensor([[0.0], [1.0]])
    logits = model(images)
    assert logits.shape == (2, 1), (name, logits.shape)
    assert torch.isfinite(logits).all(), name
    loss = nn.functional.binary_cross_entropy_with_logits(logits, labels)
    assert torch.isfinite(loss), name
    loss.backward()
    for parameter_name, parameter in model.named_parameters():
        assert parameter.grad is not None, (name, parameter_name)
        assert torch.isfinite(parameter.grad).all(), (name, parameter_name)
    return {
        "model": name,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "input_shape": list(images.shape),
        "output_shape": list(logits.shape),
        "loss": loss.item(),
        "all_gradients_finite": True,
    }


def verify_upstream_parity(name):
    snapshot_name = "npr_resnet.py.txt" if name == "npr" else "freqnet.py.txt"
    snapshot = Path(__file__).parent / "upstream" / snapshot_name
    source = snapshot.read_text(encoding="utf-8")
    namespace = {"__name__": "verified_upstream_reference"}
    if name == "freqnet":
        source = source.replace(".cuda()", "")
    with patch("torch.utils.model_zoo.load_url", side_effect=AssertionError("Weights forbidden")):
        exec(compile(source, str(snapshot), "exec"), namespace)
        torch.manual_seed(20261119)
        reference = (
            namespace["resnet50"](pretrained=False, num_classes=1)
            if name == "npr"
            else namespace["freqnet"]()
        ).cpu()
    local = build_model(name).cpu()
    local.load_state_dict(reference.state_dict(), strict=True)
    reference.load_state_dict(local.state_dict(), strict=True)
    images = torch.randn(2, 3, 128, 128)
    output_differences = {}
    maximum_gradient_difference = 0.0
    for training in (False, True):
        local.train(training)
        reference.train(training)
        local.zero_grad(set_to_none=True)
        reference.zero_grad(set_to_none=True)
        local_logits = local(images)
        reference_logits = reference(images)
        torch.testing.assert_close(local_logits, reference_logits, rtol=1e-5, atol=1e-6)
        mode = "train" if training else "eval"
        output_differences[mode] = (local_logits - reference_logits).abs().max().item()
        if training:
            local_logits.sum().backward()
            reference_logits.sum().backward()
            reference_parameters = dict(reference.named_parameters())
            for parameter_name, parameter in local.named_parameters():
                reference_gradient = reference_parameters[parameter_name].grad
                torch.testing.assert_close(parameter.grad, reference_gradient, rtol=1e-5, atol=1e-6)
                maximum_gradient_difference = max(
                    maximum_gradient_difference,
                    (parameter.grad - reference_gradient).abs().max().item(),
                )
    return {
        "model": name,
        "strict_state_dict_match": True,
        "maximum_logit_difference": output_differences,
        "maximum_gradient_difference": maximum_gradient_difference,
        "snapshot_sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        "rtol": 1e-5,
        "atol": 1e-6,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    results = {"device": "cpu", "torch": torch.__version__, "smoke": [], "parity": []}
    for name in MODEL_NAMES:
        result = verify_forward_backward(name)
        results["smoke"].append(result)
        print(json.dumps(result), flush=True)
    for name in ("npr", "freqnet"):
        result = verify_upstream_parity(name)
        results["parity"].append(result)
        print(json.dumps(result), flush=True)
    serialized = json.dumps(results, indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print("PASS: CPU smoke, finite gradients, and upstream equivalence", flush=True)


if __name__ == "__main__":
    main()

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import ImageDataset, RGB_MEAN, RGB_STD, collate_images, read_split
from src.matching import StructureDescriptor, normalized_descriptors, pairing_loss
from src.models import build_model
from src.train import atomic_json, evaluate, restore_rng, rng_state, seed_everything, state_hash


def main():
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    rows = read_split(ROOT / "splits" / "manifest.csv", "train")
    selected = [row for label in (0, 1) for row in
                [item for item in rows if int(item["label"]) == label][:8]]
    dataset = ImageDataset(ROOT / "data", selected, "native", 128, training=False, eval_crops=1)
    batch = collate_images([dataset[index] for index in range(len(dataset))])
    images = batch["images"].cuda()
    labels = batch["labels"].cuda()
    mean = torch.tensor(RGB_MEAN, device="cuda").reshape(1, 3, 1, 1)
    std = torch.tensor(RGB_STD, device="cuda").reshape(1, 3, 1, 1)
    results = {"scope": "training-only diagnostics, not model comparison", "models": {}}
    for name in ("npr", "freqnet", "convnext_tiny", "swin_t"):
        seed_everything(17)
        model = build_model(name).cuda()
        input_images = images if name in {"npr", "freqnet"} else functional.interpolate(images, (256, 256))
        started = time.monotonic()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model((input_images - mean) / std).flatten()
            loss = functional.binary_cross_entropy_with_logits(logits.float(), labels)
        loss.backward()
        torch.cuda.synchronize()
        finite = all(parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
                     for parameter in model.parameters())
        assert finite and torch.isfinite(loss)
        results["models"][name] = {"bce": float(loss), "finite_gradients": finite,
                                   "batch16_seconds": time.monotonic() - started,
                                   "parameters": sum(parameter.numel() for parameter in model.parameters())}
        del model
        torch.cuda.empty_cache()
    seed_everything(17)
    model = build_model("npr").cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    losses = []
    for step in range(100):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model((images - mean) / std).flatten()
        loss = functional.binary_cross_entropy_with_logits(logits, labels)
        loss.backward()
        optimizer.step()
        losses.append(float(loss))
    accuracy = float(((logits.detach() >= 0) == (labels >= 0.5)).float().mean())
    assert accuracy >= 0.95 and losses[-1] < losses[0] * 0.25
    results["tiny_overfit"] = {"images": len(labels), "steps": 100, "initial_loss": losses[0],
                               "last_loss": losses[-1], "accuracy": accuracy}
    snapshot = {"model": copy.deepcopy(model.state_dict()), "optimizer": copy.deepcopy(optimizer.state_dict()),
                "rng": rng_state()}
    def update():
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = functional.binary_cross_entropy_with_logits(model((images - mean) / std).flatten(), labels)
        loss.backward()
        optimizer.step()
        return state_hash(model)
    expected_hash = update()
    model.load_state_dict(snapshot["model"])
    optimizer.load_state_dict(snapshot["optimizer"])
    restore_rng(snapshot["rng"])
    actual_hash = update()
    assert expected_hash == actual_hash
    results["resume_next_step_hash_match"] = True
    descriptor = StructureDescriptor(128).cuda()
    values = descriptor(images)
    statistics = {"mean": values.mean(0), "std": values.std(0).clamp_min(1e-4)}
    values = normalized_descriptors(values, statistics)
    logits = torch.randn(len(labels), device="cuda", requires_grad=True)
    random_loss, random_distance = pairing_loss(logits, labels, values, "random", 17, 0, 0)
    matched_loss, matched_distance = pairing_loss(logits, labels, values, "matched", 17, 0, 0)
    assert matched_distance <= random_distance + 1e-6
    matched_loss.backward()
    assert torch.isfinite(logits.grad).all()
    results["matching"] = {"dimensions": values.shape[1], "random_distance": random_distance,
                           "matched_distance": matched_distance, "finite_backward": True}
    native_rows = [row for row in rows if row["width"] == "128" and row["height"] == "128"][:1]
    native = ImageDataset(ROOT / "data", native_rows, "native", 128, training=False)
    assert native[0]["images"].shape[0] == 1
    results["native128_unique_view"] = True
    atomic_json(ROOT / "research" / "health_results.json", results)
    print(json.dumps(results, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

"""Run the two missing cells of the V32 readout comparison."""
import argparse
from functools import partial
import hashlib
import importlib.util
import os
import sys
from types import FunctionType

import numpy as np
import torch

from scripts.pyramid_v32 import evaluation, runner
from scripts.pyramid_v32.models import Ferret, PyramidFerret


ROOT = runner.ROOT
STUDY = ROOT / "research/pyramid_v32_ablation_20261211"
VARIANTS = ("DUAL_GAP", "DEEP_ATT")
parent = runner.parent


class ReadoutAblation(PyramidFerret):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        if variant == "DUAL_GAP":
            del self.deep_pool, self.shallow_pool
        else:
            del self.shallow_pool, self.shallow_head

    def evidence(self, images, mode="learned", generator=None, diagnostics=False):
        if self.variant == "DEEP_ATT":
            if mode == "learned":
                mode = "deep_only"
            with torch.autocast(images.device.type, enabled=False):
                images = images.float()
                residual = images - self.lpd(images)
            deep = self.feature(self.cbr2(self.cbr1(residual)))
            pooled, stats = self.deep_pool(deep, mode, generator, diagnostics)
            logits = self.logit(pooled).float()
            return logits, torch.zeros_like(logits), stats, None
        with torch.autocast(images.device.type, enabled=False):
            images = images.float()
            residual = images - self.lpd(images)
        shallow = self.feature[0](self.cbr2(self.cbr1(residual)))
        deep = self.feature[2](self.feature[1](shallow))
        with torch.autocast(images.device.type, enabled=False):
            deep_pooled = self.avg_pool(deep.float()).flatten(1)
            shallow_pooled = self.avg_pool(shallow.float()).flatten(1)
        deep_logits = self.logit(deep_pooled).float()
        shallow_logits = self.shallow_head(shallow_pooled).float()
        return deep_logits, shallow_logits, None, None


def variant_sources():
    return {**runner.sources(), **{path.relative_to(ROOT).as_posix(): parent.sha(path)
            for path in (ROOT / "scripts/pyramid_v32/ablation.py", ROOT / "scripts/pyramid_v32/evaluation.py",
                         ROOT / "research/pyramid_v32_ablation_20261211/contract.md")}}


def context(variant):
    spec = importlib.util.spec_from_file_location(f"v32_evaluation_{variant}", evaluation.__file__)
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)

    from types import SimpleNamespace
    local = SimpleNamespace(**{name: getattr(runner, name) for name in
                               ("ROOT", "BLOCKS", "STEPS", "CONDITIONS", "parent")})
    local.RUN = ROOT / f"runs/V32_{variant}_s17"
    local.STUDY = STUDY / variant
    local.CONTRACT = local.STUDY / "runtime_contract.json"
    namespace = {**vars(runner), **vars(local), "sources": variant_sources,
                 "PyramidFerret": partial(ReadoutAblation, variant)}

    def bind(name):
        original = getattr(runner, name)
        bound = FunctionType(original.__code__, namespace, original.__name__, original.__defaults__)
        setattr(local, name, bound)
        namespace[name] = bound

    for name in ("event", "checkpoint_path", "restore", "train"):
        bind(name)
    evaluator.run = local
    return local, evaluator


def optimizer_for(model, lr):
    if model.variant == "DUAL_GAP":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    return runner.optimizer_for(model, lr)


def preflight(variant, local):
    old, train_step, _, io = parent.legacy()
    old.setup()
    original = Ferret().cuda().eval()
    expected_rng = torch.get_rng_state()
    old.setup()
    model = ReadoutAblation(variant).cuda().eval()
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert all(torch.equal(value, model.state_dict()[name]) for name, value in original.state_dict().items())
    expected_count = 134737 if variant == "DUAL_GAP" else 142866
    assert sum(param.numel() for param in model.parameters()) == expected_count
    sampler, batches = runner.training_loader({"workers": 0})
    sampler.epoch = 0
    iterator = iter(batches)
    batch = next(iterator)
    pixels = torch.stack(batch["images"])
    assert hashlib.sha256(pixels.numpy().tobytes()).hexdigest() == parent.load(
        runner.STUDY / "checks/preflight.json")["first_batch_pixel_sha256"]
    with torch.inference_mode():
        inputs = old.base.normalized(pixels[:2].cuda())
        torch.testing.assert_close(original(inputs), model(inputs), atol=0, rtol=0)
    del original
    optimizer = optimizer_for(model, old.rate_for(0))
    start = {name: param.detach().clone() for name, param in model.named_parameters()
             if name.startswith(("shallow_head.", "deep_pool."))}
    receipts = {}
    for index in range(5):
        train_step(model, optimizer, batch, index, microbatch=runner.MICROBATCH)
        receipts[index + 1] = runner.gradient_receipt(model, start)
        batch = next(iterator)
    assert all(row["grad"] > 0 and row["change"] > 0 for row in receipts[5].values())
    report = {"parameters": expected_count, "discarded_updates": 5, "initial_FP32_exact": True,
              "first_batch_matches": True, "gradients": receipts}
    parent.save(local.STUDY / "preflight.json", report)
    parent.save(local.CONTRACT, {"sources": variant_sources(), "variant": variant, "seed": 17,
                  "updates": 7000, "preflight_sha256": parent.sha(local.STUDY / "preflight.json")})
    local.event("preflight_passed", variant=variant, parameters=expected_count)


def run_variant(variant, action):
    local, evaluator = context(variant)
    if action == "train":
        if not local.CONTRACT.exists():
            preflight(variant, local)
        parent.require(variant_sources() == parent.load(local.CONTRACT)["sources"], "Ablation sources changed")
        local.train.__globals__["optimizer_for"] = optimizer_for
        if local.train():
            local.event("training_complete", variant=variant, update=7000)
        return
    parent.require(variant_sources() == parent.load(local.CONTRACT)["sources"], "Ablation sources changed")
    history = parent.load(local.RUN / "history.json")
    parent.require(len(history) == 40 and history[-1]["global_step"] == 7000, "Training is incomplete")
    old, _, _, _ = parent.legacy()
    old.setup()
    states = evaluator.evaluate_all()
    if states is None:
        return
    window = evaluator.window_review(states)
    candidates = evaluator.shortlist(states)
    confirmation, distributions = {}, {}
    for item in candidates:
        tag = evaluator.tag_of(item)
        local.event("confirming_finalist", candidate=tag)
        model = local.restore(item["block"], item["state"])
        confirmation[tag] = evaluator.evaluate(model, "cal600", tag)
        distributions[tag] = evaluator.test_distribution(model, tag)
    parent.save(local.STUDY / "completion.json", {
        "updates": 7000, "evaluated_states": len(states), "window": window,
        "candidate_order": [evaluator.tag_of(item) for item in candidates],
        "cal600": confirmation, "test_distributions": distributions,
        "train_BCE_below_0_07": [item["block"] for item in history if item["train_BCE"] < .07],
    })
    local.event("review_complete", variant=variant, evaluated_states=len(states))


def factorial():
    paths = {
        "F_S": evaluation.REFERENCE,
        "DUAL_GAP": ROOT / "runs/V32_DUAL_GAP_s17/predictions/select600",
        "DEEP_ATT": ROOT / "runs/V32_DEEP_ATT_s17/predictions/select600",
        "DUAL_ATT": runner.RUN / "predictions/select600",
    }
    group = evaluation.historical_group("select600")
    observations = {name: [] for name in paths}
    anchor = {}
    statistics = {}
    for block in range(31, 41):
        for name, path in paths.items():
            records = evaluation.prediction_rows(path / f"raw_block{block:03d}.csv")
            summary = evaluation.summarize_panels(records, group)
            statistics.setdefault(name, []).append(summary)
            table = {(row["condition"], row["image_id"]): (row["label"], row["prediction"]) for row in records}
            if name == "F_S":
                anchor = {key: label for key, (label, _) in table.items()}
            parent.require({key: label for key, (label, _) in table.items()} == anchor,
                           "Factorial predictions are not paired")
            observations[name].append(np.array([table[key][1] == anchor[key] for key in sorted(anchor)], dtype=float))
    names = ("raw_BA", "G_BA", "G_AUC", "G_real_recall", "G_AI_recall", "G_1024_recall", "raw_logit_std")

    def summary_values(item):
        return (item["raw"]["BA"], item["G"]["BA"], item["G"]["AUC"], item["G"]["Real_recall"],
                item["G"]["AI_recall"], item["G"]["history1024_recall"], item["raw"]["logits"]["std"])

    comparison = [{"model": name, **dict(zip(names, np.mean([summary_values(item) for item in rows], axis=0)))}
                  for name, rows in statistics.items()]
    parent.table(STUDY / "factorial_comparison.csv", comparison)
    trained = {name: np.mean(values, axis=0) for name, values in observations.items()}
    contrasts = {
        "add_shallow_under_GAP": trained["DUAL_GAP"] - trained["F_S"],
        "add_attention_under_deep_only": trained["DEEP_ATT"] - trained["F_S"],
        "add_shallow_under_attention": trained["DUAL_ATT"] - trained["DEEP_ATT"],
        "add_attention_under_dual": trained["DUAL_ATT"] - trained["DUAL_GAP"],
        "interaction": trained["DUAL_ATT"] - trained["DEEP_ATT"] - trained["DUAL_GAP"] + trained["F_S"],
    }
    result = {}
    rng = np.random.default_rng(32017)
    for name, deltas in contrasts.items():
        panels = {"raw_BA": {}, "G_BA": {}, "G_1024_AI_recall": {}}
        for (condition, identity), delta in zip(sorted(anchor), deltas):
            if condition == "P0_RAW":
                panels["raw_BA"].setdefault(identity, []).append(delta)
            else:
                panels["G_BA"].setdefault(identity, []).append(delta)
                if identity in group:
                    panels["G_1024_AI_recall"].setdefault(identity, []).append(delta)
        result[name] = {panel: evaluation.bootstrap((np.mean(values) for values in images.values()), rng)
                        for panel, images in panels.items()}
    parent.save(STUDY / "factorial_review.json", {"comparison": comparison, "contrasts": result,
                                                "seed": 17, "window": [31, 40], "state": "raw"})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("train", "evaluate", "factorial", "queue"))
    parser.add_argument("--variant", choices=VARIANTS)
    args = parser.parse_args()
    if args.action in ("train", "evaluate"):
        if args.variant is None:
            parser.error("--variant is required")
        run_variant(args.variant, args.action)
    elif args.action == "factorial":
        factorial()
    else:
        import subprocess
        for action in ("train", "evaluate"):
            for variant in VARIANTS:
                if (STUDY / variant / "PAUSE").exists():
                    return
                subprocess.run([sys.executable, "-m", "scripts.pyramid_v32.ablation", action,
                                "--variant", variant], cwd=ROOT, check=True)
                if (STUDY / variant / "PAUSE").exists():
                    return
        factorial()


if __name__ == "__main__":
    main()

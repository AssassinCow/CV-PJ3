"""Train and evaluate the V31 signed model under the frozen parent protocol."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np
import psutil
from scipy.special import expit
import torch
from torch import nn

from scripts.cross_scale_v28 import common as parent
from scripts.cross_scale_v28.data import Development as ParentDevelopment, loader, role, training_loader
from scripts.cross_scale_v28.runner import metrics
from scripts.wavelet_v31.models import SubbandFerret, cpu_check, encoders


ROOT = parent.ROOT
STUDY = ROOT / "research/wavelet_v31_20261211"
RUN = ROOT / "runs/V31_A_SIGNED_s17"
QUEUE = next((ROOT / "实验规划").glob("PJ3_v31_实验队列*.json"))
PLAN = parent.load(QUEUE)
TRAINING = PLAN["training"]
EVAL = PLAN["evaluation"]
PANELS = parent.load(ROOT / "research/phase_sampling_v30_20261210/panels.json")
CONTRACT = STUDY / "runtime_contract.json"


class Development(ParentDevelopment):
    def __init__(self, name, condition):
        if name == "cal600" and not (RUN / "decisions/shortlist_before_cal.json").is_file():
            raise RuntimeError("cal600 requires a frozen shortlist")
        self.rows = role(name)
        self.path = PANELS[f"{name}|{condition}"]
        self.array = None


def event(stage, **fields):
    record = {"stage": stage, "pid": os.getpid(), "time": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(), **fields}
    parent.save(STUDY / "status.json", record)
    with (STUDY / "events.jsonl").open("a", encoding="utf8") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
    print(json.dumps(record, allow_nan=False), flush=True)


def source_snapshot():
    paths = {Path(__file__), Path(__file__).with_name("models.py"), QUEUE,
             ROOT / PLAN["plan"], ROOT / "AGENTS.md",
             ROOT / "research/phase_sampling_v30_20261210/panels.json"}
    paths.update(parent.ROLES / (name + ".csv") for name in ("fit6800", "select600", "cal600"))
    paths.add(ROOT / "research/representation_v18_20261204/roles/scale128.csv")
    for module in list(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if filename:
            path = Path(filename).resolve()
            if path.suffix == ".py" and (path.is_relative_to(ROOT / "scripts") or path.is_relative_to(ROOT / "src")):
                paths.add(path)
    return {path.relative_to(ROOT).as_posix(): parent.sha(path) for path in sorted(paths)}


def verify_contract():
    for name, digest in parent.load(CONTRACT)["sources"].items():
        parent.require(parent.sha(ROOT / name) == digest, "Frozen dependency changed: " + name)


def batches(workers):
    return training_loader({"workers": workers})


def checkpoint_path(block, state):
    return RUN / f"checkpoints/{state}/block{block:03d}.pt"


def restore(block, state):
    path = checkpoint_path(block, state)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    parent.require(payload["contract_sha256"] == parent.sha(CONTRACT) and payload["block"] == block
                   and payload["state"] == state, "Checkpoint identity differs")
    model = SubbandFerret().cuda().eval()
    model.load_state_dict(payload["model"], strict=True)
    return model


def summarize(records):
    result = metrics(records)
    logits = np.array([row["logit"] for row in records])
    labels = np.array([row["label"] for row in records])
    predictions = logits >= 0
    return {**result, "AI_count": int(predictions.sum()), "Real_count": int((~predictions).sum()),
            "AI_rate": float(predictions.mean()), "logit_quantiles": np.quantile(logits, [.05, .25, .5, .75, .95]).tolist(),
            "near_zero": int((np.abs(logits) < .5).sum()),
            "FN": int(((labels == 1) & ~predictions).sum()), "FP": int(((labels == 0) & predictions).sum())}


def evaluate(model, name, tag, conditions=None, phases=False):
    old, _, _, io = parent.legacy()
    rng = io.rng_state()
    model.eval()
    members = role(name)
    ids = [row["image_id"] for row in members]
    histories = {row["image_id"]: row["historical_size"] for row in members if row["label"] == "1"}
    summaries, output = {}, []
    offsets = [tuple(offset) for offset in EVAL["phase_shifts"]] if phases else [(0, 0)]
    try:
        with torch.inference_mode():
            for condition in conditions or EVAL["conditions"]:
                rows = {offset: [] for offset in offsets}
                for batch in loader(Development(name, condition)):
                    images = old.base.normalized(torch.stack(batch["images"]).cuda())
                    for offset in offsets:
                        inputs = torch.roll(images, offset, (-2, -1)) if offset != (0, 0) else images
                        logits = model(inputs).flatten().cpu().tolist()
                        rows[offset].extend({"image_id": identity, "label": int(label), "condition": condition,
                            "phase": str(offset), "logit": logit, "probability": float(expit(logit)),
                            "prediction": int(logit >= 0)}
                            for identity, label, logit in zip(batch["image_ids"], batch["labels"], logits))
                for offset, selected in rows.items():
                    parent.require([row["image_id"] for row in selected] == ids, "Panel ordering changed")
                    parent.require(np.isfinite([row["logit"] for row in selected]).all(), "Nonfinite panel output")
                    entry = summarize(selected)
                    groups = Counter(histories.values())
                    misses = Counter(histories[row["image_id"]] for row in selected
                                     if row["label"] == 1 and row["prediction"] == 0)
                    entry["historical_AI_groups"] = {group: {"N": count, "FN": misses[group],
                        "recall": (count - misses[group]) / count} for group, count in sorted(groups.items())}
                    summaries[f"{condition}|{offset}" if phases else condition] = entry
                    output.extend(selected)
    finally:
        io.restore_rng(rng)
    result = {"conditions": summaries}
    if phases:
        result["worst_BA"] = min(row["BA"] for row in summaries.values())
        result["mean_AUC"] = float(np.mean([row["AUC"] for row in summaries.values()]))
    elif "P0_RAW" in summaries:
        result["raw"] = summaries["P0_RAW"]
        result["G"] = {key: float(np.mean([summaries[condition][key] for condition in EVAL["conditions"][1:]]))
                       for key in ("BA", "BCE", "AUC", "Real_recall", "AI_recall", "AI_rate")}
    location = RUN / "predictions" / name / tag
    parent.table(location.with_suffix(".csv"), output)
    parent.save(location.with_suffix(".json"), result)
    return result


def calibrate(model, calibration_batches):
    old, _, _, io = parent.legacy()
    from hypotheses_v16.runner import microbatch_order
    saved_rng = io.rng_state()
    original = io.cpu_state(model)
    model.eval()
    norms = [layer for layer in model.modules() if isinstance(layer, nn.BatchNorm2d)]
    try:
        for layer in norms:
            layer.reset_running_stats()
            layer.momentum = None
            layer.train()
        updates = 0
        with torch.no_grad():
            for batch in calibration_batches:
                order = microbatch_order(batch["labels"])
                for offset in range(0, len(order), 8):
                    indices = order[offset:offset + 8]
                    parent.require(float(batch["labels"][indices].sum()) == 4, "Calibration microbatch differs")
                    images = torch.stack([batch["images"][index] for index in indices]).cuda()
                    model(old.base.normalized(images))
                    updates += 1
                if updates == EVAL["CMA_microbatches"]:
                    break
        parent.require(len(norms) == 15 and {int(layer.num_batches_tracked) for layer in norms} == {320},
                       "CMA did not recompute every BN exactly once per microbatch")
        parent.require(all(torch.equal(value, original[name]) for name, value in io.cpu_state(model).items()
                           if name.rsplit(".", 1)[-1] not in {"running_mean", "running_var", "num_batches_tracked"}),
                       "CMA changed model parameters")
    finally:
        for layer in norms:
            layer.momentum = TRAINING["BN_momentum"]
        model.eval()
        io.restore_rng(saved_rng)


def preflight():
    old, train_step, _, io = parent.legacy()
    old.setup()
    cpu = cpu_check()
    old.setup()
    sampler, loader_train = batches(0)
    sampler.epoch = 0
    batch = next(iter(loader_train))
    reference = ROOT / "research/content_condition_v29_20261210/checks/GPU_preflight.json"
    first_digest = hashlib.sha256(torch.stack(batch["images"]).numpy().tobytes()).hexdigest()
    parent.require(first_digest == parent.load(reference)["first_batch_pixel_sha256"], "First training batch pixels differ")
    model = SubbandFerret().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=TRAINING["peak_lr"], weight_decay=TRAINING["weight_decay"])
    torch.cuda.reset_peak_memory_stats()
    times = []
    for step in (0, 1):
        if step == 1:
            path = STUDY / "checks/recovery.pt"
            io.checkpoint(path, {"model": io.cpu_state(model), "optimizer": optimizer.state_dict(), "rng": io.rng_state()})
        started = time.perf_counter()
        result = train_step(model, optimizer, batch, step, microbatch=8)
        times.append(time.perf_counter() - started)
    expected = io.cpu_state(model)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(saved["model"], strict=True)
    optimizer.load_state_dict(saved["optimizer"])
    io.restore_rng(saved["rng"])
    replayed = train_step(model, optimizer, batch, 1, microbatch=8)
    replayed_state = io.cpu_state(model)
    parent.require(result["hard_BCE"] == replayed["hard_BCE"] and
                   all(torch.equal(value, replayed_state[name]) for name, value in expected.items()),
                   "GPU recovery is not exact")
    peak = torch.cuda.max_memory_allocated()
    parent.require(peak < PLAN["preflight"]["GPU_memory_ceiling_GiB"] * 1024**3, "GPU memory ceiling exceeded")
    model.eval()
    with torch.inference_mode():
        inputs = old.base.normalized(torch.stack(batch["images"][:8]).cuda())
        output = model(inputs)
        parent.require(torch.isfinite(output).all() and torch.equal(output, model(inputs)), "FP32 replay differs")
    receipt = {"cpu": cpu, "first_batch_sha256": first_digest, "discarded_optimizer_executions": 3,
               "peak_cuda_bytes": peak, "step_seconds": times, "recovery_exact": True, "FP32_repeat_exact": True}
    parent.save(STUDY / "checks/preflight.json", receipt)
    event("preflight_passed", **receipt)


def train():
    old, train_step, _, io = parent.legacy()
    old.setup()
    model = SubbandFerret().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=TRAINING["peak_lr"], weight_decay=TRAINING["weight_decay"])
    sampler, training_batches = batches(4)
    start, history = 0, []
    last = RUN / "last.pt"
    contract_hash = parent.sha(CONTRACT)
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=False)
        parent.require(saved["contract_sha256"] == contract_hash, "Resume contract differs")
        start, history = saved["block"], saved["history"]
        parent.require(start * 175 == saved["global_step"] and len(history) == start, "Resume position differs")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        io.restore_rng(saved["rng"])
        training_batches.generator.set_state(saved["loader_rng"])
    for block in range(start + 1, 51):
        verify_contract()
        if (STUDY / "PAUSE").exists():
            event("paused", block=block - 1)
            return False
        sampler.epoch = block - 1
        started = time.perf_counter()
        loss, correct, exposures, diagnostics = 0., 0, [], []
        for index, batch in enumerate(training_batches):
            step = (block - 1) * 175 + index
            parent.require(Counter(batch["labels"].tolist()) == {0.: 16, 1.: 16}, "Batch class balance differs")
            for _, encoder in encoders(model):
                encoder.capture = (index == 174 or step + 1 in (1, 2, 50))
            result = train_step(model, optimizer, batch, step, microbatch=8)
            for name, encoder in encoders(model):
                if encoder.capture:
                    gradients = encoder.conv.weight.grad.detach().float().flatten(1).unflatten(0, (4, encoder.channels))
                    diagnostics.append({"layer": name, "update": step + 1, **encoder.stats,
                                        "gradient_norm": gradients.square().sum((1, 2)).sqrt().tolist()})
                encoder.capture = False
            loss += result["hard_BCE"]
            correct += int(((result["logits"] >= 0) == (batch["labels"] == 1)).sum())
            exposures.extend({"image_id": identity, "label": int(batch["labels"][slot]), "global_step": step + 1,
                **{key: batch[key][slot] for key in ("condition", "chain", "scale", "kernel")}}
                for slot, identity in enumerate(batch["image_ids"]))
            if index % 25 == 0:
                event("training", block=block, update=step + 1, BCE=result["hard_BCE"], lr=old.rate_for(step))
        reference_run = "V28_A4_CSR_s17" if block <= 40 else "V28_TAIL_FS_s17"
        reference = parent.rows(ROOT / f"runs/{reference_run}/exposure/block{block:03d}.csv")
        parent.require(len(exposures) == 5600 and
                       [{key: str(value) for key, value in row.items()} for row in exposures] == reference,
                       "Original M exposures differ")
        path = checkpoint_path(block, "raw")
        state = io.cpu_state(model)
        io.checkpoint(path, {"model": state, "block": block, "state": "raw", "contract_sha256": contract_hash})
        parent.table(RUN / f"exposure/block{block:03d}.csv", exposures)
        parent.save(RUN / f"diagnostics/bands_block{block:03d}.json", diagnostics)
        history.append({"block": block, "global_step": block * 175, "training_seconds": time.perf_counter() - started,
                        "train_BCE": loss / 175, "train_accuracy": correct / 5600, "checkpoint_sha256": parent.sha(path)})
        io.checkpoint(last, {"model": state, "optimizer": optimizer.state_dict(), "block": block,
            "global_step": block * 175, "history": history, "rng": io.rng_state(),
            "loader_rng": training_batches.generator.get_state(), "contract_sha256": contract_hash})
        parent.save(RUN / "history.json", history)
        event("training_block_complete", block=block, update=block * 175, **{"seconds": history[-1]["training_seconds"]})
    return True


def evaluate_all():
    old, _, _, io = parent.legacy()
    old.setup()
    sampler, calibration_batches = batches(4)
    sampler.epoch = 0
    for block in range(1, 51):
        verify_contract()
        if (STUDY / "PAUSE").exists():
            event("paused", evaluation_block=block)
            return False
        for state in ("raw", "CMA"):
            tag = f"{state}_block{block:03d}"
            completed = RUN / f"evaluation/{tag}.json"
            if completed.exists() and parent.load(completed)["checkpoint_sha256"] == parent.sha(checkpoint_path(block, state)):
                continue
            started = time.perf_counter()
            event("evaluating", block=block, state=state, total_states=100)
            model = restore(block, "raw")
            path = checkpoint_path(block, state)
            if state == "CMA":
                calibrate(model, calibration_batches)
                io.checkpoint(path, {"model": io.cpu_state(model), "block": block, "state": state,
                    "contract_sha256": parent.sha(CONTRACT), "raw_sha256": parent.sha(checkpoint_path(block, "raw"))})
            summary = evaluate(model, "select600", tag)
            if block in EVAL["diagnostic_blocks"]:
                evaluate(model, "scale128", f"phase_{tag}", ["P0_RAW"], phases=True)
                evaluate(model, "scale128", f"W_{tag}", EVAL["W_conditions"])
            receipt = {"block": block, "state": state, "checkpoint_sha256": parent.sha(path), **summary,
                       "seconds": time.perf_counter() - started}
            parent.save(completed, receipt)
            event("evaluation_complete", block=block, state=state, raw_BA=summary["raw"]["BA"],
                  G_BA=summary["G"]["BA"], G_AUC=summary["G"]["AUC"], seconds=receipt["seconds"])
            del model
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("preflight", "train", "evaluate"))
    args = parser.parse_args()
    STUDY.mkdir(parents=True, exist_ok=True)
    lock = STUDY / "queue.lock"
    if lock.exists():
        parent.require(not psutil.pid_exists(parent.load(lock)["pid"]), "V31 is already running")
        lock.unlink()
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(descriptor, "w", encoding="utf8") as stream:
        json.dump({"pid": os.getpid()}, stream)
    try:
        parent.require(torch.cuda.is_available(), "CUDA is required")
        old, _, _, _ = parent.legacy()
        if not CONTRACT.exists():
            parent.require(args.action == "preflight", "Run preflight first")
            parent.require([row["image_id"] for row in old.role("fit6800")] ==
                           [row["image_id"] for row in role("fit6800")], "Training role order changed")
            parent.require(all(Path(path).is_file() for path in PANELS.values()), "Missing development panels")
            preflight()
            parent.save(CONTRACT, {"sources": source_snapshot(), "model": "A_SIGNED", "updates": 8750,
                "authorization": "Implement V31 A", "preflight_sha256": parent.sha(STUDY / "checks/preflight.json")})
        verify_contract()
        if args.action == "train" and train() and evaluate_all():
            event("all_states_evaluated", formal_updates=8750, evaluated_states=100)
        if args.action == "evaluate":
            parent.require(len(parent.load(RUN / "history.json")) == 50, "Training has not finished")
            if evaluate_all():
                event("all_states_evaluated", formal_updates=8750, evaluated_states=100)
    except BaseException as error:
        event("failed", error=repr(error))
        raise
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()

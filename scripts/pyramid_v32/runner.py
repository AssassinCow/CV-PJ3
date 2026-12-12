"""Run the V32 dual-level model under the original F_S protocol."""
import argparse
import copy
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import psutil
import torch

from scripts.cross_scale_v28 import common as parent
from scripts.cross_scale_v28.data import training_loader
from scripts.pyramid_v32.models import Ferret, PyramidFerret, check_initialization


ROOT = parent.ROOT
STUDY = ROOT / "research/pyramid_v32_20261211"
RUN = ROOT / "runs/V32_DUAL_ATT_s17"
CONTRACT = STUDY / "runtime_contract.json"
BLOCKS = 40
STEPS = 175
MICROBATCH = 8
CONDITIONS = ("P0_RAW", "P1_J75", "P2_PRE384", "P3_MID384", "U4", "U6")
PLAN = ROOT / "实验规划/PJ3_v32_双层级残差读出_修订实施方案_20261211.md"


def event(stage, **fields):
    record = {"stage": stage, "pid": os.getpid(),
              "time": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(), **fields}
    parent.save(STUDY / "status.json", record)
    with (STUDY / "events.jsonl").open("a", encoding="utf8") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
    print(json.dumps(record, allow_nan=False), flush=True)


def sources():
    names = ("scripts/architecture_methods_models_v1.py", "scripts/hypotheses_v16/runner.py",
             "scripts/cross_scale_v28/data.py", "scripts/cross_scale_v28/common.py")
    paths = [ROOT / name for name in names]
    paths.extend((Path(__file__).resolve(), Path(__file__).with_name("models.py").resolve(), PLAN))
    paths.extend(parent.ROLES / f"{name}.csv" for name in ("fit6800", "select600", "cal600"))
    return {path.relative_to(ROOT).as_posix(): parent.sha(path) for path in paths}


def checkpoint_path(block, state):
    return RUN / f"checkpoints/{state}/block{block:03d}.pt"


def restore(block, state):
    payload = torch.load(checkpoint_path(block, state), map_location="cpu", weights_only=True)
    parent.require(payload["contract_sha256"] == parent.sha(CONTRACT) and payload["block"] == block
                   and payload["state"] == state, "Checkpoint identity differs")
    model = PyramidFerret().cuda().eval()
    model.load_state_dict(payload["model"], strict=True)
    return model


def optimizer_for(model, lr):
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        (no_decay if name.endswith(".beta") else decay).append(parameter)
    return torch.optim.AdamW([{"params": decay}, {"params": no_decay, "weight_decay": 0.}],
                             lr=lr, weight_decay=1e-4)


def gradient_receipt(model, initial):
    result = {}
    for name, parameter in model.named_parameters():
        if name in initial:
            gradient = parameter.grad
            parent.require(gradient is not None and torch.isfinite(gradient).all(), f"Invalid gradient: {name}")
            result[name] = {"grad": float(gradient.float().norm()),
                            "change": float((parameter.detach() - initial[name]).norm())}
    return result


def preflight():
    old, train_step, _, io = parent.legacy()
    old.setup()
    original = Ferret().cuda()
    rng = torch.get_rng_state()
    old.setup()
    model = PyramidFerret().cuda()
    parent.require(torch.equal(rng, torch.get_rng_state()), "Parent RNG differs")
    sampler, batches = training_loader({"workers": 4})
    sampler.epoch = 0
    iterator = iter(batches)
    batch = next(iterator)
    digest = hashlib.sha256(torch.stack(batch["images"]).numpy().tobytes()).hexdigest()
    reference = parent.load(ROOT / "research/content_condition_v29_20261210/checks/GPU_preflight.json")
    parent.require(digest == reference["first_batch_pixel_sha256"], "First M batch pixels differ")
    inputs = old.base.normalized(torch.stack(batch["images"][:2]).cuda())
    initial_check = check_initialization(original, model, inputs)
    del original
    optimizer = optimizer_for(model, old.rate_for(0))
    initial = {name: parameter.detach().clone() for name, parameter in model.named_parameters()
               if name.startswith(("deep_pool.", "shallow_pool.", "shallow_head."))}
    receipts, times = {}, []
    torch.cuda.reset_peak_memory_stats()
    for index in range(50):
        if index:
            batch = next(iterator)
        if index == 1:
            saved_model = io.cpu_state(model)
            saved_optimizer = copy.deepcopy(optimizer.state_dict())
            saved_rng = io.rng_state()
        started = time.perf_counter()
        result = train_step(model, optimizer, batch, index, microbatch=MICROBATCH)
        times.append(time.perf_counter() - started)
        if index == 1:
            expected = io.cpu_state(model)
            model.load_state_dict(saved_model)
            optimizer.load_state_dict(saved_optimizer)
            io.restore_rng(saved_rng)
            replay = train_step(model, optimizer, batch, index, microbatch=MICROBATCH)
            parent.require(replay["hard_BCE"] == result["hard_BCE"] and all(
                torch.equal(value, expected[name]) for name, value in io.cpu_state(model).items()),
                "Checkpoint replay differed")
        if index < 5 or index + 1 in (10, 25, 50):
            model.eval()
            with torch.inference_mode():
                _, _, deep, shallow = model.evidence(inputs, diagnostics=True)
                activity = {name: dict(zip(("gamma", "entropy", "relative_shift", "score_span"),
                                          [float(value.mean()) for value in stats]))
                            for name, stats in (("deep", deep), ("shallow", shallow))}
            receipts[index + 1] = {"BCE": result["hard_BCE"], "gradients": gradient_receipt(model, initial),
                                   "activity": activity}
            event("preflight_update", update=index + 1, total=50)
    for name, change in receipts[50]["gradients"].items():
        active = sum(receipts[step]["gradients"][name]["grad"] > 0 for step in (10, 25, 50))
        parent.require(active >= 2 and change["change"] > 0, f"Branch did not activate: {name}")
    report = {**initial_check, "first_batch_pixel_sha256": digest, "recovery_exact": True,
              "discarded_updates": 50, "replay_updates": 1, "probes": receipts,
              "average_step_seconds": sum(times) / len(times), "peak_allocated_bytes": torch.cuda.max_memory_allocated()}
    free, total = torch.cuda.mem_get_info()
    report.update(free_cuda_bytes=free, total_cuda_bytes=total)
    parent.save(STUDY / "checks/preflight.json", report)
    parent.save(CONTRACT, {"sources": sources(), "seed": 17, "updates": BLOCKS * STEPS,
                          "preflight_sha256": parent.sha(STUDY / "checks/preflight.json")})
    event("preflight_passed", **{key: value for key, value in report.items() if key != "probes"})


def train():
    old, train_step, _, io = parent.legacy()
    old.setup()
    model = PyramidFerret().cuda()
    optimizer = optimizer_for(model, old.rate_for(0))
    sampler, batches = training_loader({"workers": 4})
    start, history = 0, []
    last = RUN / "last.pt"
    contract_hash = parent.sha(CONTRACT)
    frozen = parent.load(CONTRACT)["sources"]
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=False)
        parent.require(saved["contract_sha256"] == contract_hash, "Resume contract differs")
        start, history = saved["block"], saved["history"]
        parent.require(start * STEPS == saved["global_step"] and len(history) == start, "Resume position differs")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        io.restore_rng(saved["rng"])
        batches.generator.set_state(saved["loader_rng"])
    for block in range(start + 1, BLOCKS + 1):
        parent.require(sources() == frozen, "Frozen dependency changed")
        if (STUDY / "PAUSE").exists():
            event("paused", block=block - 1)
            return False
        sampler.epoch = block - 1
        started = time.perf_counter()
        loss, correct, exposures = 0., 0, []
        for index, batch in enumerate(batches):
            step = (block - 1) * STEPS + index
            parent.require(Counter(batch["labels"].tolist()) == {0.: 16, 1.: 16}, "Batch balance differs")
            result = train_step(model, optimizer, batch, step, microbatch=MICROBATCH)
            loss += result["hard_BCE"]
            correct += int(((result["logits"] >= 0) == (batch["labels"] == 1)).sum())
            exposures.extend({"image_id": identity, "label": int(batch["labels"][slot]), "global_step": step + 1,
                              **{key: batch[key][slot] for key in ("condition", "chain", "scale", "kernel")}}
                             for slot, identity in enumerate(batch["image_ids"]))
            if index % 25 == 0:
                event("training", block=block, update=step + 1, BCE=result["hard_BCE"], lr=old.rate_for(step))
        reference = parent.rows(ROOT / f"runs/V28_A4_CSR_s17/exposure/block{block:03d}.csv")
        parent.require(len(exposures) == 5600 and
                       [{key: str(value) for key, value in row.items()} for row in exposures] == reference,
                       "Original M exposures differ")
        path = checkpoint_path(block, "raw")
        state = io.cpu_state(model)
        io.checkpoint(path, {"model": state, "block": block, "state": "raw", "contract_sha256": contract_hash})
        parent.table(RUN / f"exposure/block{block:03d}.csv", exposures)
        history.append({"block": block, "global_step": block * STEPS, "training_seconds": time.perf_counter() - started,
                        "train_BCE": loss / STEPS, "train_accuracy": correct / 5600, "checkpoint_sha256": parent.sha(path)})
        io.checkpoint(last, {"model": state, "optimizer": optimizer.state_dict(), "block": block,
                            "global_step": block * STEPS, "history": history, "rng": io.rng_state(),
                            "loader_rng": batches.generator.get_state(), "contract_sha256": contract_hash})
        parent.save(RUN / "history.json", history)
        event("training_block_complete", update=block * STEPS, **history[-1])
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("preflight", "train", "evaluate"))
    args = parser.parse_args()
    STUDY.mkdir(parents=True, exist_ok=True)
    lock = STUDY / "queue.lock"
    if lock.exists():
        parent.require(not psutil.pid_exists(parent.load(lock)["pid"]), "V32 is already running")
        lock.unlink()
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(descriptor, "w", encoding="utf8") as stream:
        json.dump({"pid": os.getpid()}, stream)
    try:
        parent.require(torch.cuda.is_available(), "CUDA is required")
        if args.action == "preflight":
            parent.require(not CONTRACT.exists(), "Preflight already frozen")
            preflight()
            return
        parent.require(sources() == parent.load(CONTRACT)["sources"], "Frozen dependency changed")
        if args.action == "train":
            if train():
                event("training_complete", update=BLOCKS * STEPS)
            return
        parent.require(len(parent.load(RUN / "history.json")) == BLOCKS, "Training is incomplete")
        from scripts.pyramid_v32.evaluation import evaluate_and_review
        evaluate_and_review()
    except BaseException as error:
        event("failed", error=repr(error))
        raise
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()

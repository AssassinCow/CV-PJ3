import gzip
import json
import math
import os
import time
import traceback

import numpy as np
import torch
from torch.nn import functional
from torch.utils.data import DataLoader

import debias_v6 as core
from baseline_v4_engine import setup
from canonical95 import run_lock
from debias_v6_data import Blocks, CachedEvaluation, Training, collate, evaluation_items, normalize, prepare_cache, read_rows, require, split_rows
from src import train as legacy
from src.data import file_sha256


ROOT, STATE = core.ROOT, core.STATE


def forward_pairs(model, batch, amp=False):
    labels = batch["labels"].cuda(non_blocking=True)
    values = torch.zeros(len(labels) * 2, device="cuda", dtype=torch.float32)
    for bucket in batch["buckets"].values():
        images = normalize(bucket["images"].cuda(non_blocking=True))
        with torch.autocast("cuda", enabled=amp, dtype=torch.bfloat16):
            logits = torch.cat([model(chunk).reshape(-1).float() for chunk in images.split(32)])
        values = values.index_copy(0, bucket["slots"].cuda(non_blocking=True), logits)
    return values.reshape(len(labels), 2), labels


def js_values(logits):
    distributions = torch.stack((functional.logsigmoid(logits), functional.logsigmoid(-logits)), dim=-1)
    first, second = distributions[:, 0], distributions[:, 1]
    middle = torch.logaddexp(first, second) - math.log(2)
    return (.5 * ((first.exp() * (first - middle)).sum(-1) + (second.exp() * (second - middle)).sum(-1))).clamp_min(0)


def losses(logits, labels, kind, weight):
    bce = functional.binary_cross_entropy_with_logits(logits, labels[:, None].expand_as(logits))
    divergence = js_values(logits)
    correct = (logits.detach() >= 0) == labels[:, None].bool()
    gate = (correct[:, 0] & ~correct[:, 1]).detach()
    auxiliary = (divergence * gate).mean() if kind == "masked_js" else divergence.mean()
    total = bce + weight * auxiliary if kind != "bce" else bce
    return total, bce, divergence.mean(), auxiliary, gate.float().mean()


def evaluate(model, cache):
    dataset = CachedEvaluation(cache)
    generator = torch.Generator().manual_seed(20261124)
    loader = DataLoader(dataset, batch_size=8, num_workers=0, shuffle=False, generator=generator)
    model.eval()
    initial = legacy.state_hash(model)
    rows = []
    with torch.inference_mode():
        for images, indices in loader:
            batch_size, slots = images.shape[:2]
            pixels = normalize(images.flatten(0, 1).cuda())
            values = torch.cat([model(chunk).reshape(-1).float() for chunk in pixels.split(32)]).reshape(batch_size, slots).cpu().numpy()
            require(np.isfinite(values).all(), "Nonfinite evaluation logit")
            for index, logits in zip(indices.tolist(), values):
                item = dataset.items[index]
                valid = logits[:item["valid"]].astype(float)
                mean = float(valid.mean())
                rows.append({"image_id": item["image_id"], "group_id": item["group_id"], "label": item["label"],
                             "condition": item["condition"], "logit": mean, "prediction": int(mean >= 0),
                             "view_count": item["valid"], "view_logits": json.dumps(valid.tolist()),
                             "coordinates": json.dumps(item["coordinates"]), "entry_trace": json.dumps(item["entry_trace"]),
                             "supplemented": item["supplemented"], "source_width": item["source_width"], "source_height": item["source_height"]})
    require(legacy.state_hash(model) == initial, "Evaluation changed model")
    metrics = {}
    for condition in sorted({row["condition"] for row in rows}):
        selected = [row for row in rows if row["condition"] == condition]
        require(len(selected) == len({row["image_id"] for row in selected}), "Duplicate evaluation IDs")
        labels = [row["label"] for row in selected]
        if set(labels) == {-1}:
            continue
        require(set(labels) == {0, 1}, "Main evaluation requires both classes")
        values = legacy.metric_values(labels, [row["logit"] for row in selected])
        values["balanced_accuracy"] = (values["real_recall"] + values["fake_recall"]) / 2
        metrics[condition] = values
    return metrics, rows


def checkpoint_state(config, model, optimizer, records, block, step, wall, generator, initial):
    return {"config": config, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "records": records,
            "block": block, "step": step, "wall_seconds": wall, "rng": legacy.rng_state(),
            "loader_rng": generator.get_state(), "initial_weights_sha256": initial}


def train(config, resume=False, pause_step=None):
    core.validate(config)
    require(pause_step is None or config["diagnostic"], "Only diagnostic runs may pause deliberately")
    directory = ROOT / "runs" / config["run_id"]
    require(not (directory / "result.json").exists(), "Completed run is immutable")
    core.old.legacy_v3.reject_other_gpu_jobs()
    with run_lock(ROOT / "research/gpu_operation"), run_lock(directory):
        try:
            train_locked(config, directory, resume, pause_step)
        except BaseException as error:
            core.atomic_json(directory / "status.json", {"state": "failed", "time": core.now(), "error": repr(error), "traceback": traceback.format_exc()})
            raise


def train_locked(config, directory, resume, pause_step):
    setup(17)
    torch.cuda.reset_peak_memory_stats()
    fitting = split_rows("fit")
    items = evaluation_items()
    if config["diagnostic"]:
        fitting = [row for label in (0, 1) for row in [item for item in fitting if int(item["label"]) == label][:16]]
        chosen = {row["image_id"] for label in (0, 1) for row in [item for item in split_rows("select") if int(item["label"]) == label][:4]}
        items = [item for item in items if item[0]["image_id"] in chosen]
        selected = [row for row in split_rows("select") if row["image_id"] in chosen]
        items = [(row, condition) for condition in core.SELECTION for row in selected]
    cache = prepare_cache(config["entry"], items, "diagnostic" if config["diagnostic"] else "select")
    model = core.build().cuda()
    initial = legacy.state_hash(model)
    require(initial == core.load_json(ROOT / "runs/V5_main_R1_s17/environment.json")["initial_weights_sha256"], "Random initialization changed")
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.0001)
    generator = torch.Generator().manual_seed(10017)
    block_start_index, step, wall_offset, records = 0, 0, 0., []
    if resume:
        saved = torch.load(directory / "last.pt", map_location="cpu", weights_only=False)
        require(saved["config"] == config and saved["initial_weights_sha256"] == initial, "Recovery identity changed")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        legacy.restore_rng(saved["rng"])
        generator.set_state(saved["loader_rng"])
        block_start_index, step, wall_offset, records = saved["block"], saved["step"], saved["wall_seconds"], saved["records"]
        del saved
    else:
        require(not (directory / "config.json").exists(), "Existing run needs resume")
        core.immutable_json(directory / "config.json", config)
        core.immutable_json(directory / "environment.json", {"time": core.now(), "initial_weights_sha256": initial,
                            "parameters": sum(parameter.numel() for parameter in model.parameters()), "fit_images": len(fitting),
                            "select_images": len({row["image_id"] for row, condition in items if condition == "identity"}),
                            "pretrained_weights": False, "evaluation_cache": str(cache.relative_to(ROOT)), "runtime": config["runtime"]})
        for name, expected in config["dependencies"].items():
            require(file_sha256(ROOT / name) == expected, "Source changed before snapshot")
            core.atomic_bytes(directory / "source_snapshot" / name, (ROOT / name).read_bytes())
    core.atomic_bytes(directory / "metrics.jsonl", "".join(json.dumps(row) + "\n" for row in records).encode())
    sampler = Blocks(fitting, 0, config["augmentation"], config["block_steps"])
    loader = DataLoader(Training(fitting, config), batch_sampler=sampler, num_workers=config["workers"],
                        persistent_workers=config["workers"] > 0, pin_memory=True, collate_fn=collate, generator=generator)
    started = time.monotonic()
    last_status = 0.
    print(json.dumps({"event": "start", "run_id": config["run_id"], "recovery_step": step}), flush=True)
    for block in range(block_start_index, config["steps"] // config["block_steps"]):
        sampler.block = block
        model.train()
        totals = {name: 0. for name in ("loss", "bce", "js", "auxiliary", "gate", "correct", "originals")}
        seen, traces, sizes = set(), [], {}
        weight = .5 * min(1, max(0, (block + 1 - 5) / 10))
        block_started = time.monotonic()
        for batch in loader:
            if step < config["warmup_steps"]:
                rate = .0003 * (step + 1) / config["warmup_steps"]
            else:
                progress = (step - config["warmup_steps"]) / max(1, config["steps"] - config["warmup_steps"])
                rate = .000001 + .5 * (.0003 - .000001) * (1 + math.cos(math.pi * progress))
            for group in optimizer.param_groups:
                group["lr"] = rate
            optimizer.zero_grad(set_to_none=True)
            logits, labels = forward_pairs(model, batch, True)
            loss, bce, divergence, auxiliary, gate = losses(logits, labels, config["loss"], weight)
            require(torch.isfinite(loss).item(), "Nonfinite training objective")
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            count = len(labels)
            for name, value in (("loss", loss), ("bce", bce), ("js", divergence), ("auxiliary", auxiliary), ("gate", gate)):
                totals[name] += float(value.detach()) * count
            totals["correct"] += int(((logits.detach().mean(1) >= 0) == labels.bool()).sum())
            totals["originals"] += count
            seen.update(batch["image_ids"])
            traces.extend(batch["trace"])
            for side, bucket in batch["buckets"].items():
                sizes[str(side)] = sizes.get(str(side), 0) + len(bucket["slots"])
            if time.monotonic() - last_status >= 60:
                core.atomic_json(directory / "status.json", {"state": "running", "phase": "train", "step": step,
                                 "total_steps": config["steps"], "loss": float(loss.detach()), "gradient_norm": float(gradient), "pid": os.getpid(), "time": core.now()})
                last_status = time.monotonic()
        metrics, selection = None, None
        if step % config["eval_steps"] == 0 or step == config["steps"]:
            core.atomic_json(directory / "status.json", {"state": "running", "phase": "validation", "step": step, "pid": os.getpid(), "time": core.now()})
            metrics, predictions = evaluate(model, cache)
            selection = core.summary(metrics)
            path = directory / "checkpoints" / f"step_{step:06d}.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            legacy.atomic_checkpoint(path, {"config": config, "step": step, "model": model.state_dict(), "metrics": metrics, "selection": selection})
            core.write_csv(path.with_suffix(".csv"), predictions)
        trace_path = directory / "processing_traces" / f"block_{block + 1:03d}.jsonl.gz"
        core.atomic_bytes(trace_path, gzip.compress("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in traces).encode(), mtime=0))
        wall = wall_offset + time.monotonic() - started
        record = {"time": core.now(), "block": block + 1, "step": step, "train_loss": totals["loss"] / totals["originals"],
                  "train_bce": totals["bce"] / totals["originals"], "train_js": totals["js"] / totals["originals"],
                  "train_auxiliary": totals["auxiliary"] / totals["originals"], "gate_fraction": totals["gate"] / totals["originals"],
                  "train_accuracy": totals["correct"] / totals["originals"], "train_images": int(totals["originals"]),
                  "train_views": int(totals["originals"]) * 2, "unique_images": len(seen), "view_sizes": sizes,
                  "js_weight": weight if config["loss"] != "bce" else 0., "learning_rate": rate,
                  "metrics": metrics, "selection": selection, "processing_trace_sha256": file_sha256(trace_path),
                  "block_seconds": time.monotonic() - block_started, "wall_seconds": wall,
                  "peak_allocated_MB": torch.cuda.max_memory_allocated() / 2**20, **sampler.fingerprints()}
        records.append(record)
        legacy.atomic_checkpoint(directory / "last.pt", checkpoint_state(config, model, optimizer, records, block + 1, step, wall, generator, initial))
        core.atomic_bytes(directory / "metrics.jsonl", "".join(json.dumps(row) + "\n" for row in records).encode())
        core.atomic_json(directory / "status.json", {"state": "running", "phase": "block_complete", "step": step,
                         "block": block + 1, "selection": selection, "time": core.now(), "pid": os.getpid()})
        print(json.dumps(record), flush=True)
        if pause_step == step:
            core.atomic_json(directory / "status.json", {"state": "diagnostic_paused", "step": step})
            return
    selected = max([record for record in records if record["selection"] is not None], key=core.rank)
    result = {"state": "completed", "time": core.now(), "run_id": config["run_id"], "step": step,
              "selected_step": selected["step"], "selection": selected["selection"], "metrics": selected["metrics"],
              "initial_weights_sha256": initial, "config_sha256": core.digest(config), "dependencies": core.dependencies(),
              "checkpoint_sha256": file_sha256(directory / "checkpoints" / f"step_{selected['step']:06d}.pt"),
              "wall_seconds": wall, "fit_images": len(fitting), "test_fitting": False, "new_confirm_for_selection": False}
    core.validate(config)
    core.immutable_json(directory / "result.json", result)
    core.atomic_json(directory / "status.json", result)
    print(json.dumps({"event": "completed", "run_id": config["run_id"], "selection": selected["selection"]}), flush=True)


def load_run(run_id, step=None):
    directory = ROOT / "runs" / run_id
    config = core.load_json(directory / "config.json")
    core.validate(config)
    result = core.load_json(directory / "result.json")
    step = result["selected_step"] if step is None else step
    path = directory / "checkpoints" / f"step_{step:06d}.pt"
    if step == result["selected_step"]:
        require(file_sha256(path) == result["checkpoint_sha256"], "Selected weight identity differs")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    require(checkpoint["config"] == config and checkpoint["step"] == step, "Checkpoint configuration differs")
    model = core.build().cuda()
    model.load_state_dict(checkpoint["model"])
    return model, config, result


def audit_predictions(path, expected_metrics):
    from sklearn.metrics import roc_auc_score
    rows = read_rows(path)
    seen = set()
    for row in rows:
        key = row["condition"], row["image_id"]
        require(key not in seen, "Repeated original-condition row")
        seen.add(key)
        values = np.asarray(json.loads(row["view_logits"]), dtype=float)
        require(np.isfinite(values).all() and len(values) == int(row["view_count"]) == len(json.loads(row["coordinates"])), "Invalid valid-view output")
        require(abs(float(values.mean()) - float(row["logit"])) < 1e-12, "Image mean logit differs")
        require(int(row["prediction"]) == int(float(row["logit"]) >= 0), "Prediction sign differs")
    for condition, expected in expected_metrics.items():
        selected = [row for row in rows if row["condition"] == condition]
        labels = np.asarray([int(row["label"]) for row in selected])
        logits = np.asarray([float(row["logit"]) for row in selected])
        correct = (logits >= 0) == labels
        actual = {"accuracy": float(correct.mean()), "bce": float((np.logaddexp(0, logits) - labels * logits).mean()),
                  "real_recall": float(correct[labels == 0].mean()), "fake_recall": float(correct[labels == 1].mean()),
                  "auc": float(roc_auc_score(labels, logits)), "images": len(selected)}
        actual["balanced_accuracy"] = (actual["real_recall"] + actual["fake_recall"]) / 2
        require(set(actual) == set(expected) and all(abs(value - expected[name]) < 1e-12 for name, value in actual.items()), "Independent metrics differ")
    return rows


def audit_run(run_id, forward=False):
    directory = ROOT / "runs" / run_id
    config = core.load_json(directory / "config.json")
    core.validate(config)
    result = core.load_json(directory / "result.json")
    records = [json.loads(line) for line in (directory / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    manifest = {row["image_id"]: row for row in split_rows("select")}
    stress = {row["image_id"] for row in read_rows(STATE / "splits/main_stress.csv")}
    fitting_count = core.load_json(directory / "environment.json")["fit_images"]
    evaluated = []
    for block, record in enumerate(records, 1):
        require(record["block"] == block and record["step"] == block * config["block_steps"], "Step progression changed")
        require(record["train_images"] == config["block_steps"] * 32 and record["train_views"] == record["train_images"] * 2, "Exposure mismatch")
        require(record["unique_images"] == fitting_count, "Training block omitted images")
        require(record["treatment_counts_each_class"][0] == record["treatment_counts_each_class"][1], "Class treatment quotas differ")
        require(sum(record["view_sizes"].values()) == record["train_views"], "Bucket exposure differs")
        if record["metrics"] is None:
            continue
        path = directory / "checkpoints" / f"step_{record['step']:06d}.csv"
        rows = audit_predictions(path, record["metrics"])
        for condition in core.SELECTION:
            subset = [row for row in rows if row["condition"] == condition]
            expected = set(manifest) if condition == "identity" else stress
            if config["diagnostic"]:
                expected = {row["image_id"] for row in subset}
            require({row["image_id"] for row in subset} == expected and len(subset) == len(expected), "Selection coverage differs")
        require(all(row["label"] == manifest[row["image_id"]]["label"] and row["group_id"] == manifest[row["image_id"]]["group_id"] for row in rows), "Wrong label or group")
        require(core.summary(record["metrics"]) == record["selection"], "Selection arithmetic changed")
        evaluated.append(record)
    require(records[-1]["step"] == config["steps"] and max(evaluated, key=core.rank)["step"] == result["selected_step"], "Final checkpoint ranking differs")
    replays = []
    if forward:
        with run_lock(ROOT / "research/gpu_operation"):
            for step in sorted({result["selected_step"], config["steps"]}):
                setup(17)
                model, config, result = load_run(run_id, step)
                cache = ROOT / core.load_json(directory / "environment.json")["evaluation_cache"]
                metrics, predictions = evaluate(model, cache)
                checkpoint = torch.load(directory / "checkpoints" / f"step_{step:06d}.pt", map_location="cpu", weights_only=False)
                require(metrics == checkpoint["metrics"], "Independent forward metrics differ")
                saved = {(row["condition"], row["image_id"]): row for row in read_rows(directory / "checkpoints" / f"step_{step:06d}.csv")}
                difference = max(abs(float(row["logit"]) - float(saved[(row["condition"], row["image_id"])]["logit"])) for row in predictions)
                require(difference <= 1e-6, "Independent forward predictions differ")
                replays.append({"step": step, "maximum_image_logit_difference": difference, "metrics_exact": True})
                del model, checkpoint
                torch.cuda.empty_cache()
    receipt = {"time": core.now(), "run_id": run_id, "passed": True, "evaluation_points": len(evaluated),
               "forward_replays": replays, "result_sha256": file_sha256(directory / "result.json"), "dependencies": core.dependencies()}
    path = STATE / "audits" / f"{run_id}{'_forward' if forward else ''}.json"
    core.atomic_json(path, receipt)
    return receipt

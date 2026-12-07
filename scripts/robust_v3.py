import argparse
from contextlib import contextmanager
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import sys
import time
import traceback
import uuid

import numpy as np
from PIL import __version__ as pillow_version, features
import psutil
import torch
from torch import nn
from torch.nn import functional
from torch.utils.data import DataLoader
import torchvision


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from canonical95 import run_lock
from src import train as legacy
from src.data import file_sha256, read_split
from src.matching import StructureDescriptor, normalized_descriptors, pairing_loss
from src.models import build_model
from robust_v3_data import AUGMENTATIONS, CONDITIONS, ENTRIES, HOLDOUT, SELECTION, DualDataset, EvaluationDataset, TreatmentSampler, collate_evaluation, collate_training, normalize, require


PROTOCOL = ROOT / "research/robust_v3/protocol.json"
MANIFEST = ROOT / "splits/manifest.csv"
FREEZE = ROOT / "research/robust_v3/frozen_decision.json"
METRICS = ("accuracy", "bce", "auc", "real_recall", "fake_recall")


def now():
    return legacy.now()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def atomic_bytes(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    for attempt in range(4):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 3:
                raise
            time.sleep(0.1 * (attempt + 1))


def atomic_json(path, value):
    atomic_bytes(path, json_bytes(value))


def immutable_json(path, value):
    require(not Path(path).exists(), f"Immutable result exists: {path}")
    atomic_json(path, value)


def append_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def dependencies():
    paths = [Path(__file__), ROOT / "scripts/robust_v3_data.py", ROOT / "scripts/canonical95.py", PROTOCOL, MANIFEST]
    paths += sorted((ROOT / "src").rglob("*.py"))
    return {str(path.relative_to(ROOT)): file_sha256(path) for path in paths}


def runtime():
    return {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
            "torchvision": torchvision.__version__, "cuda": torch.version.cuda, "numpy": np.__version__,
            "pillow": pillow_version, "libjpeg": features.version_codec("jpg"),
            "libjpeg_turbo": features.version_feature("libjpeg_turbo")}


def digest(value):
    return hashlib.sha256(json_bytes(value)).hexdigest()


def config_for(run_id, model="npr", entry="raw", augmentation="none", norm="default", loss="bce", seed=17, diagnostic=False, purpose="development", stop_epoch=None):
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", run_id), "Unsafe run ID")
    require(model in {"npr", "freqnet", "swin_t"} and entry in ENTRIES and augmentation in AUGMENTATIONS, "Unknown recipe")
    require(norm in {"default", "group32"} and (norm == "default" or model == "npr"), "GN is NPR-only")
    require(loss in {"bce", "js", "rank_random", "rank_matched", "js_rank_random", "js_rank_matched"}, "Unknown loss")
    require(seed in {17, 29, 43}, "Unregistered seed")
    require(purpose in {"development", "final"}, "Unknown purpose")
    config = {"schema": "pj3-robust-v3", "run_id": run_id, "model": model, "entry": entry,
              "augmentation": augmentation, "norm": norm, "loss": loss, "seed": seed,
              "epochs": 2 if diagnostic else 150, "stop_epoch": stop_epoch or (2 if diagnostic else 150),
              "batch_size": 32, "views": 2, "eval_interval": 1 if diagnostic else 5,
              "warmup_epochs": 0 if diagnostic else (10 if model == "swin_t" else 5),
              "learning_rate": 1e-4 if model == "swin_t" else 3e-4, "minimum_learning_rate": 1e-6,
              "weight_decay": 0.05 if model == "swin_t" else 1e-4,
              "input_mode": "global" if model == "swin_t" else "native",
              "input_size": 256 if model == "swin_t" else 128, "num_workers": 0 if diagnostic else 4,
              "torch_threads": 8, "amp": True, "amp_dtype": "bfloat16", "gradient_clip": 10,
              "eval_batch_images": 16, "eval_forward_batch": 64, "diagnostic": diagnostic,
              "purpose": purpose, "freeze_sha256": file_sha256(FREEZE) if purpose == "final" else None,
              "dependencies": dependencies(), "runtime": runtime()}
    require(1 <= config["stop_epoch"] <= config["epochs"], "Invalid stopping epoch")
    return config


def validate_config(config):
    expected = config_for(config["run_id"], config["model"], config["entry"], config["augmentation"],
                          config["norm"], config["loss"], config["seed"], config["diagnostic"], config["purpose"], config["stop_epoch"])
    require(config == expected, "Frozen recipe, runtime or implementation changed")
    if config["purpose"] == "final":
        frozen = load_json(FREEZE)
        require(frozen["protocol_sha256"] == file_sha256(PROTOCOL), "Final freeze differs")
        recipe = recipe_key(config)
        allowed = [item for item in frozen["selected_recipes"] if recipe_key(item["config"]) == recipe]
        require(len(allowed) == 1 and config["stop_epoch"] == allowed[0]["final_epoch"], "Unregistered final recipe/epoch")
    return config


def recipe_key(config):
    return tuple(config[key] for key in ("model", "entry", "augmentation", "norm", "loss"))


def write_config(config):
    path = ROOT / "configs/robust_v3" / f"{config['run_id']}.json"
    if path.exists():
        require(load_json(path) == config, "Existing config differs")
    else:
        immutable_json(path, config)
    return path


def reject_other_gpu_jobs():
    names = {"robust_v3.py", "canonical95_v2.py", "canonical95.py", "mixed_encoding.py", "consistent_inputs.py", "robust_v3_checks.py"}
    evaluators = {"evaluate_dev.py", "evaluate_audit.py", "evaluate_bn_canonical.py", "credibility_replay.py", "credibility_dynamic_controls.py"}
    blocked = []
    for process in psutil.process_iter(["pid", "name"]):
        if process.pid == os.getpid() or "python" not in (process.info["name"] or "").lower():
            continue
        try:
            command = [part.replace("\\", "/").lower() for part in process.cmdline()]
            scripts = {Path(part).name for part in command}
            active = "src.train" in command or "train.py" in scripts or bool(scripts & evaluators)
            active |= bool(scripts & names) and bool(set(command) & {"train", "evaluate", "predict", "gpu"})
            if active:
                blocked.append(process.pid)
        except psutil.NoSuchProcess:
            continue
    require(not blocked, f"GPU operation conflicts with PIDs{blocked}")


def build(config):
    model = build_model(config["model"])
    if config["norm"] == "group32":
        def replace(module):
            for name, child in list(module.named_children()):
                if isinstance(child, nn.BatchNorm2d):
                    replacement = nn.GroupNorm(32, child.num_features, eps=child.eps, affine=child.affine)
                    if child.affine:
                        replacement.weight.data.copy_(child.weight.data)
                        replacement.bias.data.copy_(child.bias.data)
                    setattr(module, name, replacement)
                else:
                    replace(child)
        replace(model)
    return model


def setup(seed, threads=8):
    legacy.seed_everything(seed)
    torch.set_num_threads(threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = True
    require(torch.cuda.is_available(), "CUDA required")


def split_rows(split, config=None):
    if split in {"train", "dev"}:
        rows = read_split(MANIFEST, split)
    else:
        require(FREEZE.exists(), "Audit/final/test require immutable development freeze")
        frozen = load_json(FREEZE)
        require(frozen["protocol_sha256"] == file_sha256(PROTOCOL) and frozen["manifest_sha256"] == file_sha256(MANIFEST), "Freeze identity differs")
        with MANIFEST.open(encoding="utf-8-sig", newline="") as handle:
            all_rows = list(csv.DictReader(handle))
        if split == "all_labelled":
            require(config and config["purpose"] == "final", "All-labelled training is final-only")
            rows = all_rows
        else:
            require(split == "audit", "Unknown split")
            rows = [row for row in all_rows if row["split"] == "audit"]
            require(len(rows) == 1200 and not any(str(row["previously_explored"]).lower() in {"1", "true"} for row in rows), "Audit manifest differs")
    if config and config["diagnostic"]:
        count = 64 if split == "train" else 16
        rows = [row for label in (0, 1) for row in [item for item in rows if int(item["label"]) == label][:count]]
    require(len({row["image_id"] for row in rows}) == len(rows), "Duplicate image IDs")
    return rows


def evaluation_loader(rows, config, conditions=CONDITIONS, purpose="dev", center_only=False):
    dataset = EvaluationDataset(ROOT, rows, config, conditions, purpose, center_only)
    generator = torch.Generator().manual_seed(config["seed"] + 20000)
    loader = DataLoader(dataset, batch_size=config["eval_batch_images"], shuffle=False,
                        num_workers=config["num_workers"], persistent_workers=config["num_workers"] > 0,
                        pin_memory=True, collate_fn=collate_evaluation, generator=generator)
    return loader, generator


def suite_summary(metrics):
    require(all(condition in metrics for condition in SELECTION), "Incomplete selection suite")
    counts = [metrics[condition]["images"] for condition in SELECTION]
    require(len(set(counts)) == 1, "Conditions require identical original-image counts")
    correct = sum(round(metrics[condition]["accuracy"] * metrics[condition]["images"]) for condition in SELECTION)
    return {"robust_accuracy": correct / sum(counts),
            "robust_bce": float(np.mean([metrics[condition]["bce"] for condition in SELECTION])),
            "worst_accuracy": min(metrics[condition]["accuracy"] for condition in SELECTION),
            "identity_accuracy": metrics["identity"]["accuracy"]}


def evaluate_model(model, loader, config):
    model.eval()
    before = legacy.state_hash(model)
    predictions = []
    with torch.inference_mode():
        for batch in loader:
            images = normalize(batch["images"].to("cuda", non_blocking=True))
            outputs = []
            for start in range(0, len(images), config["eval_forward_batch"]):
                with torch.autocast("cuda", enabled=config["amp"], dtype=torch.bfloat16):
                    outputs.append(model(images[start:start + config["eval_forward_batch"]]).float().reshape(-1))
            view_logits = torch.cat(outputs)
            logits = torch.zeros(len(batch["labels"]), device="cuda")
            logits.index_add_(0, batch["owners"].to("cuda"), view_logits)
            logits /= batch["counts"].to("cuda")
            for index, logit in enumerate(logits.cpu().tolist()):
                require(math.isfinite(logit), "Nonfinite evaluation logit")
                predictions.append({"image_id": batch["image_ids"][index], "group_id": batch["group_ids"][index],
                                    "condition": batch["conditions"][index], "label": batch["labels"][index],
                                    "logit": logit, "prediction": int(logit >= 0), "view_count": int(batch["counts"][index])})
    require(before == legacy.state_hash(model), "Evaluation changed parameters or BN buffers")
    metrics = {}
    for condition in loader.dataset.conditions:
        rows = [row for row in predictions if row["condition"] == condition]
        require(len(rows) == len(loader.dataset.rows) and len({row["image_id"] for row in rows}) == len(rows), "Prediction coverage differs")
        if rows[0]["label"] != -1:
            metrics[condition] = legacy.metric_values([row["label"] for row in rows], [row["logit"] for row in rows])
    return metrics, predictions


def js_divergence(logits):
    distributions = torch.stack([functional.logsigmoid(logits), functional.logsigmoid(-logits)], dim=-1)
    first, second = distributions[:, 0], distributions[:, 1]
    middle = torch.logaddexp(first, second) - math.log(2)
    return (0.5 * ((first.exp() * (first - middle)).sum(-1) + (second.exp() * (second - middle)).sum(-1))).clamp_min(0).mean()


def js_weight(epoch):
    return 0.5 * min(1, max(0, (epoch - 5) / 10))


def descriptor_statistics(config, rows, directory):
    path = directory / "descriptor_stats.pt"
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=False)
        require(saved["config_sha256"] == digest(config), "Descriptor identity differs")
        return saved
    loader, _ = evaluation_loader(rows, config, ("identity",), "descriptor", True)
    descriptor = StructureDescriptor(config["input_size"]).to("cuda")
    values = []
    with torch.inference_mode():
        for batch in loader:
            values.append(descriptor(batch["images"].to("cuda")).cpu())
    matrix = torch.cat(values)
    statistics = {"mean": matrix.mean(0), "std": matrix.std(0).clamp_min(1e-4),
                  "images": len(matrix), "config_sha256": digest(config), "train_only": True}
    legacy.atomic_checkpoint(path, statistics)
    return statistics


class DeliberatePause(Exception):
    pass


def saved_checkpoint(config, model, best, best_state, best_predictions, optimizer, scaler, epoch, global_step,
                     training_generator, validation_generator, record, wall_seconds, initial_hash):
    return {"config": config, "config_sha256": digest(config), "model": model.state_dict(), "best": best,
            "best_model": best_state, "best_predictions": best_predictions, "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(), "epoch": epoch, "global_step": global_step, "rng": legacy.rng_state(),
            "training_generator": training_generator.get_state(),
            "validation_generator": validation_generator.get_state() if validation_generator is not None else None,
            "record": record, "wall_seconds": wall_seconds, "initial_weights_sha256": initial_hash}


def save_best(directory, config, best, state, predictions):
    if best is None:
        return
    legacy.atomic_checkpoint(directory / "best.pt", {"config": config, "config_sha256": digest(config), "model": state, "best": best})
    legacy.write_predictions(directory / "predictions_dev.csv", predictions)


def train(config_path, resume=False, pause_after_epoch=None):
    config = validate_config(load_json(config_path))
    require(pause_after_epoch is None or config["diagnostic"], "Pause is diagnostic-only")
    directory = ROOT / "runs" / config["run_id"]
    require(not directory.exists() or resume, "Existing run requires exact resume")
    reject_other_gpu_jobs()
    with run_lock(ROOT / "research/gpu_operation"), run_lock(directory):
        reject_other_gpu_jobs()
        require(not (directory / "result.json").exists(), "Completed run is immutable")
        try:
            return train_locked(config, directory, resume, pause_after_epoch)
        except DeliberatePause:
            atomic_json(directory / "status.json", {"state": "diagnostic_paused", "time": now()})
            return 75
        except BaseException as error:
            atomic_json(directory / "error.json", {"error": repr(error), "traceback": traceback.format_exc(), "time": now()})
            atomic_json(directory / "status.json", {"state": "failed", "error": repr(error), "time": now()})
            raise


def train_locked(config, directory, resume, pause_after_epoch):
    setup(config["seed"], config["torch_threads"])
    final = config["purpose"] == "final"
    training_rows = split_rows("all_labelled" if final else "train", config)
    validation_rows = [] if final else split_rows("dev", config)
    model = build(config).to("cuda")
    initial_hash = legacy.state_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    sampler = TreatmentSampler(training_rows, config["batch_size"], config["seed"], config["augmentation"])
    training_generator = torch.Generator().manual_seed(config["seed"] + 10000)
    training_loader = DataLoader(DualDataset(ROOT, training_rows, config), batch_sampler=sampler,
                                 num_workers=config["num_workers"], persistent_workers=config["num_workers"] > 0,
                                 pin_memory=True, collate_fn=collate_training, generator=training_generator)
    validation_loader, validation_generator = (None, None) if final else evaluation_loader(validation_rows, config)
    rank = "rank" in config["loss"]
    descriptor = StructureDescriptor(config["input_size"]).to("cuda") if rank else None
    statistics = descriptor_statistics(config, training_rows, directory) if rank else None
    start_epoch, global_step, wall_offset = 0, 0, 0
    best, best_state, best_predictions = None, None, None
    if resume:
        saved = torch.load(directory / "last.pt", map_location="cpu", weights_only=False)
        require(saved["config"] == config and saved["config_sha256"] == digest(config), "Resume identity mismatch")
        require(saved["initial_weights_sha256"] == initial_hash, "Resume initialization differs")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        legacy.restore_rng(saved["rng"])
        training_generator.set_state(saved["training_generator"])
        if validation_generator is not None:
            validation_generator.set_state(saved["validation_generator"])
        start_epoch, global_step, wall_offset = saved["epoch"], saved["global_step"], saved["wall_seconds"]
        best, best_state, best_predictions = saved["best"], saved["best_model"], saved["best_predictions"]
        existing = {}
        if (directory / "metrics.jsonl").exists():
            for line in (directory / "metrics.jsonl").read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                    if row["epoch"] <= start_epoch:
                        existing[row["epoch"]] = row
                except json.JSONDecodeError:
                    pass
        existing[start_epoch] = saved["record"]
        atomic_bytes(directory / "metrics.jsonl", ("\n".join(json.dumps(existing[epoch], ensure_ascii=False) for epoch in sorted(existing)) + "\n").encode("utf-8"))
        save_best(directory, config, best, best_state, best_predictions)
    else:
        immutable_json(directory / "config.json", config)
        immutable_json(directory / "environment.json", {"runtime": runtime(), "config_sha256": digest(config),
                       "initial_weights_sha256": initial_hash, "train_images": len(training_rows), "dev_images": len(validation_rows),
                       "parameters": sum(parameter.numel() for parameter in model.parameters()), "pretrained_weights": None,
                       "gpu": torch.cuda.get_device_name(0), "time": now(), "dependencies": config["dependencies"]})
        snapshot = directory / "source_snapshot"
        for name, checksum in config["dependencies"].items():
            path = ROOT / name
            require(file_sha256(path) == checksum, "Source changed before snapshot")
            atomic_bytes(snapshot / name.replace("\\", "/"), path.read_bytes())
    print(json.dumps({"event": "start", "run_id": config["run_id"], "config_sha256": digest(config), "resume_epoch": start_epoch}), flush=True)
    started, last_heartbeat = time.monotonic(), 0
    total_steps = config["epochs"] * len(sampler)
    for epoch_index in range(start_epoch, config["stop_epoch"]):
        epoch = epoch_index + 1
        sampler.epoch = epoch_index
        model.train()
        torch.cuda.reset_peak_memory_stats()
        epoch_started = time.monotonic()
        totals = {"bce": 0.0, "js": 0.0, "rank": 0.0, "loss": 0.0, "correct": 0, "images": 0, "pair_distance": 0.0}
        for batch_index, batch in enumerate(training_loader):
            rate = legacy.learning_rate(config, global_step, total_steps, config["warmup_epochs"] * len(sampler))
            for group in optimizer.param_groups:
                group["lr"] = rate
            images = batch["images"].to("cuda", non_blocking=True)
            labels = batch["labels"].to("cuda", non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=config["amp"], dtype=torch.bfloat16):
                logits = model(normalize(images.flatten(0, 1))).reshape(len(labels), 2).float()
            bce = functional.binary_cross_entropy_with_logits(logits, labels[:, None].expand_as(logits))
            js = js_divergence(logits) if "js" in config["loss"] else torch.zeros((), device="cuda")
            rank_loss, pair_distance = torch.zeros((), device="cuda"), 0.0
            if rank:
                with torch.no_grad():
                    descriptors = normalized_descriptors(descriptor(images[:, 0]), statistics)
                rank_loss, pair_distance = pairing_loss(logits.mean(1), labels, descriptors,
                                                        "matched" if "matched" in config["loss"] else "random",
                                                        config["seed"], epoch_index, batch_index, 0)
            loss = bce + js_weight(epoch) * js + 0.1 * rank_loss
            require(torch.isfinite(loss).item(), "Nonfinite loss")
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            global_step += 1
            count = len(labels)
            for name, value in (("bce", bce), ("js", js), ("rank", rank_loss), ("loss", loss)):
                totals[name] += float(value.detach()) * count
            totals["correct"] += int(((logits.detach().mean(1) >= 0) == labels.bool()).sum())
            totals["images"] += count
            totals["pair_distance"] += pair_distance
            if time.monotonic() - last_heartbeat >= 60:
                atomic_json(directory / "status.json", {"state": "running", "phase": "train", "run_id": config["run_id"],
                            "epoch": epoch, "batch": batch_index + 1, "batches": len(sampler), "pid": os.getpid(),
                            "loss": float(loss.detach()), "gradient_norm": float(gradient), "best": best, "updated_at": now()})
                last_heartbeat = time.monotonic()
        metrics, predictions, selection = None, None, None
        eligible = not final and (epoch % config["eval_interval"] == 0 or epoch == config["stop_epoch"])
        if eligible:
            atomic_json(directory / "status.json", {"state": "running", "phase": "validation", "epoch": epoch, "pid": os.getpid(), "updated_at": now(), "best": best})
            metrics, predictions = evaluate_model(model, validation_loader, config)
            selection = suite_summary(metrics)
            improved = best is None or selection["robust_accuracy"] > best["robust_accuracy"] or (
                selection["robust_accuracy"] == best["robust_accuracy"] and selection["robust_bce"] < best["robust_bce"])
            if improved:
                best = {**selection, "epoch": epoch, "conditions": metrics}
                best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
                best_predictions = predictions
        wall_seconds = wall_offset + time.monotonic() - started
        record = {"run_id": config["run_id"], "epoch": epoch, "timestamp": now(),
                  **{f"train_{key}": totals[key] / totals["images"] for key in ("bce", "js", "rank", "loss")},
                  "train_accuracy": totals["correct"] / totals["images"], "train_images": totals["images"],
                  "train_views": 2 * totals["images"], "js_weight": js_weight(epoch) if "js" in config["loss"] else 0,
                  "pair_distance": totals["pair_distance"] / len(sampler), "dev": metrics, "selection": selection,
                  "best_epoch": best["epoch"] if best else None, "learning_rate": rate,
                  "sample_order_sha256": sampler.fingerprint(), "treatment_sha256": sampler.treatment_fingerprint(),
                  "epoch_seconds": time.monotonic() - epoch_started, "wall_seconds": wall_seconds,
                  "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024**3}
        saved = saved_checkpoint(config, model, best, best_state, best_predictions, optimizer, scaler, epoch, global_step,
                                 training_generator, validation_generator, record, wall_seconds, initial_hash)
        legacy.atomic_checkpoint(directory / "last.pt", saved)
        if pause_after_epoch == epoch:
            raise DeliberatePause()
        if eligible:
            save_best(directory, config, best, best_state, best_predictions)
        append_json(directory / "metrics.jsonl", record)
        atomic_json(directory / "status.json", {"state": "running", "phase": "epoch_complete", "epoch": epoch,
                    "run_id": config["run_id"], "pid": os.getpid(), "updated_at": now(), "best": best,
                    "wall_seconds": wall_seconds, "last_epoch_seconds": record["epoch_seconds"]})
        print(json.dumps(record, ensure_ascii=False), flush=True)
    if final:
        legacy.atomic_checkpoint(directory / "final.pt", {"config": config, "config_sha256": digest(config),
                                "model": model.state_dict(), "epoch": config["stop_epoch"]})
    else:
        save_best(directory, config, best, best_state, best_predictions)
    validate_config(config)
    result = {"state": "completed", "run_id": config["run_id"], "config_sha256": digest(config),
              "best": best, "epochs": config["stop_epoch"], "wall_seconds": wall_offset + time.monotonic() - started,
              "purpose": config["purpose"], "dependencies": dependencies(), "finished_at": now(),
              "audit_or_test_used_for_development": False}
    immutable_json(directory / "result.json", result)
    atomic_json(directory / "status.json", result)
    print(json.dumps({"event": "completed", "run_id": config["run_id"], "best": best, "seconds": result["wall_seconds"]}), flush=True)
    return 0


def read_predictions(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for name in ("label", "prediction", "view_count"):
            row[name] = int(row[name])
        row["logit"] = float(row["logit"])
    return rows


def compare_prediction_rows(actual, expected):
    key = lambda row: (row["condition"], row["image_id"])
    expected_map = {key(row): row for row in expected}
    require(len(actual) == len(expected_map) == len(expected), "Replay coverage differs")
    require({key(row) for row in actual} == set(expected_map), "Replay IDs differ")
    differences = []
    for row in actual:
        reference = expected_map[key(row)]
        require(all(row[name] == reference[name] for name in ("label", "prediction", "view_count", "group_id")), "Replay decisions/metadata differ")
        require(np.isclose(row["logit"], reference["logit"], rtol=1e-5, atol=1e-5), "Replay logits differ")
        differences.append(abs(row["logit"] - reference["logit"]))
    return {"passed": True, "images_conditions": len(actual), "maximum_logit_difference": max(differences)}


def evaluate(run_id, checkpoint_name="best", suite="selection", split="dev"):
    require(suite in {"selection", "holdout"} and split in {"dev", "audit"}, "Unsupported evaluation")
    directory = ROOT / "runs" / run_id
    config = validate_config(load_json(directory / "config.json"))
    require(config["purpose"] == "development" and load_json(directory / "result.json")["state"] == "completed", "Evaluate completed development run")
    if suite == "holdout" or split == "audit":
        require(FREEZE.exists(), "Boundary/audit requires final development freeze")
        allowed = load_json(FREEZE)["evaluation_run_ids"]
        require(run_id in allowed, "Run absent from frozen evaluation list")
    target = ROOT / "analysis/robust_v3" / run_id / checkpoint_name / split / suite
    require(not target.exists(), f"Evaluation exists: {target}")
    reject_other_gpu_jobs()
    with run_lock(ROOT / "research/gpu_operation"):
        reject_other_gpu_jobs()
        setup(config["seed"])
        path = directory / f"{checkpoint_name}.pt"
        checksum = file_sha256(path)
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        require(checkpoint["config"] == config and checkpoint["config_sha256"] == digest(config), "Checkpoint differs")
        model = build(config).to("cuda")
        model.load_state_dict(checkpoint["model"])
        rows = split_rows(split, config)
        loader, _ = evaluation_loader(rows, config, CONDITIONS if suite == "selection" else HOLDOUT, split)
        metrics, predictions = evaluate_model(model, loader, config)
        selection = suite_summary(metrics) if suite == "selection" else None
        replay = None
        if split == "dev" and suite == "selection":
            expected = checkpoint["best"] if checkpoint_name == "best" else checkpoint["record"]["selection"]
            require(expected is not None and all(np.isclose(selection[key], expected[key], rtol=1e-8, atol=1e-8) for key in selection), "Selection replay differs")
            if checkpoint_name == "best":
                replay = compare_prediction_rows(predictions, read_predictions(directory / "predictions_dev.csv"))
        require(file_sha256(path) == checksum, "Checkpoint modified during evaluation")
        target.mkdir(parents=True)
        legacy.write_predictions(target / "predictions.csv", predictions)
        immutable_json(target / "summary.json", {"run_id": run_id, "checkpoint": checkpoint_name,
                       "checkpoint_sha256": checksum, "config_sha256": digest(config), "dependencies": dependencies(),
                       "split": split, "suite": suite, "metrics": metrics, "selection": selection, "replay": replay,
                       "model_state_unchanged": True, "time": now()})
        immutable_json(target / "receipt.json", {name: file_sha256(target / name) for name in ("summary.json", "predictions.csv")})
        print(json.dumps({"event": "evaluated", "run_id": run_id, "checkpoint": checkpoint_name,
                          "split": split, "suite": suite, "selection": selection}), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Frozen robustness-first dual-view experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--config", required=True, type=Path)
    training.add_argument("--resume", action="store_true")
    training.add_argument("--pause-after-epoch", type=int)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--run-id", required=True)
    evaluation.add_argument("--checkpoint", choices=("best", "last"), default="best")
    evaluation.add_argument("--suite", choices=("selection", "holdout"), default="selection")
    evaluation.add_argument("--split", choices=("dev", "audit"), default="dev")
    arguments = parser.parse_args()
    if arguments.command == "train":
        return train(arguments.config, arguments.resume, arguments.pause_after_epoch)
    evaluate(arguments.run_id, arguments.checkpoint, arguments.suite, arguments.split)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

import argparse
import csv
import hashlib
import json
import math
import msvcrt
import os
import platform
import random
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torchvision
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.nn import functional
from torch.utils.data import DataLoader

from .data import BalancedBatchSampler, ImageDataset, RGB_MEAN, RGB_STD, collate_images, file_sha256, read_split
from .matching import StructureDescriptor, normalized_descriptors, pairing_loss
from .models import build_model


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def atomic_checkpoint(path, value):
    temporary = Path(str(path) + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def state_hash(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def learning_rate(config, step, total_steps, warmup_steps):
    if warmup_steps and step < warmup_steps:
        return config["learning_rate"] * (step + 1) / warmup_steps
    progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_steps - warmup_steps - 1)))
    minimum = config.get("minimum_learning_rate", 1e-6)
    return minimum + 0.5 * (config["learning_rate"] - minimum) * (1 + math.cos(math.pi * progress))


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def restore_rng(value):
    random.setstate(value["python"])
    np.random.set_state(value["numpy"])
    torch.set_rng_state(value["torch"])
    torch.cuda.set_rng_state_all(value["cuda"])


def metric_values(labels, logits):
    labels = np.asarray(labels, dtype=np.int64)
    logits = np.asarray(logits, dtype=np.float64)
    predictions = logits >= 0
    loss = np.logaddexp(0, logits) - labels * logits
    return {"accuracy": float(accuracy_score(labels, predictions)), "bce": float(loss.mean()),
            "real_recall": float(np.mean(predictions[labels == 0] == 0)),
            "fake_recall": float(np.mean(predictions[labels == 1] == 1)),
            "auc": float(roc_auc_score(labels, logits)), "images": len(labels)}


def evaluate(model, loader, device, normalization, amp, amp_dtype, max_batch):
    model.eval()
    rows = []
    with torch.inference_mode():
        for batch in loader:
            images = batch["images"].to(device, non_blocking=True)
            outputs = []
            for start in range(0, len(images), max_batch):
                selected = (images[start:start + max_batch] - normalization[0]) / normalization[1]
                with torch.autocast("cuda", enabled=amp, dtype=amp_dtype):
                    outputs.append(model(selected).float().reshape(-1))
            view_logits = torch.cat(outputs)
            owners = batch["owners"].to(device)
            image_logits = torch.zeros(len(batch["labels"]), device=device)
            image_logits.index_add_(0, owners, view_logits)
            image_logits /= batch["counts"].to(device)
            for index, logit in enumerate(image_logits.cpu().tolist()):
                rows.append({"image_id": batch["image_ids"][index],
                             "group_id": batch["group_ids"][index],
                             "label": int(batch["labels"][index]), "logit": logit,
                             "prediction": int(logit >= 0), "view_count": int(batch["counts"][index]),
                             "small_image": batch["small_images"][index],
                             "input_upsampled": batch["input_upsampled"][index]})
    metrics = metric_values([row["label"] for row in rows], [row["logit"] for row in rows])
    return metrics, rows


def write_predictions(path, rows):
    temporary = Path(str(path) + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def fit_descriptor(dataset, device, workers, size):
    generator = torch.Generator().manual_seed(10120261119)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=workers,
                        collate_fn=collate_images, pin_memory=True, generator=generator)
    descriptor = StructureDescriptor(size).to(device)
    values = []
    with torch.inference_mode():
        for batch in loader:
            values.append(descriptor(batch["images"].to(device)).cpu())
    matrix = torch.cat(values)
    return {"mean": matrix.mean(0), "std": matrix.std(0).clamp_min(1e-4),
            "images": len(matrix), "definition": "gaussian_sigma_size_div64_rgb8x8_signed_grad4x4_v1"}


def run(config, project, resume):
    run_directory = project / "runs" / config["run_id"]
    run_directory.mkdir(parents=True, exist_ok=True)
    if (run_directory / "result.json").exists():
        raise ValueError("Completed run exists; use a new run_id")
    if ((run_directory / "metrics.jsonl").exists() or (run_directory / "config.json").exists()) and not resume:
        raise ValueError("Existing run requires --resume or a new run_id")
    manifest = project / config.get("manifest", "splits/manifest.csv")
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    split_hash = file_sha256(manifest)
    training_rows = read_split(manifest, "train")
    validation_rows = read_split(manifest, "dev")
    if config.get("debug_train_per_class"):
        training_rows = [row for label in (0, 1) for row in
                         [item for item in training_rows if int(item["label"]) == label][:config["debug_train_per_class"]]]
    if config.get("debug_dev_per_class"):
        validation_rows = [row for label in (0, 1) for row in
                           [item for item in validation_rows if int(item["label"]) == label][:config["debug_dev_per_class"]]]
    seed = config["seed"]
    seed_everything(seed)
    torch.set_num_threads(config.get("torch_threads", 8))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this training contract")
    amp = config.get("amp", True)
    amp_dtype = torch.bfloat16 if config.get("amp_dtype", "bfloat16") == "bfloat16" else torch.float16
    model = build_model(config["model"]).to(device)
    initial_hash = state_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp and amp_dtype == torch.float16)
    mean = torch.tensor(RGB_MEAN, device=device).reshape(1, 3, 1, 1)
    std = torch.tensor(RGB_STD, device=device).reshape(1, 3, 1, 1)
    cache_size = config.get("cache_images_per_worker", 0)
    training = ImageDataset(project / "data", training_rows, config["input_mode"], config["input_size"],
                            seed, True, config.get("jpeg_probability", 0), cache_size=cache_size)
    validation = ImageDataset(project / "data", validation_rows, config["input_mode"], config["input_size"],
                              seed, False, eval_crops=config.get("eval_crops", 5), cache_size=cache_size)
    sampler = BalancedBatchSampler(training_rows, config["batch_size"], seed)
    workers = config.get("num_workers", 4)
    generator = torch.Generator().manual_seed(seed + 10000)
    loader_options = {"num_workers": workers, "pin_memory": True, "collate_fn": collate_images,
                      "persistent_workers": workers > 0, "generator": generator}
    if workers:
        loader_options["prefetch_factor"] = 2
    training_loader = DataLoader(training, batch_sampler=sampler, **loader_options)
    validation_loader = DataLoader(validation, batch_size=config.get("eval_batch_images", 16),
                                   shuffle=False, **loader_options)
    pairing = config.get("pairing", "none")
    statistics = None
    descriptor = None
    if pairing != "none":
        statistics_dataset = ImageDataset(project / "data", training_rows, config["input_mode"],
                                          config["input_size"], seed, False, eval_crops=1)
        statistics = fit_descriptor(statistics_dataset, device, workers, config["input_size"])
        atomic_checkpoint(run_directory / "descriptor_stats.pt", statistics)
        descriptor = StructureDescriptor(config["input_size"]).to(device)
    metadata = {"created_at": now(), "python": sys.version, "platform": platform.platform(),
                "torch": torch.__version__, "torchvision": torchvision.__version__,
                "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
                "parameters": sum(parameter.numel() for parameter in model.parameters()),
                "initial_weights_sha256": initial_hash, "split_sha256": split_hash,
                "config_sha256": config_hash, "train_images": len(training_rows),
                "dev_images": len(validation_rows), "pretrained_weights": None,
                "epoch_exposures": 2 * sampler.per_class,
                "class_imbalance_omissions_per_epoch": len(training_rows) - 2 * sampler.per_class,
                "source_hashes": {str(path.relative_to(project)): file_sha256(path)
                                  for path in sorted((project / "src").rglob("*.py"))}}
    start_epoch, global_step = 0, 0
    best = {"accuracy": -1.0, "bce": float("inf"), "epoch": 0}
    wall_offset = 0.0
    if resume:
        saved = torch.load(run_directory / "last.pt", map_location="cpu", weights_only=False)
        if saved["config_sha256"] != config_hash or saved["split_sha256"] != split_hash:
            raise ValueError("Resume configuration or split hash mismatch")
        if saved["source_hashes"] != metadata["source_hashes"]:
            raise ValueError("Source changed; resume requires an explicit new experiment")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        restore_rng(saved["rng"])
        generator.set_state(saved["loader_rng"])
        start_epoch, global_step, best = saved["epoch"], saved["global_step"], saved["best"]
        wall_offset = saved["wall_seconds"]
        log_path = run_directory / "metrics.jsonl"
        kept = []
        records_by_epoch = {}
        if log_path.exists():
            for line in log_path.read_text(encoding="utf-8").splitlines():
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if item["epoch"] <= start_epoch:
                    records_by_epoch[item["epoch"]] = item
        if saved.get("record"):
            records_by_epoch[start_epoch] = saved["record"]
        kept = [json.dumps(records_by_epoch[epoch], ensure_ascii=False) for epoch in sorted(records_by_epoch)]
        log_path.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
        best_file = run_directory / "best.pt"
        if best_file.exists():
            best_saved = torch.load(best_file, map_location="cpu", weights_only=False)
            if best_saved["best"]["epoch"] > start_epoch:
                if saved["best"]["epoch"] == start_epoch:
                    atomic_checkpoint(best_file, {"model": saved["model"], "best": best,
                                      "config": config, "split_sha256": split_hash,
                                      "source_hashes": metadata["source_hashes"]})
                elif (run_directory / "best_previous.pt").exists():
                    os.replace(run_directory / "best_previous.pt", best_file)
                else:
                    raise RuntimeError("Best checkpoint is ahead of durable epoch; recovery required")
    else:
        atomic_json(run_directory / "environment.json", metadata)
        atomic_json(run_directory / "config.json", config)
    started = time.monotonic()
    print(json.dumps({"event": "start", "run_id": config["run_id"], **metadata}, ensure_ascii=False), flush=True)
    atomic_json(run_directory / "status.json", {"state": "running", "updated_at": now(),
                                               "epoch": start_epoch, "pid": os.getpid(), "best": best})
    total_steps = config["epochs"] * len(sampler)
    warmup_steps = config.get("warmup_epochs", 5) * len(sampler)
    last_heartbeat = 0.0
    for epoch in range(start_epoch, config["epochs"]):
        sampler.epoch = epoch
        model.train()
        torch.cuda.reset_peak_memory_stats()
        epoch_started = time.monotonic()
        totals = {"bce": 0.0, "pair": 0.0, "loss": 0.0, "correct": 0, "images": 0,
                  "pair_distance": 0.0, "pair_batches": 0}
        for batch_index, batch in enumerate(training_loader):
            rate = learning_rate(config, global_step, total_steps, warmup_steps)
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = rate
            images = batch["images"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            if len(images) != len(labels):
                raise ValueError("Training requires exactly one view per image")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=amp, dtype=amp_dtype):
                logits = model((images - mean) / std).reshape(-1)
                bce = functional.binary_cross_entropy_with_logits(logits.float(), labels)
            pair = torch.zeros((), device=device)
            if pairing != "none":
                with torch.no_grad():
                    descriptors = normalized_descriptors(descriptor(images), statistics)
                pair, distance = pairing_loss(logits.float(), labels, descriptors, pairing, seed, epoch,
                                              batch_index, config.get("pair_margin", 0.0))
                totals["pair_distance"] += distance
                totals["pair_batches"] += 1
            loss = bce + config.get("pair_weight", 0.1) * pair
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.get("clip_gradient", 10.0),
                                                           error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            global_step += 1
            count = len(labels)
            totals["images"] += count
            totals["bce"] += bce.item() * count
            totals["pair"] += pair.item() * count
            totals["loss"] += loss.item() * count
            totals["correct"] += int(((logits.detach() >= 0) == (labels >= 0.5)).sum())
            if time.monotonic() - last_heartbeat >= 60:
                atomic_json(run_directory / "status.json", {"state": "running", "phase": "train",
                            "updated_at": now(), "epoch": epoch + 1, "batch": batch_index + 1,
                            "batches": len(sampler), "pid": os.getpid(), "best": best,
                            "last_loss": loss.item(), "gradient_norm": float(gradient_norm),
                            "wall_seconds": wall_offset + time.monotonic() - started})
                last_heartbeat = time.monotonic()
        atomic_json(run_directory / "status.json", {"state": "running", "phase": "validation",
                    "updated_at": now(), "epoch": epoch + 1, "pid": os.getpid(), "best": best})
        validation_metrics, predictions = evaluate(model, validation_loader, device, (mean, std), amp,
                                                   amp_dtype, config.get("eval_forward_batch", 64))
        epoch_seconds = time.monotonic() - epoch_started
        improved = (validation_metrics["accuracy"] > best["accuracy"] or
                    (validation_metrics["accuracy"] == best["accuracy"] and validation_metrics["bce"] < best["bce"]))
        if improved:
            best = {**validation_metrics, "epoch": epoch + 1}
            if (run_directory / "best.pt").exists():
                import shutil
                shutil.copy2(run_directory / "best.pt", run_directory / "best_previous.pt")
            atomic_checkpoint(run_directory / "best.pt", {"model": model.state_dict(), "best": best,
                              "config": config, "split_sha256": split_hash,
                              "source_hashes": metadata["source_hashes"]})
            write_predictions(run_directory / "predictions_dev.csv", predictions)
        wall_seconds = wall_offset + time.monotonic() - started
        record = {"epoch": epoch + 1, "timestamp": now(), "run_id": config["run_id"],
                  "train_bce": totals["bce"] / totals["images"],
                  "train_pair": totals["pair"] / totals["images"],
                  "train_loss": totals["loss"] / totals["images"],
                  "train_accuracy": totals["correct"] / totals["images"],
                  "train_images": totals["images"], "dev": validation_metrics,
                  "pair_distance": totals["pair_distance"] / max(1, totals["pair_batches"]),
                  "learning_rate": rate, "epoch_seconds": epoch_seconds, "wall_seconds": wall_seconds,
                  "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
                  "sample_order_sha256": sampler.fingerprint(), "best_epoch": best["epoch"]}
        atomic_checkpoint(run_directory / "last.pt", {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                          "scaler": scaler.state_dict(), "epoch": epoch + 1, "global_step": global_step,
                          "best": best, "rng": rng_state(), "loader_rng": generator.get_state(),
                          "config_sha256": config_hash, "split_sha256": split_hash,
                          "source_hashes": metadata["source_hashes"], "wall_seconds": wall_seconds,
                          "record": record})
        with (run_directory / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
        atomic_json(run_directory / "status.json", {"state": "running", "phase": "epoch_complete",
                    "updated_at": now(), "epoch": epoch + 1, "pid": os.getpid(), "best": best,
                    "last_epoch_seconds": epoch_seconds, "wall_seconds": wall_seconds})
        print(json.dumps(record, ensure_ascii=False), flush=True)
    result = {"state": "completed", "run_id": config["run_id"], "finished_at": now(), "best": best,
              "epochs": config["epochs"], "config_sha256": config_hash, "split_sha256": split_hash,
              "source_hashes": metadata["source_hashes"],
              "wall_seconds": wall_offset + time.monotonic() - started,
              "evaluation_scope": "development validation only; no audit or test images read",
              "provisional": True}
    atomic_json(run_directory / "result.json", result)
    atomic_json(run_directory / "status.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    config = json.loads(arguments.config.read_text(encoding="utf-8"))
    directory = project / "runs" / config["run_id"]
    directory.mkdir(parents=True, exist_ok=True)
    lock_handle = (directory / "run.lock").open("a+b")
    if lock_handle.tell() == 0:
        lock_handle.write(b"0")
        lock_handle.flush()
    lock_handle.seek(0)
    msvcrt.locking(lock_handle.fileno(), msvcrt.LK_NBLCK, 1)
    try:
        run(config, project, arguments.resume)
    except Exception as error:
        directory = project / "runs" / config["run_id"]
        directory.mkdir(parents=True, exist_ok=True)
        atomic_json(directory / "error.json", {"state": "failed", "timestamp": now(),
                    "error": repr(error), "traceback": traceback.format_exc()})
        atomic_json(directory / "status.json", {"state": "failed", "updated_at": now(), "error": repr(error)})
        raise
    finally:
        lock_handle.seek(0)
        msvcrt.locking(lock_handle.fileno(), msvcrt.LK_UNLCK, 1)
        lock_handle.close()


if __name__ == "__main__":
    main()

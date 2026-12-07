import argparse
from contextlib import contextmanager
import copy
from functools import partial
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import uuid

import numpy as np
from PIL import Image
import psutil
import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import canonical95 as legacy
from src import train as trainer
from src.data import BalancedBatchSampler, ImageDataset, RGB_MEAN, RGB_STD, collate_images, file_sha256, read_split, sample_rng, to_tensor
from src.models import build_model
from evaluate_dev import compare_metrics, compare_predictions, read_reference


ALIAS = "npr_canonical95_v2"
SEEDS = (17, 29, 43)
ENTRIES = ("raw_bypass", "canonical95")
CONDITIONS = ("identity", "jpeg95", "jpeg75", "resize075")
MANIFEST = ROOT / "splits/manifest.csv"
PLAN = ROOT / "research/canonical_input_next_protocol.json"
PIPELINE = {**legacy.PIPELINE, "name": "canonical95_full_image_v2",
            "order": ["decode_rgb", "external_stress", "canonical95_once", "native128_geometry", "rgb_normalization"]}
require = legacy.require
load_json = legacy.load_json
json_bytes = legacy.payload_json
immutable_write = legacy.immutable_write
run_lock = legacy.run_lock


def config_hash(config):
    return legacy.config_hash(config)


def dependencies():
    paths = [Path(__file__), ROOT / "scripts/canonical95.py", ROOT / "scripts/evaluate_dev.py", PLAN]
    return {str(path.relative_to(ROOT)): file_sha256(path) for path in paths}


def records(directory):
    return [json.loads(line) for line in (directory / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


def make_config(seed, diagnostic=None):
    require(seed in SEEDS, "Unregistered seed")
    require(diagnostic in {None, "reference", "resumed"}, "Unknown diagnostic")
    parent_path = ROOT / f"configs/npr_base_s{seed}.json"
    parent = load_json(parent_path)
    directory = ROOT / "runs" / parent["run_id"]
    require(parent == load_json(directory / "config.json"), "Parent recipe differs")
    result = load_json(directory / "result.json")
    environment = load_json(directory / "environment.json")
    require(result["state"] == "completed" and result["epochs"] == 150, "Incomplete parent")
    require(environment["pretrained_weights"] is None, "Pretrained parent rejected")
    require(result["source_hashes"] == legacy.source_hashes() and result["split_sha256"] == file_sha256(MANIFEST), "Parent source or manifest changed")
    for field in ("python", "torch", "torchvision", "cuda"):
        require(environment[field] == legacy.runtime()[field], f"Runtime differs: {field}")
    parent_files = {name: file_sha256(directory / name) for name in
                    ("config.json", "environment.json", "result.json", "metrics.jsonl", "best.pt", "last.pt", "predictions_dev.csv")}
    config = {**parent, "model": ALIAS, "run_id": f"K01_npr_canonical95_s{seed}"}
    if diagnostic:
        config.update(run_id=f"health_canonical95_v2_{diagnostic}", epochs=2, warmup_epochs=0,
                      num_workers=0, debug_train_per_class=64, debug_dev_per_class=16)
    config["canonical95_v2"] = {"schema": "pj3-canonical95-v2", "pipeline": PIPELINE,
                                "diagnostic": diagnostic, "parent_run_id": parent["run_id"],
                                "parent_config_sha256": file_sha256(parent_path), "parent_files": parent_files,
                                "dependencies": dependencies(), "source_hashes": legacy.source_hashes(),
                                "manifest_sha256": file_sha256(MANIFEST), "runtime": legacy.runtime()}
    return config


def validate_config(config):
    frozen = config["canonical95_v2"]
    require(config == make_config(config["seed"], frozen["diagnostic"]), "Config, frozen inputs or implementation changed")
    require(config["pairing"] == "none" and config["jpeg_probability"] == 0, "Isolate canonical encoding")
    return config


def prepare():
    directory = ROOT / "research/canonical95_v2_execution"
    directory.mkdir(exist_ok=True)
    for seed, diagnostic in [(seed, None) for seed in SEEDS] + [(17, "reference"), (17, "resumed")]:
        config = make_config(seed, diagnostic)
        immutable_write(ROOT / "configs" / f"{config['run_id']}.json", json_bytes(config))
    immutable_write(directory / "frozen_protocol.json", json_bytes({"created_at": trainer.now(),
                    "authorization": "User requested implementation of the 2026-11-21 experiment plan",
                    "plan_sha256": file_sha256(PLAN), "pipeline": PIPELINE, "dependencies": dependencies(),
                    "seeds": list(SEEDS), "status": "prepared", "source_hashes": legacy.source_hashes()}))


def transform_image(image, entry="canonical95", external="identity"):
    require(entry in ENTRIES and external in CONDITIONS and image.mode == "RGB", "Invalid input protocol")
    original_size = image.size
    if external in {"jpeg95", "jpeg75"}:
        image = legacy.jpeg_roundtrip(image, 95 if external == "jpeg95" else 75)
    elif external == "resize075":
        reduced = tuple(max(1, round(dimension * 0.75)) for dimension in image.size)
        image = image.resize(reduced, Image.Resampling.BILINEAR).resize(original_size, Image.Resampling.BILINEAR)
    if entry == "canonical95":
        image = legacy.jpeg_roundtrip(image, 95)
    require(image.size == original_size and image.mode == "RGB", "Geometry/mode changed in encoding stage")
    return image


class ProtocolDataset(ImageDataset):
    def __init__(self, data_root, rows, mode, size, seed=17, training=False,
                 jpeg_probability=0, eval_crops=5, cache_size=0, entry="canonical95", external="identity"):
        require(seed in SEEDS and mode == "native" and size == 128, "Unregistered recipe")
        require(jpeg_probability == 0 and eval_crops == 5, "Disable extra JPEG, keep original geometry")
        require(rows and all(row["split"] == ("train" if training else "dev") for row in rows), "Sealed/mixed split rejected")
        require(not training or (entry == "canonical95" and external == "identity"), "Training entry differs")
        super().__init__(data_root, rows, mode, size, seed, training, jpeg_probability, eval_crops, cache_size)
        require(all(not ({part.casefold() for part in path.relative_to(self.allowed_root).parts} & {"audit", "test"})
                    for path in self.paths), "Sealed path rejected")
        self.entry, self.external = entry, external

    def _image(self, index):
        return transform_image(super()._image(index), self.entry, self.external)


class MemoryViews(ImageDataset):
    def __init__(self, image, seed=17, training=False):
        self.image = image
        self.rows = [{"label": 0, "image_id": "memory", "group_id": "memory"}]
        self.mode, self.size, self.seed = "native", 128, seed
        self.training, self.jpeg_probability, self.eval_crops = training, 0, 5

    def _image(self, index):
        return self.image.copy()


def inference_views(image, entry="canonical95", external="identity", normalize=True):
    views = MemoryViews(transform_image(image.convert("RGB"), entry, external))[0]["images"]
    if normalize:
        views = (views - torch.tensor(RGB_MEAN).reshape(1, 3, 1, 1)) / torch.tensor(RGB_STD).reshape(1, 3, 1, 1)
    return views


def alias_builder(name):
    require(name == ALIAS, "Dedicated entrypoint required")
    return build_model("npr")


class DiagnosticPause(Exception):
    pass


@contextmanager
def pipeline(pause_after_epoch=None):
    previous = trainer.ImageDataset, trainer.build_model, trainer.atomic_checkpoint
    trainer.ImageDataset, trainer.build_model = ProtocolDataset, alias_builder
    def durable_checkpoint(path, value):
        previous[2](path, value)
        if pause_after_epoch and path.name == "last.pt" and value["epoch"] == pause_after_epoch:
            raise DiagnosticPause("Deliberate stop after durable epoch checkpoint")
    trainer.atomic_checkpoint = durable_checkpoint
    try:
        yield
    finally:
        trainer.ImageDataset, trainer.build_model, trainer.atomic_checkpoint = previous


def reject_other_gpu_jobs():
    conflicts = []
    adapted_scripts = {"canonical95.py", "canonical95_v2.py", "mixed_encoding.py", "consistent_inputs.py"}
    evaluators = {"evaluate_dev.py", "evaluate_audit.py", "evaluate_bn_canonical.py", "credibility_replay.py", "credibility_dynamic_controls.py"}
    for process in psutil.process_iter(["pid", "name"]):
        if process.pid == os.getpid() or "python" not in (process.info["name"] or "").lower():
            continue
        try:
            command = [part.replace("\\", "/").lower() for part in process.cmdline()]
            names = {Path(part).name for part in command}
            training = "src.train" in command or "train.py" in names
            adapted = bool(names & adapted_scripts) and bool({"train", "evaluate"} & set(command))
            if training or adapted or bool(names & evaluators):
                conflicts.append({"pid": process.pid, "command": command})
        except psutil.NoSuchProcess:
            continue
    require(not conflicts, f"Conflicting GPU operation: {conflicts}")


def write_snapshot(directory, config, resume):
    snapshot = directory / "canonical95_v2_adapter"
    payloads = {"identity.json": json_bytes(config["canonical95_v2"]), "config.json": json_bytes(config)}
    for name, checksum in config["canonical95_v2"]["dependencies"].items():
        payloads[Path(name).name] = legacy.checked_bytes(ROOT / name, checksum)
    for name, payload in payloads.items():
        if resume:
            require((snapshot / name).read_bytes() == payload, f"Resume evidence differs: {name}")
        else:
            immutable_write(snapshot / name, payload)


def verify_parent_comparison(directory, config):
    require(not config["canonical95_v2"]["diagnostic"], "Diagnostic is not a full comparison")
    parent = ROOT / "runs" / config["canonical95_v2"]["parent_run_id"]
    parent_records, candidate_records = records(parent), records(directory)
    require([item["epoch"] for item in candidate_records] == list(range(1, 151)), "Incomplete/duplicated epochs")
    for field in ("sample_order_sha256", "learning_rate", "train_images"):
        require([item[field] for item in parent_records] == [item[field] for item in candidate_records], f"Parent differs: {field}")
    require(load_json(parent / "environment.json")["initial_weights_sha256"] ==
            load_json(directory / "environment.json")["initial_weights_sha256"], "Initial weights differ")
    require(all(math.isfinite(item["train_loss"]) and all(math.isfinite(value) for value in item["dev"].values())
                for item in candidate_records), "Nonfinite training/evaluation record")
    selected = max(candidate_records, key=lambda item: (item["dev"]["accuracy"], -item["dev"]["bce"], -item["epoch"]))
    require(selected["epoch"] == load_json(directory / "result.json")["best"]["epoch"], "Selection rule differs")
    report = {"passed": True, "parent_run_id": parent.name, "same_initial_weights": True,
              "same_all_epoch_sample_order": True, "same_learning_rates": True, "same_train_exposures": True,
              "complete_epochs": 150, "selection_recomputed": True, "finished_at": trainer.now()}
    trainer.atomic_json(directory / "parent_comparison.json", report)


def train(config_path, resume=False, pause_after_epoch=None):
    config = validate_config(load_json(config_path))
    require(pause_after_epoch is None or (config["canonical95_v2"]["diagnostic"] == "resumed" and pause_after_epoch == 1), "Pause is diagnostic only")
    directory = ROOT / "runs" / config["run_id"]
    require(not directory.exists() or resume, "Existing run requires exact resume")
    reject_other_gpu_jobs()
    with run_lock(ROOT / "research/gpu_operation"), run_lock(directory):
        reject_other_gpu_jobs()
        require(not (directory / "result.json").exists(), "Completed run is immutable")
        write_snapshot(directory, config, resume)
        try:
            with pipeline(pause_after_epoch):
                trainer.run(config, ROOT, resume)
            validate_config(config)
            if not config["canonical95_v2"]["diagnostic"]:
                verify_parent_comparison(directory, config)
        except DiagnosticPause:
            trainer.atomic_json(directory / "diagnostic_pause.json", {"deliberate": True, "epoch": 1, "time": trainer.now()})
            return 75
        except Exception as error:
            trainer.atomic_json(directory / "adapter_error.json", {"error": repr(error), "traceback": traceback.format_exc(), "time": trainer.now()})
            trainer.atomic_json(directory / "status.json", {"state": "failed", "error": repr(error), "updated_at": trainer.now()})
            raise
    return 0


def selfcheck():
    torch.set_num_threads(2)
    checks, seen_files = {}, {}
    all_rows = {split: read_split(MANIFEST, split) for split in ("train", "dev")}
    for split, rows in all_rows.items():
        subset = [row for label in (0, 1) for row in [item for item in rows if int(item["label"]) == label][:8]]
        for seed in SEEDS:
            dataset = ProtocolDataset(ROOT / "data", subset, "native", 128, seed, split == "train")
            for index, path in enumerate(dataset.paths):
                seen_files[str(path)] = file_sha256(path)
                with Image.open(path) as source:
                    image = source.convert("RGB")
                with io.BytesIO() as buffer:
                    image.save(buffer, format="JPEG", quality=95, subsampling=2, optimize=False, progressive=False)
                    buffer.seek(0)
                    with Image.open(buffer) as source:
                        reference = source.convert("RGB")
                require(np.array_equal(np.asarray(dataset._image(index)), np.asarray(reference)), "Reference JPEG differs")
                key = (index, 2, index // 32) if split == "train" else index
                expected = MemoryViews(reference, seed, split == "train")[((0, 2, index // 32) if split == "train" else 0)]
                if split == "train":
                    expected_dataset = MemoryViews(reference, seed, True)
                    expected_dataset.rows = [expected_dataset.rows[0]] * len(subset)
                    expected = expected_dataset[key]
                require(torch.equal(dataset[key]["images"], expected["images"]), "Geometry differs from independent reference")
                if split == "dev":
                    require(torch.equal(inference_views(image, normalize=False), dataset[key]["images"]), "Inference/dev mismatch")
                    raw = ProtocolDataset(ROOT / "data", subset, "native", 128, seed, entry="raw_bypass")
                    baseline = ImageDataset(ROOT / "data", subset, "native", 128, seed)
                    require(torch.equal(raw[index]["images"], baseline[index]["images"]), "Raw bypass changed parent")
            checks[f"{split}_seed{seed}_reference_images"] = len(subset)
        changed_labels = [{**row, "label": str(1 - int(row["label"])), "image_id": f"changed-{index}"} for index, row in enumerate(subset)]
        original = ProtocolDataset(ROOT / "data", subset, "native", 128, training=split == "train")
        changed = ProtocolDataset(ROOT / "data", changed_labels, "native", 128, training=split == "train")
        require(torch.equal(original[0]["images"], changed[0]["images"]), "Metadata changes tensors")
    dataset = ProtocolDataset(ROOT / "data", all_rows["train"], "native", 128, training=True)
    sampler = BalancedBatchSampler(all_rows["train"], 32, 17)
    sampler.epoch = 2
    batch = next(iter(sampler))
    direct = collate_images([dataset[key] for key in batch])
    worker = next(iter(DataLoader(dataset, batch_sampler=[batch], num_workers=2, collate_fn=collate_images)))
    require(torch.equal(direct["images"], worker["images"]), "Windows worker inputs differ")
    checks["worker_parity_images"] = 32
    original_roundtrip = legacy.jpeg_roundtrip
    for entry, external, expected_calls in [("raw_bypass", "identity", 0), ("canonical95", "identity", 1), ("canonical95", "jpeg95", 2)]:
        calls = []
        def counted(image, quality):
            calls.append(quality)
            return original_roundtrip(image, quality)
        legacy.jpeg_roundtrip = counted
        try:
            transform_image(Image.new("RGB", (141, 151)), entry, external)
        finally:
            legacy.jpeg_roundtrip = original_roundtrip
        require(len(calls) == expected_calls, "Unexpected repeated encoding")
    checks["roundtrip_count_checked"] = True
    for seed in SEEDS:
        torch.manual_seed(seed)
        require(trainer.state_hash(build_model("npr")) == load_json(ROOT / f"runs/B01_npr_base_s{seed}/environment.json")["initial_weights_sha256"], "Initialization differs")
        sampler = BalancedBatchSampler(all_rows["train"], 32, seed)
        parent_records = records(ROOT / f"runs/B01_npr_base_s{seed}")
        for epoch in range(150):
            sampler.epoch = epoch
            require(sampler.fingerprint() == parent_records[epoch]["sample_order_sha256"], "Sampler differs")
    checks["initialization_and_450_epoch_orders"] = True
    rejected = False
    try:
        ProtocolDataset(ROOT / "data", [{**all_rows["dev"][0], "split": "audit"}], "native", 128)
    except ValueError:
        rejected = True
    require(rejected, "Audit split accepted")
    require(all(file_sha256(Path(path)) == checksum for path, checksum in seen_files.items()), "Original files changed")
    checks.update(metadata_independent=True, sealed_split_rejected=True, original_files_unchanged=len(seen_files))
    output = ROOT / "research/canonical95_v2_execution/selfcheck.json"
    immutable_write(output, json_bytes({"passed": True, "checks": checks, "dependencies": dependencies(),
                                       "time": trainer.now(), "cuda_initialized": torch.cuda.is_initialized()}))
    print(json.dumps({"selfcheck": "passed", "checks": checks}), flush=True)


def equal_tree(left, right):
    if torch.is_tensor(left):
        return torch.equal(left, right)
    if isinstance(left, np.ndarray):
        return np.array_equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(equal_tree(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(equal_tree(first, second) for first, second in zip(left, right))
    return left == right


def healthcheck():
    commands = [("reference", [], 0), ("resumed", ["--pause-after-epoch", "1"], 75), ("resumed", ["--resume"], 0)]
    output = ROOT / "research/canonical95_v2_execution"
    for index, (name, extra, expected) in enumerate(commands):
        config_path = ROOT / f"configs/health_canonical95_v2_{name}.json"
        with (output / f"health_{index}_{name}.log").open("x", encoding="utf-8") as log:
            result = subprocess.run([sys.executable, str(Path(__file__)), "train", "--config", str(config_path), *extra],
                                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=600)
        require(result.returncode == expected, f"Health command failed: {name}, see health log {index}")
    checkpoints = [torch.load(ROOT / f"runs/health_canonical95_v2_{name}/last.pt", map_location="cpu", weights_only=False)
                   for name in ("reference", "resumed")]
    checked = {field: bool(equal_tree(checkpoints[0][field], checkpoints[1][field]))
               for field in ("model", "optimizer", "scaler", "rng", "loader_rng", "global_step", "epoch", "best")}
    require(all(checked.values()), f"Resume differs: {checked}")
    for name in ("reference", "resumed"):
        require(len(records(ROOT / f"runs/health_canonical95_v2_{name}")) == 2, "Missing recovered epoch record")
    immutable_write(output / "healthcheck.json", json_bytes({"passed": True, "resume_exact": checked,
                    "scope": "128train/32dev, two epochs, workers0; two-worker tensor parity in selfcheck",
                    "time": trainer.now(), "dependencies": dependencies()}))
    print(json.dumps({"healthcheck": "passed", "resume_exact": checked}), flush=True)


def load_identity(run_id, checkpoint_name):
    legacy.safe_run_id(run_id)
    directory = ROOT / "runs" / run_id
    config, environment, result = [load_json(directory / name) for name in ("config.json", "environment.json", "result.json")]
    candidate = config.get("model") == ALIAS
    if candidate:
        validate_config(config)
        write_snapshot(directory, config, True)
    else:
        require(run_id == f"B01_npr_base_s{config['seed']}" and config["seed"] in SEEDS and config["model"] == "npr", "Unknown parent")
        require(config == load_json(ROOT / f"configs/npr_base_s{config['seed']}.json"), "Parent config differs")
    require(result["state"] == "completed" and result["epochs"] == config["epochs"], "Incomplete run")
    require(environment["pretrained_weights"] is None, "Pretrained declaration differs")
    for item in (environment, result):
        require(item["config_sha256"] == config_hash(config) and item["split_sha256"] == file_sha256(MANIFEST)
                and item["source_hashes"] == legacy.source_hashes(), "Source/config/split mismatch")
    path = directory / f"{checkpoint_name}.pt"
    checksum = file_sha256(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    require(checksum == file_sha256(path) and checkpoint["split_sha256"] == file_sha256(MANIFEST)
            and checkpoint["source_hashes"] == legacy.source_hashes(), "Checkpoint identity mismatch")
    if checkpoint_name == "best":
        require(checkpoint["config"] == config and checkpoint["best"] == result["best"], "Best differs")
        epoch, expected = checkpoint["best"]["epoch"], checkpoint["best"]
    else:
        require(checkpoint["config_sha256"] == config_hash(config) and checkpoint["epoch"] == config["epochs"], "Last differs")
        epoch, expected = checkpoint["epoch"], checkpoint["record"]["dev"]
    rows = read_split(MANIFEST, "dev")
    if config.get("debug_dev_per_class"):
        rows = [row for label in (0, 1) for row in [item for item in rows if int(item["label"]) == label][:config["debug_dev_per_class"]]]
    require(len(rows) == environment["dev_images"], "Dev scope differs")
    identity = {"run_id": run_id, "checkpoint": checkpoint_name, "checkpoint_epoch": epoch,
                "checkpoint_sha256": checksum, "config_sha256": config_hash(config), "manifest_sha256": file_sha256(MANIFEST),
                "dependencies": dependencies(), "runtime": legacy.runtime(), "source_hashes": legacy.source_hashes(),
                "scope": "train/dev only; audit and test sealed", "precision": "cuda_bfloat16",
                "run_files": {name: file_sha256(directory / name) for name in
                              ("config.json", "environment.json", "result.json", "metrics.jsonl", "best.pt", "last.pt", "predictions_dev.csv")}}
    return directory, config, checkpoint, rows, expected, identity, candidate


def evaluate(run_id, checkpoint_name, entry, conditions):
    reject_other_gpu_jobs()
    with run_lock(ROOT / "research/gpu_operation"):
        reject_other_gpu_jobs()
        directory, config, checkpoint, rows, expected, identity, candidate = load_identity(run_id, checkpoint_name)
        torch.set_num_threads(8)
        trainer.seed_everything(config["seed"])
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = True
        device = torch.device("cuda")
        model = build_model("npr").to(device)
        model.load_state_dict(checkpoint["model"])
        normalization = tuple(torch.tensor(values, device=device).reshape(1, 3, 1, 1) for values in (RGB_MEAN, RGB_STD))
        initial_state = trainer.state_hash(model)
        deploy_entry = "canonical95" if candidate else "raw_bypass"
        output_root = ROOT / "analysis/canonical95_v2_evaluations" / run_id / checkpoint_name / entry
        for external in conditions:
            target = output_root / external
            require(not target.exists(), f"Evaluation exists: {target}")
            dataset = ProtocolDataset(ROOT / "data", rows, "native", 128, config["seed"], entry=entry, external=external)
            loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=2, pin_memory=True,
                                collate_fn=collate_images, generator=torch.Generator().manual_seed(config["seed"] + 10000))
            metrics, predictions = trainer.evaluate(model, loader, device, normalization, True, torch.bfloat16, 64)
            require(all(math.isfinite(value) for value in metrics.values()), "Nonfinite metric")
            require([row["image_id"] for row in predictions] == [row["image_id"] for row in rows], "Prediction scope/order differs")
            require(initial_state == trainer.state_hash(model), "Evaluation changed parameters or BN")
            summary = {**identity, "entry": entry, "external": external, "metrics": metrics, "time": trainer.now(),
                       "threshold_logit": 0, "aggregation": "deduplicated_crops_mean_logit_per_image", "model_state_unchanged": True,
                       "extra_jpeg_roundtrips": int(entry == "canonical95") + int(external in {"jpeg95", "jpeg75"})}
            if external == "identity" and entry == deploy_entry:
                metric_check = compare_metrics(metrics, expected)
                require(metric_check["consistent"], f"Checkpoint metrics mismatch: {metric_check}")
                summary["checkpoint_metric_check"] = metric_check
                if checkpoint_name == "best":
                    reference = read_reference(directory / "predictions_dev.csv", rows)
                    prediction_check = compare_predictions(predictions, reference)
                    require(prediction_check["consistent"], f"Prediction replay mismatch: {prediction_check}")
                    summary["prediction_replay_check"] = prediction_check
            for name, checksum in identity["run_files"].items():
                require(file_sha256(directory / name) == checksum, f"Training artifact modified: {name}")
            output_root.mkdir(parents=True, exist_ok=True)
            staging = output_root / ("attempt-" + uuid.uuid4().hex)
            staging.mkdir()
            trainer.write_predictions(staging / "predictions.csv", predictions)
            immutable_write(staging / "summary.json", json_bytes(summary))
            immutable_write(staging / "receipt.json", json_bytes({"files": {name: file_sha256(staging / name) for name in ("summary.json", "predictions.csv")}}))
            os.rename(staging, target)
            print(json.dumps({"run": run_id, "checkpoint": checkpoint_name, "entry": entry, "external": external, "metrics": metrics}), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Canonical95 full-training protocol; frozen src, no audit/test reads")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "selfcheck", "health"):
        subparsers.add_parser(name)
    training = subparsers.add_parser("train")
    training.add_argument("--config", type=Path, required=True)
    training.add_argument("--resume", action="store_true")
    training.add_argument("--pause-after-epoch", type=int)
    evaluation = subparsers.add_parser("evaluate")
    evaluation.add_argument("--run-id", required=True)
    evaluation.add_argument("--checkpoint", choices=("best", "last"), default="best")
    evaluation.add_argument("--entry", choices=ENTRIES, required=True)
    evaluation.add_argument("--conditions", choices=CONDITIONS, nargs="+", default=["identity"])
    arguments = parser.parse_args()
    if arguments.command == "prepare":
        prepare()
    elif arguments.command == "selfcheck":
        selfcheck()
    elif arguments.command == "health":
        healthcheck()
    elif arguments.command == "train":
        return train(arguments.config, arguments.resume, arguments.pause_after_epoch)
    else:
        evaluate(arguments.run_id, arguments.checkpoint, arguments.entry, list(dict.fromkeys(arguments.conditions)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

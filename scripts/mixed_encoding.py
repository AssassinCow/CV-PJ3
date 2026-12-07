import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import hashlib
import io
import json
import math
import msvcrt
import os
from pathlib import Path
import pickle
import platform
import random
import re
import sys
import traceback
import uuid

import numpy as np
from PIL import Image, __version__ as pillow_version, features
import psutil
import torch
import torchvision
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src import train as trainer
from src.data import BalancedBatchSampler, ImageDataset, RGB_MEAN, RGB_STD, collate_images, file_sha256, read_split, sample_rng
from src.models import build_model as original_build_model
from compare_cohort import load_completed_run, normalized_source_hashes, read_split_metadata
from evaluate_dev import CONDITIONS as EVALUATION_CONDITIONS, EvaluationDataset, compare_metrics, compare_predictions, evaluate_cpu, precision_metric_differences, read_reference


MODEL_ALIAS = "npr_mixed_encoding"
BASELINE = ROOT / "configs" / "npr_jpeg_s17.json"
MANIFEST = ROOT / "splits" / "manifest.csv"
PARENT_ID = "B05_npr_jpeg_s17"
SEEDS = (17, 29, 43)
CONDITIONS = ("original", "jpeg85", "jpeg90", "jpeg95")
QUALITIES = (None, 85, 90, 95)
DEPENDENCIES = ("scripts/evaluate_dev.py", "scripts/compare_cohort.py")
PROTOCOL = {
    "name": "mixed_encoding_exact_epoch_marginals_v1", "parent_jpeg_probability": 0.3,
    "conditions": list(CONDITIONS), "batch_size": 32, "class_batch_size": 16, "epochs": 150,
    "seeds_allowed": list(SEEDS), "parent_stream": 23, "quota_row_stream": 2723,
    "class_assignment_streams": [2730, 2731],
    "quota_method": "column floor plus continuous cyclic remainder allocation over one permuted row order",
    "constraint": "same four-condition quota in both classes of each batch; exact per-class epoch exposure totals",
    "decode": "Pillow RGB; no EXIF transpose",
    "jpeg": {"subsampling": 2, "optimize": False, "progressive": False},
    "order": ["source_rgb", "assigned_full_image_encoding", "unchanged_flip_and_native128_geometry", "rgb_normalization"],
    "evaluation": "unchanged original dev selects best; external original/jpeg95/jpeg75/resize075 only; no canonical transform",
    "loss": "BCE", "checkpoint_selection": "original dev accuracy then lower BCE",
    "aggregation": "mean_logit_per_image", "threshold": "logit >= 0",
    "normalization": {"mean": list(RGB_MEAN), "std": list(RGB_STD)},
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def config_hash(config):
    return digest(json.dumps(config, sort_keys=True).encode())


def load_json(path):
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    require(isinstance(value, dict), f"Expected JSON object: {path}")
    return value


def safe_run_id(value):
    require(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value), "Unsafe run ID")
    require(value not in {".", "..", PARENT_ID}, "Use a new run ID")
    return value


def checked_bytes(path, checksum):
    require(isinstance(checksum, str) and re.fullmatch(r"[0-9a-f]{64}", checksum), f"Invalid hash: {path}")
    payload = path.read_bytes()
    require(digest(payload) == checksum, f"Frozen file changed: {path}")
    return payload


def immutable_write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.rename(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def source_hashes():
    return {str(path.relative_to(ROOT)): file_sha256(path) for path in sorted((ROOT / "src").rglob("*.py"))}


def runtime():
    return {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
            "torchvision": torchvision.__version__, "cuda": torch.version.cuda, "numpy": np.__version__,
            "pillow": pillow_version, "libjpeg": features.version_codec("jpg"),
            "libjpeg_turbo": features.version_feature("libjpeg_turbo")}


def row_identity(rows):
    return digest(json_bytes([[row["image_id"], int(row["label"]), row["image_path"], row["group_id"]] for row in rows]))


def validate_rows(rows):
    require(rows and all(row["split"] == "train" for row in rows), "Allocation accepts train metadata only")
    require(len({row["image_id"] for row in rows}) == len(rows), "Duplicate image IDs")
    counts = Counter(int(row["label"]) for row in rows)
    require(counts == {0: 2800, 1: 2800}, "This comparison requires the unchanged 5600-image balanced training split")


def epoch_allocation(rows, seed, epoch):
    validate_rows(rows)
    require(seed in SEEDS and type(epoch) is int and 0 <= epoch < 150, "Unsupported seed or zero-based epoch")
    sampler = BalancedBatchSampler(rows, 32, seed)
    sampler.epoch = epoch
    batches = sampler.batches()
    batch_count = len(batches)
    require(batch_count == 175 and all(len(batch) == 32 for batch in batches), "Expected 175 full batches")
    parent_codes = []
    for batch_index in range(batch_count):
        generator = sample_rng(seed, epoch, batch_index, 23)
        parent_codes.append(QUALITIES.index(int(generator.choice([85, 90, 95]))) if generator.random() < 0.3 else 0)
    parent_counts = np.bincount(parent_codes, minlength=4).astype(np.int64)
    targets = 16 * parent_counts
    quotient, remainder = targets // batch_count, targets % batch_count
    quotas = np.tile(quotient, (batch_count, 1))
    row_order = sample_rng(seed, epoch, 0, 2723).permutation(batch_count)
    cursor = 0
    for condition_index, residual in enumerate(remainder):
        for offset in range(int(residual)):
            quotas[row_order[(cursor + offset) % batch_count], condition_index] += 1
        cursor += int(residual)
    require(np.all(quotas.sum(axis=1) == 16) and np.array_equal(quotas.sum(axis=0), targets), "Quota totals differ")
    require(np.all((quotas == quotient) | (quotas == quotient + 1)), "Per-batch quotas are not maximally even")
    condition_by_index = np.full(len(rows), -1, dtype=np.int16)
    batch_by_index = np.full(len(rows), -1, dtype=np.int16)
    for batch_index, indices in enumerate(batches):
        for label in (0, 1):
            members = [index for index in indices if int(rows[index]["label"]) == label]
            require(len(members) == 16, "Each batch must contain exactly sixteen samples per class")
            slots = np.repeat(np.arange(4), quotas[batch_index])
            assigned = sample_rng(seed, epoch, batch_index, 2730 + label).permutation(slots)
            require(np.all(condition_by_index[members] == -1), "Image repeated in epoch")
            condition_by_index[members] = assigned
            batch_by_index[members] = batch_index
    require(np.all(condition_by_index >= 0) and np.all(batch_by_index >= 0), "Incomplete epoch coverage")
    label_array = np.asarray([int(row["label"]) for row in rows])
    for label in (0, 1):
        require(np.array_equal(np.bincount(condition_by_index[label_array == label], minlength=4), targets), "Class encoding marginal differs")
    mapping = sorted([[row["image_id"], CONDITIONS[int(condition_by_index[index])]] for index, row in enumerate(rows)])
    return {"schema_version": "pj3-mixed-allocation-v1", "seed": seed, "epoch_zero_based": epoch,
            "epoch": epoch + 1, "row_identity_sha256": row_identity(rows), "condition_names": list(CONDITIONS),
            "parent_batch_condition_codes": parent_codes, "parent_batch_counts": parent_counts.tolist(),
            "per_class_epoch_exposures": targets.tolist(), "per_batch_class_quota": quotas.tolist(),
            "batch_image_indices": batches, "image_ids": [row["image_id"] for row in rows], "labels": label_array.tolist(),
            "condition_by_image_index": condition_by_index.tolist(), "batch_by_image_index": batch_by_index.tolist(),
            "sample_order_sha256": sampler.fingerprint(), "image_id_to_condition_sha256": digest(json_bytes(mapping))}


def allocation_hashes(rows, seed):
    return {str(epoch + 1): digest(json_bytes(epoch_allocation(rows, seed, epoch))) for epoch in range(150)}


def completed_parent():
    train_metadata, _ = read_split_metadata(ROOT, "train")
    dev_metadata, _ = read_split_metadata(ROOT, "dev")
    parent = load_completed_run(ROOT, PARENT_ID, train_metadata, dev_metadata)
    baseline = load_json(BASELINE)
    require(parent.config == baseline and baseline["seed"] == 17 and baseline["model"] == "npr"
            and baseline["epochs"] == 150 and baseline["batch_size"] == 32 and baseline["jpeg_probability"] == 0.3
            and baseline["pairing"] == "none" and baseline["input_mode"] == "native" and baseline["input_size"] == 128
            and baseline["eval_crops"] == 5, "Completed B05 seed17 and parent recipe are required")
    require(parent.result["split_sha256"] == file_sha256(MANIFEST), "Parent used a different manifest")
    require(normalized_source_hashes(parent.result["source_hashes"]) == normalized_source_hashes(source_hashes()), "Parent src differs")
    for field, value in (("python", sys.version), ("torch", torch.__version__), ("torchvision", torchvision.__version__), ("cuda", torch.version.cuda)):
        require(parent.environment[field] == value, f"Parent recorded runtime differs: {field}")
    return parent


def make_config(run_id, seed):
    safe_run_id(run_id)
    require(seed in SEEDS, "Only seeds 17,29,43 are allowed")
    parent = completed_parent()
    rows = read_split(MANIFEST, "train")
    config = {**parent.config, "run_id": run_id, "model": MODEL_ALIAS, "seed": seed}
    config["mixed_encoding"] = {
        "schema_version": "pj3-mixed-encoding-v1", "required_entrypoint": "scripts/mixed_encoding.py", "protocol": PROTOCOL,
        "adapter_sha256": file_sha256(Path(__file__)), "source_hashes": source_hashes(),
        "dependency_hashes": {relative: file_sha256(ROOT / relative) for relative in DEPENDENCIES},
        "baseline_config_sha256": file_sha256(BASELINE), "parent_run_id": PARENT_ID, "parent_file_hashes": parent.file_hashes,
        "reference_seed": seed, "counterpart_status": "completed_B05" if seed == 17 else "same_recipe_counterpart_not_required_to_exist",
        "manifest_sha256": file_sha256(MANIFEST), "train_metadata_sha256": file_sha256(ROOT / "splits" / "train.csv"),
        "row_identity_sha256": row_identity(rows), "epoch_allocation_sha256": allocation_hashes(rows, seed), "runtime": runtime(),
    }
    validate_config(config)
    return config


def validate_config(config):
    safe_run_id(config["run_id"])
    require(config.get("model") == MODEL_ALIAS and config.get("seed") in SEEDS, "Use the dedicated mixed-encoding entrypoint")
    frozen = config.get("mixed_encoding", {})
    required = {"schema_version", "required_entrypoint", "protocol", "adapter_sha256", "source_hashes", "dependency_hashes",
                "baseline_config_sha256", "parent_run_id", "parent_file_hashes", "reference_seed", "counterpart_status",
                "manifest_sha256", "train_metadata_sha256", "row_identity_sha256", "epoch_allocation_sha256", "runtime"}
    require(set(frozen) == required and frozen["schema_version"] == "pj3-mixed-encoding-v1"
            and frozen["required_entrypoint"] == "scripts/mixed_encoding.py", "Missing or unsupported mixed protocol")
    require(frozen["protocol"] == PROTOCOL and frozen["runtime"] == runtime(), "Frozen protocol/runtime changed")
    checked_bytes(Path(__file__), frozen["adapter_sha256"])
    require(frozen["source_hashes"] == source_hashes() and set(frozen["dependency_hashes"]) == set(DEPENDENCIES), "Source/dependency identity differs")
    for relative, checksum in frozen["dependency_hashes"].items():
        checked_bytes(ROOT / relative, checksum)
    checked_bytes(BASELINE, frozen["baseline_config_sha256"])
    checked_bytes(MANIFEST, frozen["manifest_sha256"])
    checked_bytes(ROOT / "splits" / "train.csv", frozen["train_metadata_sha256"])
    require((ROOT / config.get("manifest", "splits/manifest.csv")).resolve() == MANIFEST.resolve(), "Manifest must match train/evaluation")
    parent = completed_parent()
    require(frozen["parent_run_id"] == PARENT_ID and frozen["parent_file_hashes"] == parent.file_hashes, "Completed B05 evidence changed")
    excluded = {"run_id", "model", "seed", "mixed_encoding"}
    require({key: value for key, value in config.items() if key not in excluded}
            == {key: value for key, value in parent.config.items() if key not in excluded}, "Parent recipe changed")
    require(frozen["reference_seed"] == config["seed"] and frozen["counterpart_status"] ==
            ("completed_B05" if config["seed"] == 17 else "same_recipe_counterpart_not_required_to_exist"), "Counterpart seed declaration differs")
    rows = read_split(MANIFEST, "train")
    validate_rows(rows)
    require(rows == list(read_split_metadata(ROOT, "train")[0].values()) and frozen["row_identity_sha256"] == row_identity(rows),
            "Training row order/identity changed")
    hashes = frozen["epoch_allocation_sha256"]
    require(set(hashes) == {str(epoch) for epoch in range(1, 151)}
            and all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) for value in hashes.values()), "Freeze all 150 allocation hashes")
    return config


def assigned_encoding(image, condition_code):
    require(condition_code in range(4), "Unknown encoding condition")
    if condition_code == 0:
        return image
    with io.BytesIO() as buffer:
        image.save(buffer, format="JPEG", quality=QUALITIES[condition_code], subsampling=2)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert("RGB")


class MixedEncodingDataset(ImageDataset):
    def __init__(self, data_root, rows, mode, size, seed=17, training=False,
                 jpeg_probability=0.0, eval_crops=5, cache_size=0):
        require(mode == "native" and size == 128 and seed in SEEDS and eval_crops == 5, "Unsupported geometry/seed")
        require(jpeg_probability == (0.3 if training else 0.0), "Keep parent probability as declared; disable its per-batch execution internally")
        require(rows and all(row["split"] == ("train" if training else "dev") for row in rows), "Only the declared train/dev split is allowed")
        if training:
            validate_rows(rows)
        super().__init__(data_root, rows, mode, size, seed, training, 0.0, eval_crops, cache_size)
        self._allocation = None
        self._active_condition = None

    def allocation(self, epoch):
        if self._allocation is None or self._allocation["epoch_zero_based"] != epoch:
            self._allocation = epoch_allocation(self.rows, self.seed, epoch)
        return self._allocation

    def __getitem__(self, key):
        if not self.training:
            return super().__getitem__(key)
        require(isinstance(key, tuple) and len(key) == 3, "Training requires sampler (index,epoch,batch_index)")
        index, epoch, batch_index = key
        plan = self.allocation(epoch)
        require(0 <= index < len(self.rows) and plan["batch_by_image_index"][index] == batch_index, "Sampler key differs from frozen allocation")
        require(self._active_condition is None, "Dataset items must be processed sequentially per worker")
        self._active_condition = plan["condition_by_image_index"][index]
        try:
            return super().__getitem__(key)
        finally:
            self._active_condition = None

    def _image(self, index):
        image = super()._image(index)
        if not self.training:
            return image
        require(self._active_condition is not None, "Encoding condition must be resolved before image access")
        encoded = assigned_encoding(image, self._active_condition)
        require(encoded.size == image.size and encoded.mode == "RGB", "Encoding changed image geometry")
        return encoded


def mixed_builder(name):
    require(name == MODEL_ALIAS, "Mixed training requires its dedicated model alias")
    return original_build_model("npr")


@contextmanager
def inject_pipeline():
    previous_dataset, previous_builder = trainer.ImageDataset, trainer.build_model
    trainer.ImageDataset, trainer.build_model = MixedEncodingDataset, mixed_builder
    try:
        yield
    finally:
        trainer.ImageDataset, trainer.build_model = previous_dataset, previous_builder


@contextmanager
def run_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "run.lock").open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def reject_active_training():
    blocked = []
    for process in psutil.process_iter(["pid", "name"]):
        if process.pid == os.getpid() or "python" not in (process.info["name"] or "").casefold():
            continue
        try:
            command = [part.replace("\\", "/").casefold() for part in process.cmdline()]
            ordinary = "src.train" in command or any(part.endswith("/src/train.py") or part == "src/train.py" for part in command)
            adapted = any(Path(part).name in {"canonical95.py", "mixed_encoding.py"} for part in command) and "train" in command
            if ordinary or adapted:
                if Path(process.cwd()).resolve() == ROOT or any(str(ROOT).replace("\\", "/").casefold() in part for part in command):
                    blocked.append(process.pid)
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied as error:
            raise RuntimeError(f"Cannot exclude trainer {process.pid}") from error
    require(not blocked, f"Active training prevents this GPU operation: {blocked}")


def evidence_payloads(config):
    frozen = config["mixed_encoding"]
    yield "wrapper_source.py", checked_bytes(Path(__file__), frozen["adapter_sha256"])
    yield "baseline_config.json", checked_bytes(BASELINE, frozen["baseline_config_sha256"])
    yield "config_snapshot.json", json_bytes(config)
    yield "identity.json", json_bytes({"config_sha256": config_hash(config), "mixed_encoding": frozen,
                                        "execution": "scoped trainer.ImageDataset/build_model injection; original trainer.run and sampler"})
    for relative, checksum in frozen["dependency_hashes"].items():
        yield "dependencies/" + Path(relative).name, checked_bytes(ROOT / relative, checksum)
    for filename, checksum in frozen["parent_file_hashes"].items():
        yield "completed_parent/" + filename, checked_bytes(ROOT / "runs" / PARENT_ID / filename, checksum)
    rows = read_split(MANIFEST, "train")
    for epoch in range(150):
        payload = json_bytes(epoch_allocation(rows, config["seed"], epoch))
        require(digest(payload) == frozen["epoch_allocation_sha256"][str(epoch + 1)], "Regenerated allocation differs from config")
        yield f"allocations/epoch_{epoch + 1:03d}.json", payload


def verify_evidence(directory, config):
    for relative, payload in evidence_payloads(config):
        require((directory / "mixed_encoding_adapter" / relative).read_bytes() == payload, f"Frozen adapter evidence differs: {relative}")


def train_command(arguments):
    config = validate_config(load_json(arguments.config.resolve()))
    directory = ROOT / "runs" / config["run_id"]
    if directory.exists() and not arguments.resume:
        require(directory.is_dir() and all(path.is_file() and path.name in {"console.log", "run.lock"} for path in directory.iterdir()),
                "New runs may contain only queue console.log/run.lock; training artifacts require resume")
    reject_active_training()
    with run_lock(directory):
        require(not (directory / "result.json").exists(), "Completed run cannot be resumed/overwritten")
        if arguments.resume:
            verify_evidence(directory, config)
            require(load_json(directory / "config.json") == config and (directory / "last.pt").is_file(), "Resume requires exact config and durable last.pt")
        else:
            require(all(path.is_file() and path.name in {"console.log", "run.lock"} for path in directory.iterdir()),
                    "Existing training artifacts cannot be overwritten")
            for relative, payload in evidence_payloads(config):
                immutable_write(directory / "mixed_encoding_adapter" / relative, payload)
        reject_active_training()
        try:
            with inject_pipeline():
                trainer.run(config, ROOT, arguments.resume)
            validate_config(config)
            verify_evidence(directory, config)
        except Exception as error:
            trainer.atomic_json(directory / "error.json", {"state": "failed", "timestamp": trainer.now(), "error": repr(error),
                                "traceback": traceback.format_exc(), "entrypoint": "mixed_encoding.py train"})
            trainer.atomic_json(directory / "status.json", {"state": "failed", "updated_at": trainer.now(), "error": repr(error)})
            raise
    return 0


def load_evaluation_identity(run_id):
    directory = ROOT / "runs" / safe_run_id(run_id)
    config = validate_config(load_json(directory / "config.json"))
    require(config["run_id"] == run_id, "Run directory/config mismatch")
    verify_evidence(directory, config)
    train_metadata, _ = read_split_metadata(ROOT, "train")
    dev_metadata, _ = read_split_metadata(ROOT, "dev")
    completed = load_completed_run(ROOT, run_id, train_metadata, dev_metadata)
    require(completed.result["split_sha256"] == config["mixed_encoding"]["manifest_sha256"]
            and normalized_source_hashes(completed.result["source_hashes"]) == normalized_source_hashes(source_hashes()), "Completed run identity differs")
    for epoch, record in enumerate(completed.epochs):
        plan = load_json(directory / "mixed_encoding_adapter" / "allocations" / f"epoch_{epoch + 1:03d}.json")
        require(plan["sample_order_sha256"] == record["sample_order_sha256"], "Actual training sample order differs from allocation")
    checkpoint_hash = file_sha256(directory / "best.pt")
    checkpoint = torch.load(directory / "best.pt", map_location="cpu", weights_only=False)
    require(file_sha256(directory / "best.pt") == checkpoint_hash and checkpoint["config"] == config
            and checkpoint["best"] == completed.result["best"] and checkpoint["source_hashes"] == completed.result["source_hashes"]
            and checkpoint["split_sha256"] == completed.result["split_sha256"], "Checkpoint identity changed or differs")
    rows = read_split(MANIFEST, "dev")
    reference = read_reference(directory / "predictions_dev.csv", rows)
    require(reference is not None, "Stored original development predictions required")
    identity = {"run_id": run_id, "checkpoint_sha256": checkpoint_hash, "checkpoint_epoch": checkpoint["best"]["epoch"],
                "config_sha256": config_hash(config), "split_sha256": completed.result["split_sha256"],
                "source_hashes": source_hashes(), "mixed_encoding": config["mixed_encoding"], "runtime": runtime(),
                "training_file_sha256": {**completed.file_hashes, "best.pt": checkpoint_hash},
                "fixed_logit_threshold": 0.0, "aggregation": "mean_logit_per_image", "scope": "development only; no audit/test images",
                "input_pipeline": "original or one external stress then native128; no canonical transform"}
    return directory, config, checkpoint, rows, reference, identity


def evaluate_command(arguments):
    diagnostic = arguments.device == "cpu"
    require(arguments.num_workers >= 0 and (arguments.torch_threads is None or arguments.torch_threads > 0), "Invalid workers/threads")
    require(not diagnostic or arguments.num_workers == 0 and arguments.torch_threads in {None, 1, 2}, "CPU diagnostic uses zero workers and at most two threads")
    if not diagnostic:
        reject_active_training()
    directory = ROOT / "runs" / safe_run_id(arguments.run_id)
    require(directory.is_dir(), "Unknown run")
    with run_lock(directory):
        directory, config, checkpoint, rows, reference, identity = load_evaluation_identity(arguments.run_id)
        conditions = list(dict.fromkeys(["original", *arguments.conditions]))
        output = ROOT / "analysis" / "mixed_encoding_evaluations" / arguments.run_id / ("cpu_diagnostic" if diagnostic else "cuda")
        require(not any((output / condition).exists() for condition in conditions), "Evaluation results cannot be overwritten")
        threads = arguments.torch_threads or (2 if diagnostic else config.get("torch_threads", 8))
        torch.set_num_threads(threads)
        if diagnostic:
            torch.set_num_interop_threads(1)
            random.seed(config["seed"])
            np.random.seed(config["seed"])
            torch.random.default_generator.manual_seed(config["seed"])
        else:
            require(torch.cuda.is_available(), "CUDA unavailable")
            trainer.seed_everything(config["seed"])
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cuda.matmul.allow_tf32 = True
        device = torch.device(arguments.device)
        model = original_build_model("npr")
        model.load_state_dict(checkpoint["model"], strict=True)
        model = model.to(device)
        normalization = (torch.tensor(RGB_MEAN, device=device).reshape(1, 3, 1, 1),
                         torch.tensor(RGB_STD, device=device).reshape(1, 3, 1, 1))
        identity.update({"device": arguments.device, "precision_diagnostic": diagnostic,
                         "precision": "float32" if diagnostic or not config.get("amp", True) else config.get("amp_dtype", "bfloat16"),
                         "torch_threads": threads, "num_workers": arguments.num_workers})
        original_predictions = None
        for condition in conditions:
            if not diagnostic:
                reject_active_training()
            dataset = EvaluationDataset(ROOT / "data", rows, "native", 128, config["seed"], False, eval_crops=5, condition=condition)
            loader = DataLoader(dataset, batch_size=config["eval_batch_images"], shuffle=False, num_workers=arguments.num_workers,
                                pin_memory=not diagnostic, collate_fn=collate_images,
                                generator=torch.Generator().manual_seed(config["seed"] + 10000))
            if diagnostic:
                metrics, predictions = evaluate_cpu(model, loader, normalization, config["eval_forward_batch"])
            else:
                dtype = torch.bfloat16 if config["amp_dtype"] == "bfloat16" else torch.float16
                metrics, predictions = trainer.evaluate(model, loader, device, normalization, config["amp"], dtype, config["eval_forward_batch"])
                reject_active_training()
            require(all(math.isfinite(float(value)) for value in metrics.values()), "Nonfinite evaluation metrics")
            summary = {**identity, "condition": condition, "transformation": EVALUATION_CONDITIONS[condition], "metrics": metrics,
                       "finished_at": trainer.now(), "training_artifacts_modified": False}
            if condition == "original":
                original_predictions = predictions
                summary["comparison_with_training_csv"] = compare_predictions(predictions, reference, strict=not diagnostic)
                if diagnostic:
                    summary["checkpoint_precision_comparison"] = precision_metric_differences(metrics, checkpoint["best"])
                    summary["integrity_passed"] = None
                else:
                    summary["checkpoint_metric_check"] = compare_metrics(metrics, checkpoint["best"])
                    summary["integrity_passed"] = (summary["checkpoint_metric_check"]["consistent"]
                                                   and summary["comparison_with_training_csv"]["consistent"])
            else:
                summary["comparison_with_reevaluated_original"] = compare_predictions(predictions, original_predictions, strict=False)
            validate_config(config)
            for filename, checksum in identity["training_file_sha256"].items():
                require(file_sha256(directory / filename) == checksum, "Training artifact changed during evaluation")
            output.mkdir(parents=True, exist_ok=True)
            staging = output / ("attempt-" + uuid.uuid4().hex)
            staging.mkdir()
            trainer.write_predictions(staging / "predictions.csv", predictions)
            immutable_write(staging / "summary.json", json_bytes(summary))
            immutable_write(staging / "receipt.json", json_bytes({"checkpoint_sha256": identity["checkpoint_sha256"],
                            "files": {name: file_sha256(staging / name) for name in ("predictions.csv", "summary.json")}}))
            os.rename(staging, output / condition)
            print(json.dumps({"condition": condition, "metrics": metrics, "output": str(output / condition), "precision_diagnostic": diagnostic}), flush=True)
            if condition == "original" and not diagnostic:
                require(summary["integrity_passed"], "Original output differs from best/CSV; pressure evaluation stopped")
    return 0


def self_check():
    torch.set_num_threads(2)
    with (ROOT / "splits" / "train.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    validate_rows(rows)
    global_state = (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())
    chosen = [next(index for index, row in enumerate(rows) if int(row["label"]) == label) for label in (0, 1)]
    local_cases, sequences = {}, {}
    parent_logs = [json.loads(line) for line in (ROOT / "runs" / PARENT_ID / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    require([row["epoch"] for row in parent_logs] == list(range(1, 151)), "B05 must have 150 durable epochs")
    for seed in SEEDS:
        hashes = []
        for epoch in range(150):
            plan = epoch_allocation(rows, seed, epoch)
            quotas = np.asarray(plan["per_batch_class_quota"])
            independent_counts = Counter()
            for batch_index in range(175):
                generator = sample_rng(seed, epoch, batch_index, 23)
                event = generator.random()
                quality = int(generator.choice([85, 90, 95])) if event < 0.3 else None
                independent_counts[QUALITIES.index(quality)] += 1
            targets = np.asarray([16 * independent_counts[condition] for condition in range(4)])
            require(np.array_equal(quotas.sum(0), targets) and np.all(quotas.sum(1) == 16), "Independent quota verification failed")
            all_indices = []
            for batch_index, batch in enumerate(plan["batch_image_indices"]):
                all_indices.extend(batch)
                for label in (0, 1):
                    observed = Counter(plan["condition_by_image_index"][index] for index in batch if int(rows[index]["label"]) == label)
                    require([observed[condition] for condition in range(4)] == quotas[batch_index].tolist(), "Class/batch encoding balance failed")
            require(sorted(all_indices) == list(range(5600)), "Missing/duplicate exposures")
            if seed == 17:
                require(plan["sample_order_sha256"] == parent_logs[epoch]["sample_order_sha256"], "Allocation alters actual B05 sample order")
                for index in chosen:
                    condition = plan["condition_by_image_index"][index]
                    local_cases.setdefault((index, condition), (index, epoch, plan["batch_by_image_index"][index]))
            hashes.append(digest(json_bytes(plan)))
        sequences[str(seed)] = digest(json_bytes(hashes))
    require(len(local_cases) == 8, "Two selected images must exercise all four conditions across epochs")
    dataset = MixedEncodingDataset(ROOT / "data", rows, "native", 128, 17, True, 0.3)
    reference = ImageDataset(ROOT / "data", rows, "native", 128, 17, True, 0.3)
    require(type(pickle.loads(pickle.dumps(dataset))) is MixedEncodingDataset, "Dataset pickle roundtrip failed")
    keys, tensors = list(local_cases.values()), []
    for key in keys:
        index, epoch, batch_index = key
        plan = dataset.allocation(epoch)
        condition = plan["condition_by_image_index"][index]
        parent_batch = plan["parent_batch_condition_codes"].index(condition)
        actual = dataset[key]
        expected = reference[(index, epoch, parent_batch)]
        require(torch.equal(actual["images"], expected["images"]) and tuple(actual["images"].shape) == (1, 3, 128, 128),
                "Specified JPEG then unchanged parent geometry does not match")
        require(all(actual[field] == expected[field] for field in ("label", "image_id", "group_id", "small_image", "input_upsampled")), "Item metadata differs")
        require(torch.equal(dataset[key]["images"], actual["images"]), "Repeated access is not deterministic")
        tensors.append(actual["images"])
    for key, tensor in zip(reversed(keys), reversed(tensors)):
        require(torch.equal(dataset[key]["images"], tensor), "Allocation depends on access order")
    worker_batches = [[key] for key in keys]
    for workers in (0, 2):
        loader = DataLoader(dataset, batch_sampler=worker_batches, num_workers=workers, collate_fn=collate_images,
                            generator=torch.Generator().manual_seed(61720261119))
        for position, batch in enumerate(loader):
            require(torch.equal(batch["images"], tensors[position]) and batch["counts"].tolist() == [1], "Worker count changes transformed samples")
    require(random.getstate() == global_state[0], "Global Python RNG changed")
    current_numpy = np.random.get_state()
    require(current_numpy[0] == global_state[1][0] and np.array_equal(current_numpy[1], global_state[1][1])
            and current_numpy[2:] == global_state[1][2:], "Global NumPy RNG changed")
    require(torch.equal(torch.get_rng_state(), global_state[2]), "Global Torch RNG changed")
    require(not torch.cuda.is_initialized(), "Self-check must not initialize CUDA")
    print(json.dumps({"state": "passed", "seeds": list(SEEDS), "epochs_per_seed": 150, "allocations_checked": 450,
                      "per_seed_allocation_sequence_sha256": sequences, "exact_epoch_class_marginals": True,
                      "each_batch_class_quota_equal": True, "B05_sample_order_150_epochs_equal": True,
                      "unique_train_images_opened": 2, "original_parent_geometry_cases": len(keys),
                      "dataset_pickle_passed": True, "actual_loader_workers_checked": [0, 2],
                      "global_python_numpy_torch_rng_unchanged": True, "cuda_initialized": False,
                      "models_loaded_or_trained": 0, "dev_audit_test_images_opened": 0}))
    return 0


def main():
    parser = argparse.ArgumentParser(description="Exact-marginal, class-balanced mixed encoding for NPR; dedicated wrapper only.")
    commands = parser.add_subparsers(dest="command", required=True)
    configuration = commands.add_parser("config", help="Print hash-bound config; no image decoding or training")
    configuration.add_argument("--run-id", required=True)
    configuration.add_argument("--seed", type=int, choices=SEEDS, default=17)
    training = commands.add_parser("train", help="Run frozen trainer with only dataset/model bindings injected")
    training.add_argument("--config", type=Path, required=True)
    training.add_argument("--resume", action="store_true")
    evaluation = commands.add_parser("evaluate", help="Original/pressure dev evaluation; no canonical transform")
    evaluation.add_argument("--run-id", required=True)
    evaluation.add_argument("--conditions", nargs="+", choices=tuple(EVALUATION_CONDITIONS), default=list(EVALUATION_CONDITIONS))
    evaluation.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    evaluation.add_argument("--num-workers", type=int, default=0)
    evaluation.add_argument("--torch-threads", type=int)
    commands.add_parser("self-check", help="CPU-only 450-allocation audit plus two train images; no trained weights")
    arguments = parser.parse_args()
    if arguments.command == "config":
        print(json.dumps(make_config(arguments.run_id, arguments.seed), ensure_ascii=False, indent=2))
        return 0
    if arguments.command == "train":
        return train_command(arguments)
    if arguments.command == "evaluate":
        return evaluate_command(arguments)
    return self_check()


if __name__ == "__main__":
    raise SystemExit(main())

import argparse
from contextlib import contextmanager
import hashlib
import io
import json
import math
import msvcrt
import os
from pathlib import Path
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
from src.data import ImageDataset, RGB_MEAN, RGB_STD, collate_images, file_sha256, read_split
from src.models import build_model as original_build_model
from evaluate_dev import compare_metrics, compare_predictions, evaluate_cpu, precision_metric_differences, read_reference


MODEL_ALIAS = "npr_canonical95"
BASELINE = ROOT / "configs" / "npr_base_s17.json"
MANIFEST = ROOT / "splits" / "manifest.csv"
HELPER = ROOT / "scripts" / "evaluate_dev.py"
CONDITIONS = ("original", "jpeg95", "jpeg75", "resize075")
PIPELINE = {
    "name": "canonical95_full_image_v1",
    "decode": "Pillow RGB; no EXIF transpose",
    "canonical": {"format": "JPEG", "quality": 95, "subsampling": 2,
                  "optimize": False, "progressive": False, "decode": "RGB"},
    "order": ["decode_rgb", "external_stress_if_evaluating", "canonical95", "native128_geometry", "rgb_normalization"],
    "train_external_stress": "original", "dev_selection_external_stress": "original",
    "input_mode": "native", "input_size": 128, "eval_crops": 5,
    "random_jpeg_probability": 0.0, "loss": "binary_cross_entropy_with_logits",
    "threshold": "logit >= 0", "aggregation": "mean_logit_per_image",
    "checkpoint_selection": "canonical95 dev accuracy, then lower canonical95 dev BCE",
    "normalization": {"mean": list(RGB_MEAN), "std": list(RGB_STD)},
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def payload_json(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def config_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def source_hashes():
    return {str(path.relative_to(ROOT)): file_sha256(path) for path in sorted((ROOT / "src").rglob("*.py"))}


def runtime():
    return {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
            "torchvision": torchvision.__version__, "cuda": torch.version.cuda, "numpy": np.__version__,
            "pillow": pillow_version, "libjpeg": features.version_codec("jpg"),
            "libjpeg_turbo": features.version_feature("libjpeg_turbo")}


def safe_run_id(value):
    require(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value), "Unsafe run ID")
    require(value not in {".", ".."}, "Invalid run ID")
    return value


def load_json(path):
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    require(isinstance(value, dict), f"Expected JSON object: {path}")
    return value


def checked_bytes(path, checksum):
    require(isinstance(checksum, str) and re.fullmatch(r"[0-9a-f]{64}", checksum), f"Invalid hash for {path}")
    payload = path.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == checksum, f"Frozen file changed: {path}")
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
            canonical = any(part.endswith("/canonical95.py") or part == "canonical95.py" for part in command) and "train" in command
            if ordinary or canonical:
                project = str(ROOT).replace("\\", "/").casefold()
                if Path(process.cwd()).resolve() == ROOT or any(project in part for part in command):
                    blocked.append(process.pid)
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied as error:
            raise RuntimeError(f"Cannot exclude active trainer {process.pid}") from error
    require(not blocked, f"Active training prevents this GPU operation: {blocked}")


def make_config(run_id):
    baseline = load_json(BASELINE)
    safe_run_id(run_id)
    require(run_id != baseline["run_id"], "A new run ID is required")
    config = {**baseline, "run_id": run_id, "model": MODEL_ALIAS}
    config["canonical95"] = {
        "schema_version": "pj3-canonical95-v1", "required_entrypoint": "scripts/canonical95.py",
        "pipeline": PIPELINE,
        "adapter": {"sha256": file_sha256(Path(__file__)), "source_hashes": source_hashes(),
                    "development_helper_sha256": file_sha256(HELPER),
                    "baseline_config": "configs/npr_base_s17.json", "baseline_config_sha256": file_sha256(BASELINE),
                    "baseline_run_id": baseline["run_id"], "manifest_sha256": file_sha256(MANIFEST)},
        "runtime": runtime(),
    }
    validate_config(config)
    return config


def validate_config(config):
    safe_run_id(config["run_id"])
    require(config.get("model") == MODEL_ALIAS, "Dedicated model alias required; use canonical95.py")
    frozen = config.get("canonical95", {})
    require(set(frozen) == {"schema_version", "required_entrypoint", "pipeline", "adapter", "runtime"}, "Missing canonical95 freeze")
    require(frozen["schema_version"] == "pj3-canonical95-v1" and frozen["required_entrypoint"] == "scripts/canonical95.py",
            "Unsupported adapter contract")
    require(frozen["pipeline"] == PIPELINE and frozen["runtime"] == runtime(), "Frozen pipeline or runtime changed")
    adapter = frozen["adapter"]
    require(set(adapter) == {"sha256", "source_hashes", "development_helper_sha256", "baseline_config",
                            "baseline_config_sha256", "baseline_run_id", "manifest_sha256"}, "Incomplete adapter identity")
    checked_bytes(Path(__file__), adapter["sha256"])
    checked_bytes(HELPER, adapter["development_helper_sha256"])
    require(adapter["source_hashes"] == source_hashes(), "Frozen src changed")
    require(adapter["baseline_config"] == "configs/npr_base_s17.json", "Unsupported baseline")
    baseline = json.loads(checked_bytes(BASELINE, adapter["baseline_config_sha256"]).decode("utf-8-sig"))
    checked_bytes(MANIFEST, adapter["manifest_sha256"])
    require((ROOT / config.get("manifest", "splits/manifest.csv")).resolve() == MANIFEST.resolve(),
            "Training and evaluation must use the same frozen manifest")
    require(baseline.get("model") == "npr" and baseline.get("seed") == 17 and baseline.get("pairing") == "none"
            and baseline.get("jpeg_probability") == 0 and baseline.get("input_mode") == "native"
            and baseline.get("input_size") == 128 and baseline.get("eval_crops") == 5,
            "Only NPR p0/BCE/native128/seed17 baseline is supported")
    require(adapter["baseline_run_id"] == baseline["run_id"] and config["run_id"] != baseline["run_id"], "Baseline/run identity differs")
    require({key: value for key, value in config.items() if key not in {"run_id", "model", "canonical95"}}
            == {key: value for key, value in baseline.items() if key not in {"run_id", "model"}},
            "Only run_id/model/pipeline provenance may differ from frozen baseline")
    require(not any(config.get(key) for key in ("debug_train_per_class", "debug_dev_per_class", "limit_train", "limit_dev")),
            "Subset training is not a canonical comparison")
    return config


def jpeg_roundtrip(image, quality):
    with io.BytesIO() as buffer:
        image.save(buffer, format="JPEG", quality=quality, subsampling=2, optimize=False, progressive=False)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert("RGB")


def transform_image(image, condition):
    require(condition in CONDITIONS and image.mode == "RGB", "Expected RGB and declared external stress")
    original_size = image.size
    if condition in {"jpeg95", "jpeg75"}:
        image = jpeg_roundtrip(image, 95 if condition == "jpeg95" else 75)
    elif condition == "resize075":
        reduced = tuple(max(1, round(dimension * 0.75)) for dimension in original_size)
        image = image.resize(reduced, Image.Resampling.BILINEAR).resize(original_size, Image.Resampling.BILINEAR)
    image = jpeg_roundtrip(image, 95)
    require(image.size == original_size and image.mode == "RGB", "Canonical encoding changed dimensions/mode")
    return image


class Canonical95Dataset(ImageDataset):
    def __init__(self, data_root, rows, mode, size, seed=17, training=False,
                 jpeg_probability=0.0, eval_crops=5, cache_size=0, external_condition="original"):
        require(mode == "native" and size == 128 and seed == 17, "Only native128/seed17 is supported")
        require(jpeg_probability == 0 and eval_crops == 5, "Disable random JPEG and retain five-crop evaluation")
        require(rows and all(row["split"] in {"train", "dev"} for row in rows), "Only train/dev rows are permitted")
        require(all(row["split"] == ("train" if training else "dev") for row in rows), "Dataset split and purpose differ")
        require(external_condition in CONDITIONS and (not training or external_condition == "original"),
                "Training uses canonical95 without external stress")
        super().__init__(data_root, rows, mode, size, seed, training, jpeg_probability, eval_crops, cache_size)
        self.external_condition = external_condition

    def _image(self, index):
        return transform_image(super()._image(index), self.external_condition)


def canonical_builder(name):
    require(name == MODEL_ALIAS, "Canonical trainer requires its dedicated model alias")
    return original_build_model("npr")


@contextmanager
def inject_pipeline():
    original_dataset, original_builder = trainer.ImageDataset, trainer.build_model
    trainer.ImageDataset, trainer.build_model = Canonical95Dataset, canonical_builder
    try:
        yield
    finally:
        trainer.ImageDataset, trainer.build_model = original_dataset, original_builder


def evidence_payloads(config):
    frozen = config["canonical95"]
    adapter = frozen["adapter"]
    return {
        "wrapper_source.py": checked_bytes(Path(__file__), adapter["sha256"]),
        "development_helper.py": checked_bytes(HELPER, adapter["development_helper_sha256"]),
        "baseline_config.json": checked_bytes(BASELINE, adapter["baseline_config_sha256"]),
        "config_snapshot.json": payload_json(config),
        "identity.json": payload_json({"config_sha256": config_hash(config), "canonical95": frozen,
                                        "execution": "temporary src.train.ImageDataset/build_model injection; unchanged src.train.run"}),
    }


def verify_evidence(directory, config):
    for name, payload in evidence_payloads(config).items():
        require((directory / "canonical95_adapter" / name).read_bytes() == payload, f"Adapter evidence differs: {name}")


def train_command(arguments):
    config = validate_config(load_json(arguments.config.resolve()))
    directory = ROOT / "runs" / config["run_id"]
    require(not directory.exists() or arguments.resume, "Choose a new run ID; existing directory requires --resume")
    reject_active_training()
    with run_lock(directory):
        require(not (directory / "result.json").exists(), "Completed run cannot be resumed or overwritten")
        if arguments.resume:
            verify_evidence(directory, config)
            require(load_json(directory / "config.json") == config and (directory / "last.pt").is_file(),
                    "Resume requires exact persisted config and a durable last.pt")
        else:
            for name, payload in evidence_payloads(config).items():
                immutable_write(directory / "canonical95_adapter" / name, payload)
        reject_active_training()
        try:
            with inject_pipeline():
                trainer.run(config, ROOT, arguments.resume)
            validate_config(config)
            verify_evidence(directory, config)
        except Exception as error:
            trainer.atomic_json(directory / "error.json", {"state": "failed", "timestamp": trainer.now(),
                                "error": repr(error), "traceback": traceback.format_exc(), "entrypoint": "canonical95.py train"})
            trainer.atomic_json(directory / "status.json", {"state": "failed", "updated_at": trainer.now(), "error": repr(error)})
            raise
    return 0


def load_completed_identity(run_id):
    directory = ROOT / "runs" / safe_run_id(run_id)
    config = validate_config(load_json(directory / "config.json"))
    require(config["run_id"] == run_id, "Run directory/config identity differs")
    verify_evidence(directory, config)
    result, environment = load_json(directory / "result.json"), load_json(directory / "environment.json")
    require(result.get("state") == "completed" and result["run_id"] == run_id and result["epochs"] == config["epochs"],
            "Evaluate only a completed full-budget canonical run")
    source = source_hashes()
    split_hash = file_sha256(MANIFEST)
    for artifact in (result, environment):
        require(artifact["config_sha256"] == config_hash(config) and artifact["split_sha256"] == split_hash
                and artifact["source_hashes"] == source, "Run configuration/split/source identity differs")
    require(environment.get("pretrained_weights", "missing") is None, "Pretrained weights declaration differs")
    checkpoint_path = directory / "best.pt"
    checkpoint_hash = file_sha256(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    require(file_sha256(checkpoint_path) == checkpoint_hash, "Checkpoint changed while loading")
    require(checkpoint["config"] == config and checkpoint["split_sha256"] == split_hash
            and checkpoint["source_hashes"] == source and checkpoint["best"] == result["best"], "Checkpoint identity differs")
    rows = read_split(MANIFEST, "dev")
    require(len(rows) == environment["dev_images"], "Development scope differs")
    reference = read_reference(directory / "predictions_dev.csv", rows)
    require(reference is not None, "Training canonical development predictions are required")
    saved_prediction_check = compare_metrics(trainer.metric_values([row["label"] for row in reference], [row["logit"] for row in reference]),
                                             checkpoint["best"])
    hashes = {name: file_sha256(directory / name) for name in ("config.json", "environment.json", "result.json", "best.pt", "predictions_dev.csv")}
    identity = {"run_id": run_id, "checkpoint_sha256": checkpoint_hash, "checkpoint_epoch": checkpoint["best"]["epoch"],
                "config_sha256": config_hash(config), "split_sha256": split_hash, "source_hashes": source,
                "canonical95": config["canonical95"], "run_file_sha256": hashes, "runtime": runtime(),
                "scope": "development only; no audit or test images", "fixed_logit_threshold": 0.0,
                "aggregation": "mean_logit_per_image", "selection_condition": "original input passed through canonical95",
                "saved_training_csv_metric_check": saved_prediction_check}
    return directory, config, checkpoint, rows, reference, identity


def evaluate_command(arguments):
    diagnostic = arguments.device == "cpu"
    require(arguments.num_workers >= 0, "num-workers must be nonnegative")
    require(arguments.torch_threads is None or arguments.torch_threads > 0, "torch-threads must be positive")
    if diagnostic:
        require(arguments.num_workers == 0 and arguments.torch_threads in {None, 1, 2}, "CPU diagnostic uses zero workers and at most two threads")
    else:
        reject_active_training()
    run_directory = ROOT / "runs" / safe_run_id(arguments.run_id)
    require(run_directory.is_dir(), "Unknown run directory")
    with run_lock(run_directory):
        directory, config, checkpoint, rows, reference, identity = load_completed_identity(arguments.run_id)
        conditions = list(dict.fromkeys(["original", *arguments.conditions]))
        output_root = ROOT / "analysis" / "canonical95_evaluations" / arguments.run_id / ("cpu_diagnostic" if diagnostic else "cuda")
        require(not any((output_root / condition).exists() for condition in conditions), "Evaluation already exists; results are never overwritten")
        threads = arguments.torch_threads or (2 if diagnostic else config.get("torch_threads", 8))
        torch.set_num_threads(threads)
        if diagnostic:
            torch.set_num_interop_threads(1)
            random.seed(config["seed"])
            np.random.seed(config["seed"])
            torch.random.default_generator.manual_seed(config["seed"])
        else:
            require(torch.cuda.is_available(), "CUDA unavailable; use explicit CPU diagnostic if intended")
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
            dataset = Canonical95Dataset(ROOT / "data", rows, "native", 128, 17, False,
                                         eval_crops=5, external_condition=condition)
            loader = DataLoader(dataset, batch_size=config.get("eval_batch_images", 16), shuffle=False,
                                num_workers=arguments.num_workers, pin_memory=not diagnostic, collate_fn=collate_images,
                                generator=torch.Generator().manual_seed(config["seed"] + 10000))
            if diagnostic:
                metrics, predictions = evaluate_cpu(model, loader, normalization, config.get("eval_forward_batch", 64))
            else:
                amp_dtype = torch.bfloat16 if config.get("amp_dtype", "bfloat16") == "bfloat16" else torch.float16
                metrics, predictions = trainer.evaluate(model, loader, device, normalization, config.get("amp", True),
                                                        amp_dtype, config.get("eval_forward_batch", 64))
                reject_active_training()
            require(all(math.isfinite(float(value)) for value in metrics.values()), "Nonfinite canonical metrics")
            require(len(predictions) == len(rows) and [row["image_id"] for row in predictions] == [row["image_id"] for row in rows],
                    "Prediction coverage/order differs")
            summary = {**identity, "condition": condition, "metrics": metrics, "finished_at": trainer.now(),
                       "transformation": {"external": condition, "then": PIPELINE["canonical"], "then_geometry": "native128"},
                       "training_artifacts_modified": False,
                       "interpretation": "External stress precedes canonical95. Original means no external stress, not no canonical encoding."}
            if condition == "original":
                original_predictions = predictions
                summary["comparison_with_training_csv"] = compare_predictions(predictions, reference, strict=not diagnostic)
                if diagnostic:
                    summary["checkpoint_precision_comparison"] = precision_metric_differences(metrics, checkpoint["best"])
                    summary["integrity_passed"] = None
                else:
                    summary["checkpoint_metric_check"] = compare_metrics(metrics, checkpoint["best"])
                    summary["integrity_passed"] = (summary["checkpoint_metric_check"]["consistent"]
                                                   and summary["comparison_with_training_csv"]["consistent"]
                                                   and identity["saved_training_csv_metric_check"]["consistent"])
            else:
                summary["comparison_with_reevaluated_original"] = compare_predictions(predictions, original_predictions, strict=False)
            validate_config(config)
            verify_evidence(directory, config)
            for filename, checksum in identity["run_file_sha256"].items():
                require(file_sha256(directory / filename) == checksum, f"Training artifact changed during evaluation: {filename}")
            output_root.mkdir(parents=True, exist_ok=True)
            staging = output_root / ("attempt-" + uuid.uuid4().hex)
            staging.mkdir()
            trainer.write_predictions(staging / "predictions.csv", predictions)
            immutable_write(staging / "summary.json", payload_json(summary))
            immutable_write(staging / "receipt.json", payload_json({"config_sha256": config_hash(config), "checkpoint_sha256": identity["checkpoint_sha256"],
                            "files": {name: file_sha256(staging / name) for name in ("summary.json", "predictions.csv")}}))
            os.rename(staging, output_root / condition)
            print(json.dumps({"condition": condition, "metrics": metrics, "output": str(output_root / condition),
                              "precision_diagnostic": diagnostic}, ensure_ascii=False), flush=True)
            if condition == "original" and not diagnostic:
                require(summary["integrity_passed"], "Canonical original does not reproduce best/CSV; pressure evaluations stopped")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Dedicated frozen NPR seed17 canonical-Q95 train/dev pipeline; never use src.train for this config.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    configuration = subparsers.add_parser("config", help="Print a complete hash-bound config to stdout; no training or image decoding")
    configuration.add_argument("--run-id", required=True)
    training = subparsers.add_parser("train", help="Train using unchanged src.train.run with scoped dataset/model injection")
    training.add_argument("--config", type=Path, required=True)
    training.add_argument("--resume", action="store_true")
    evaluation = subparsers.add_parser("evaluate", help="Evaluate completed canonical run on development only")
    evaluation.add_argument("--run-id", required=True)
    evaluation.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=["original", "jpeg95", "jpeg75"])
    evaluation.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    evaluation.add_argument("--num-workers", type=int, default=0)
    evaluation.add_argument("--torch-threads", type=int)
    arguments = parser.parse_args()
    if arguments.command == "config":
        print(json.dumps(make_config(arguments.run_id), ensure_ascii=False, indent=2))
        return 0
    if arguments.command == "train":
        return train_command(arguments)
    return evaluate_command(arguments)


if __name__ == "__main__":
    raise SystemExit(main())

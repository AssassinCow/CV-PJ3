import argparse
import csv
import hashlib
import io
import json
import math
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil
import torch
from PIL import Image, __version__ as pillow_version
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import ImageDataset, RGB_MEAN, RGB_STD, collate_images, file_sha256, read_split
from src.models import build_model
from src.train import atomic_json, evaluate, metric_values, seed_everything, write_predictions


CONDITIONS = {
    "original": {"transform": "identity"},
    "jpeg95": {"transform": "full_image_jpeg", "quality": 95, "subsampling": 2},
    "jpeg75": {"transform": "full_image_jpeg", "quality": 75, "subsampling": 2},
    "resize075": {"transform": "full_image_downsample_restore", "scale": 0.75,
                  "resampling": "Pillow BILINEAR", "dimensions": "max(1, round(original * 0.75))"},
}


class EvaluationDataset(ImageDataset):
    def __init__(self, *arguments, condition, **keywords):
        super().__init__(*arguments, **keywords)
        self.condition = condition
        if self.training or any(row["split"] != "dev" for row in self.rows):
            raise ValueError("Evaluation accepts only development rows with training=False")
        for path in self.paths:
            if {part.casefold() for part in path.relative_to(self.allowed_root).parts} & {"audit", "test"}:
                raise ValueError(f"Audit/test image path rejected: {path}")

    def _image(self, index):
        image = super()._image(index)
        original_size = image.size
        if self.condition in {"jpeg95", "jpeg75"}:
            with io.BytesIO() as buffer:
                image.save(buffer, format="JPEG", quality=CONDITIONS[self.condition]["quality"], subsampling=2)
                buffer.seek(0)
                with Image.open(buffer) as compressed:
                    image = compressed.convert("RGB")
        elif self.condition == "resize075":
            reduced = tuple(max(1, round(dimension * 0.75)) for dimension in original_size)
            image = image.resize(reduced, Image.Resampling.BILINEAR).resize(original_size, Image.Resampling.BILINEAR)
        elif self.condition != "original":
            raise ValueError(f"Unknown evaluation condition: {self.condition}")
        if image.size != original_size:
            raise ValueError("Evaluation transform must preserve original dimensions and crop coordinates")
        return image


def reject_active_training(project):
    blocked = []
    for process in psutil.process_iter(["pid", "name"]):
        if "python" not in (process.info["name"] or "").casefold():
            continue
        try:
            command = process.cmdline()
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied as error:
            raise RuntimeError(f"Cannot inspect Python process {process.pid}; cannot rule out active training") from error
        is_trainer = any(argument == "src.train" for argument in command)
        is_trainer = is_trainer or any(argument.replace("\\", "/") == "src/train.py"
                                       or argument.replace("\\", "/").endswith("/src/train.py") for argument in command)
        if not is_trainer:
            continue
        try:
            working_directory = Path(process.cwd()).resolve()
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied:
            working_directory = None
        project_text = str(project).casefold().replace("\\", "/")
        references_project = any(project_text in argument.casefold().replace("\\", "/") for argument in command)
        if references_project or working_directory == project or working_directory is None:
            blocked.append(process.pid)
    if blocked:
        raise RuntimeError(f"Active src.train processes prevent GPU evaluation: {blocked}")


def load_identity(run_id):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id) or run_id in {".", ".."}:
        raise ValueError("--run-id must be a single existing run directory name")
    directory = (ROOT / "runs" / run_id).resolve()
    if not directory.is_relative_to((ROOT / "runs").resolve()):
        raise ValueError("Run directory escapes project runs")
    config_path = directory / "config.json"
    environment_path = directory / "environment.json"
    checkpoint_path = directory / "best.pt"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    environment = json.loads(environment_path.read_text(encoding="utf-8"))
    if config["run_id"] != run_id:
        raise ValueError("Run directory and configuration run_id differ")
    manifest = (ROOT / config.get("manifest", "splits/manifest.csv")).resolve()
    if not manifest.is_relative_to((ROOT / "splits").resolve()):
        raise ValueError("Manifest must remain within project splits")
    if {part.casefold() for part in manifest.relative_to(ROOT).parts} & {"audit", "test"}:
        raise ValueError("Audit/test manifest path rejected")
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    split_hash = file_sha256(manifest)
    source_hashes = {str(path.relative_to(ROOT)): file_sha256(path)
                     for path in sorted((ROOT / "src").rglob("*.py"))}
    if environment["config_sha256"] != config_hash or environment["split_sha256"] != split_hash:
        raise ValueError("Run environment configuration or split hash mismatch")
    if environment["source_hashes"] != source_hashes:
        raise ValueError("Run environment source hashes differ from current src")
    checkpoint_hash = file_sha256(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if file_sha256(checkpoint_path) != checkpoint_hash:
        raise RuntimeError("Checkpoint changed while it was being read")
    if checkpoint["config"] != config or checkpoint["split_sha256"] != split_hash:
        raise ValueError("Best checkpoint configuration or split differs from run metadata")
    if checkpoint["source_hashes"] != source_hashes:
        raise ValueError("Best checkpoint source hashes differ from current src")
    rows = read_split(manifest, "dev")
    if config.get("debug_dev_per_class"):
        rows = [row for label in (0, 1) for row in
                [item for item in rows if int(item["label"]) == label][:config["debug_dev_per_class"]]]
    if len(rows) != environment["dev_images"]:
        raise ValueError("Development image count differs from run environment")
    identity = {"run_id": run_id, "checkpoint": str(checkpoint_path),
                "checkpoint_sha256": checkpoint_hash, "checkpoint_epoch": checkpoint["best"]["epoch"],
                "config_sha256": config_hash, "split_sha256": split_hash, "source_hashes": source_hashes,
                "environment_sha256": file_sha256(environment_path),
                "script_sha256": file_sha256(Path(__file__)), "pillow": pillow_version,
                "torch": torch.__version__, "training_torch": environment["torch"],
                "scope": "dev images only; no audit/test images read", "fixed_logit_threshold": 0.0,
                "aggregation": "mean logit over original deduplicated evaluation crop coordinates",
                "crop_policy": {"input_mode": config["input_mode"], "input_size": config["input_size"],
                                "eval_crops": config.get("eval_crops", 5)}}
    return directory, config, checkpoint, rows, identity


def read_reference(path, development_rows):
    if not path.exists():
        return None
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = {row["image_id"]: row for row in development_rows}
    if len(rows) != len(expected) or len({row["image_id"] for row in rows}) != len(rows):
        raise ValueError("Training predictions CSV has missing or duplicate development identifiers")
    if {row["image_id"] for row in rows} != set(expected):
        raise ValueError("Training predictions CSV includes non-development identifiers")
    for row in rows:
        row["label"] = int(row["label"])
        row["prediction"] = int(row["prediction"])
        row["logit"] = float(row["logit"])
        row["view_count"] = int(row["view_count"])
        if not math.isfinite(row["logit"]) or row["prediction"] != int(row["logit"] >= 0):
            raise ValueError("Training CSV has nonfinite logits or inconsistent threshold predictions")
        if row["label"] != int(expected[row["image_id"]]["label"]):
            raise ValueError("Training CSV label differs from development manifest")
        if row["group_id"] != expected[row["image_id"]]["group_id"]:
            raise ValueError("Training CSV group differs from development manifest")
    return rows


def compare_predictions(rows, reference, strict=True):
    reference_by_id = {row["image_id"]: row for row in reference}
    if len(reference_by_id) != len(rows) or set(reference_by_id) != {row["image_id"] for row in rows}:
        raise ValueError("Prediction comparison requires identical development identifiers")
    ordered = [reference_by_id[row["image_id"]] for row in rows]
    actual = np.asarray([row["logit"] for row in rows], dtype=np.float64)
    expected = np.asarray([row["logit"] for row in ordered], dtype=np.float64)
    changes = np.asarray([row["prediction"] != saved["prediction"] for row, saved in zip(rows, ordered)])
    metadata_fields = ("label", "group_id", "view_count")
    metadata_equal = all(all(row[field] == saved[field] for field in metadata_fields)
                         for row, saved in zip(rows, ordered))
    comparison = {"images": len(rows), "flipped_images": int(changes.sum()), "flip_rate": float(changes.mean()),
            "real_flip_rate": float(changes[[row["label"] == 0 for row in rows]].mean()),
            "fake_flip_rate": float(changes[[row["label"] == 1 for row in rows]].mean()),
            "mean_absolute_logit_difference": float(np.abs(actual - expected).mean()),
            "max_absolute_logit_difference": float(np.abs(actual - expected).max()),
            "metadata_equal": metadata_equal}
    if strict:
        close = np.isclose(actual, expected, rtol=1e-5, atol=1e-5)
        comparison.update({"logit_mismatches": int((~close).sum()), "logit_rtol": 1e-5, "logit_atol": 1e-5,
                           "consistent": bool(close.all() and not changes.any() and metadata_equal)})
    else:
        comparison["comparison_mode"] = "diagnostic differences only; numerical equivalence is not required"
    return comparison


def compare_metrics(metrics, reference):
    comparisons = {}
    for name, value in metrics.items():
        tolerance = 1e-5 if name == "bce" else 1e-8
        expected = reference.get(name)
        comparisons[name] = {"actual": value, "expected": expected, "absolute_tolerance": tolerance,
                             "consistent": expected is not None and math.isfinite(float(expected))
                             and abs(value - expected) <= tolerance}
    return {"consistent": all(item["consistent"] for item in comparisons.values()), "metrics": comparisons}


def precision_metric_differences(metrics, reference):
    return {"comparison_mode": "CPU float32 versus saved GPU metrics; diagnostic only",
            "metrics": {name: {"actual": value, "expected": reference[name], "difference": value - reference[name]}
                        for name, value in metrics.items()},
            "accuracy_difference_percentage_points": 100 * (metrics["accuracy"] - reference["accuracy"])}


def evaluate_cpu(model, loader, normalization, max_batch):
    model.eval()
    rows = []
    with torch.inference_mode():
        for batch in loader:
            images = batch["images"]
            outputs = []
            for start in range(0, len(images), max_batch):
                selected = (images[start:start + max_batch] - normalization[0]) / normalization[1]
                outputs.append(model(selected).float().reshape(-1))
            view_logits = torch.cat(outputs)
            image_logits = torch.zeros(len(batch["labels"]))
            image_logits.index_add_(0, batch["owners"], view_logits)
            image_logits /= batch["counts"]
            for index, logit in enumerate(image_logits.tolist()):
                rows.append({"image_id": batch["image_ids"][index], "group_id": batch["group_ids"][index],
                             "label": int(batch["labels"][index]), "logit": logit, "prediction": int(logit >= 0),
                             "view_count": int(batch["counts"][index]), "small_image": batch["small_images"][index],
                             "input_upsampled": batch["input_upsampled"][index]})
    return metric_values([row["label"] for row in rows], [row["logit"] for row in rows]), rows


def main():
    parser = argparse.ArgumentParser(description="Reevaluate a frozen best.pt on development images only. "
                                     "Always validates original predictions first; never writes training artifacts.")
    parser.add_argument("--run-id", required=True, help="Existing directory name under project runs/")
    parser.add_argument("--conditions", nargs="+", choices=tuple(CONDITIONS),
                        default=["original", "jpeg95", "jpeg75"],
                        help="original is always included first; resize075 is optional")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers; default 0")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda",
                        help="CPU uses float32 and separate evaluations_cpu output for precision diagnostics")
    parser.add_argument("--torch-threads", type=int, help="CPU defaults to 2 and permits at most 2 during GPU training")
    arguments = parser.parse_args()
    if arguments.num_workers < 0:
        parser.error("--num-workers must be nonnegative")
    cpu_diagnostic = arguments.device == "cpu"
    if arguments.torch_threads is not None and arguments.torch_threads < 1:
        parser.error("--torch-threads must be positive")
    if cpu_diagnostic and arguments.num_workers != 0:
        parser.error("CPU diagnostics require --num-workers 0 to protect concurrent training")
    if cpu_diagnostic and arguments.torch_threads is not None and arguments.torch_threads > 2:
        parser.error("CPU diagnostics permit at most 2 Torch threads during GPU training")
    if not cpu_diagnostic:
        reject_active_training(ROOT)
    directory, config, checkpoint, development_rows, identity = load_identity(arguments.run_id)
    reference_path = directory / "predictions_dev.csv"
    reference_hash = file_sha256(reference_path) if reference_path.exists() else None
    reference = read_reference(reference_path, development_rows)
    conditions = list(dict.fromkeys(["original", *arguments.conditions]))
    output_base = (ROOT / "analysis" / ("evaluations_cpu" if cpu_diagnostic else "evaluations")).resolve()
    output_root = (output_base / arguments.run_id).resolve()
    if not output_root.is_relative_to(output_base):
        raise ValueError("Evaluation output escapes the device-specific analysis directory")
    if any((output_root / condition).exists() for condition in conditions):
        raise FileExistsError("An evaluation condition directory already exists; preserve or relocate it before rerunning")
    threads = arguments.torch_threads or (2 if cpu_diagnostic else config.get("torch_threads", 8))
    torch.set_num_threads(threads)
    if cpu_diagnostic:
        torch.set_num_interop_threads(1)
        random.seed(config["seed"])
        np.random.seed(config["seed"])
        torch.random.default_generator.manual_seed(config["seed"])
    else:
        seed_everything(config["seed"])
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = True
        reject_active_training(ROOT)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required to match the training evaluation contract")
    device = torch.device(arguments.device)
    identity.update({"device": arguments.device, "torch_threads": threads, "num_workers": arguments.num_workers,
                     "precision": "float32" if cpu_diagnostic else config.get("amp_dtype", "bfloat16"),
                     "precision_diagnostic": cpu_diagnostic,
                     "interpretation": "Reencoding preserves earlier JPEG history; degradation alone does not establish a format shortcut."})
    model = build_model(config["model"])
    model.load_state_dict(checkpoint["model"], strict=True)
    model = model.to(device)
    normalization = (torch.tensor(RGB_MEAN, device=device).reshape(1, 3, 1, 1),
                     torch.tensor(RGB_STD, device=device).reshape(1, 3, 1, 1))
    amp = config.get("amp", True) and not cpu_diagnostic
    amp_dtype = torch.bfloat16 if config.get("amp_dtype", "bfloat16") == "bfloat16" else torch.float16
    original_predictions = None
    all_consistent = True
    for condition in conditions:
        if not cpu_diagnostic:
            reject_active_training(ROOT)
        dataset = EvaluationDataset(ROOT / "data", development_rows, config["input_mode"], config["input_size"],
                                    config["seed"], False, eval_crops=config.get("eval_crops", 5), condition=condition)
        loader = DataLoader(dataset, batch_size=config.get("eval_batch_images", 16), shuffle=False,
                            num_workers=arguments.num_workers, pin_memory=not cpu_diagnostic, collate_fn=collate_images,
                            generator=torch.Generator().manual_seed(config["seed"] + 10000))
        if cpu_diagnostic:
            metrics, predictions = evaluate_cpu(model, loader, normalization, config.get("eval_forward_batch", 64))
        else:
            metrics, predictions = evaluate(model, loader, device, normalization, amp, amp_dtype,
                                            config.get("eval_forward_batch", 64))
        if any(not math.isfinite(float(value)) for value in metrics.values()):
            raise FloatingPointError("Nonfinite development evaluation metrics")
        summary = {**identity, "condition": condition, "transformation": CONDITIONS[condition], "metrics": metrics,
                   "finished_at": datetime.now(timezone.utc).isoformat(), "training_csv_sha256": reference_hash,
                   "original_dimensions_preserved": True, "training_artifacts_modified": False}
        if reference is not None:
            summary["comparison_with_training_csv"] = compare_predictions(predictions, reference, strict=not cpu_diagnostic)
        if condition == "original":
            original_predictions = predictions
            if cpu_diagnostic:
                summary["checkpoint_precision_comparison"] = precision_metric_differences(metrics, checkpoint["best"])
            else:
                summary["checkpoint_metric_check"] = compare_metrics(metrics, checkpoint["best"])
            summary["training_csv_available"] = reference is not None
            if reference is not None:
                reference_metrics = metric_values([row["label"] for row in reference],
                                                  [row["logit"] for row in reference])
                summary["training_csv_metric_check"] = compare_metrics(reference_metrics, checkpoint["best"])
            all_consistent = True if cpu_diagnostic else summary["checkpoint_metric_check"]["consistent"]
            if reference is not None:
                all_consistent = all_consistent and summary["training_csv_metric_check"]["consistent"]
                if not cpu_diagnostic:
                    all_consistent = all_consistent and summary["comparison_with_training_csv"]["consistent"]
            summary["artifact_integrity_passed" if cpu_diagnostic else "integrity_passed"] = all_consistent
        else:
            summary["comparison_with_reevaluated_original"] = compare_predictions(predictions, original_predictions, strict=False)
        if file_sha256(directory / "best.pt") != identity["checkpoint_sha256"]:
            raise RuntimeError("Checkpoint changed during evaluation; output rejected")
        output = output_root / condition
        output.mkdir(parents=True, exist_ok=False)
        write_predictions(output / "predictions.csv", predictions)
        atomic_json(output / "summary.json", summary)
        print(json.dumps({"condition": condition, "metrics": metrics, "output": str(output)}, ensure_ascii=False), flush=True)
        if condition == "original" and not cpu_diagnostic and not summary["checkpoint_metric_check"]["consistent"]:
            raise RuntimeError(f"Original evaluation disagrees with best.pt metrics; inspect {output / 'summary.json'}")
    if not all_consistent:
        print("Training CSV differs from best checkpoint; evaluation outputs preserve the discrepancy.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

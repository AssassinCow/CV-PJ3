import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import msvcrt
import os
from pathlib import Path
import platform
import re
import sys
import uuid

import numpy as np
from PIL import __version__ as pillow_version
import psutil
import sklearn
import torch
import torchvision
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.data import ImageDataset, RGB_MEAN, RGB_STD, collate_images, file_sha256
from src.models import build_model
from src.train import evaluate, metric_values, seed_everything, write_predictions
from compare_cohort import assert_metrics_equal, compare_keys, load_completed_run, normalized_config, normalized_source_hashes


SCHEMA = "pj3-final-audit-v1"
ARMS = ("C0", "C1", "C2")
PAIRING = {"C0": "none", "C1": "random", "C2": "matched"}
METRICS = ("accuracy", "bce", "auc", "real_recall", "fake_recall")
DATA_FILES = {
    "manifest": "splits/manifest.csv",
    "split_metadata": "splits/meta.json",
    "exposure_ids": "splits/exploration_used_ids.csv",
    "training_labels": "data/train_labels.csv",
    "training_metadata": "analysis/data_audit/training_image_metadata.json",
}
RUN_FILES = {
    "config_file_sha256": "config.json", "result_sha256": "result.json",
    "environment_sha256": "environment.json", "metrics_sha256": "metrics.jsonl",
    "dev_predictions_sha256": "predictions_dev.csv", "status_sha256": "status.json",
    "checkpoint_sha256": "best.pt",
}
DEVELOPMENT_FILES = {"dev_original_summary_sha256": "summary.json",
                     "dev_original_predictions_sha256": "predictions.csv"}
EVAL_DEFAULTS = {"eval_crops": 5, "eval_batch_images": 16, "eval_forward_batch": 64,
                 "amp": True, "amp_dtype": "bfloat16"}
INPUT_FIELDS = ("input_mode", "input_size", "eval_crops", "eval_batch_images", "eval_forward_batch", "amp", "amp_dtype")
POLICY = {"report_all_runs": True, "no_threshold_tuning": True,
          "no_checkpoint_selection": True, "no_audit_winner_selection": True}
OUTPUT_ROOT = ROOT / "analysis" / "final_audit"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def valid_hash(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def safe_name(value):
    require(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value),
            f"Unsafe name: {value!r}")
    require(value not in {".", ".."}, "Invalid directory name")
    return value


def json_payload(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def parse_json(payload, context):
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f"Duplicate JSON key {key!r}: {context}")
            result[key] = value
        return result

    value = json.loads(payload.decode("utf-8-sig"), object_pairs_hook=unique_object)
    require(isinstance(value, dict), f"Expected object: {context}")
    return value


def csv_rows(payload):
    return list(csv.DictReader(io.StringIO(payload.decode("utf-8-sig"))))


def resolved_project_file(relative):
    require(isinstance(relative, str) and not Path(relative).is_absolute(), "Expected a project-relative file")
    path = (ROOT / relative).resolve()
    require(path.is_relative_to(ROOT), f"Path escapes project: {relative}")
    return path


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


def verify_or_write(path, payload, resume):
    if path.exists():
        require(resume and path.read_bytes() == payload, f"Immutable artifact differs: {path}")
    else:
        immutable_write(path, payload)


def append_event(directory, event):
    with (directory / "events.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"timestamp": utc_now(), **event}, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def checked_bytes(path, expected):
    require(valid_hash(expected), f"Missing or invalid SHA-256 for {path}")
    payload = path.read_bytes()
    require(digest(payload) == expected, f"File hash differs: {path}")
    return payload


def reject_active_training():
    blocked = []
    for process in psutil.process_iter(["pid", "name"]):
        if process.pid == os.getpid() or "python" not in (process.info["name"] or "").casefold():
            continue
        try:
            command = process.cmdline()
            normalized = [argument.replace("\\", "/").casefold() for argument in command]
            trainer = "src.train" in normalized or any(argument.endswith("/src/train.py") or argument == "src/train.py"
                                                       for argument in normalized)
            scheduler = any(Path(argument).name in {"run_queue.py", "wait_and_queue.py"} for argument in normalized)
            if not trainer and not scheduler:
                continue
            project_text = str(ROOT).replace("\\", "/").casefold()
            if any(project_text in argument for argument in normalized) or Path(process.cwd()).resolve() == ROOT:
                blocked.append({"pid": process.pid, "kind": "trainer" if trainer else "queue"})
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied as error:
            raise RuntimeError(f"Cannot exclude active training process {process.pid}") from error
    require(not blocked, f"Active project training or queue prevents audit: {blocked}")


def read_plan(path, arguments):
    raw = path.read_bytes()
    plan = parse_json(raw, path)
    expected = {"schema_version", "audit_id", "frozen_at", "selection", "decision_policy", "metric",
                "evaluation", "data_files", "history_sources", "implementation", "runs"}
    require(set(plan) == expected and plan["schema_version"] == SCHEMA, "Incomplete or unsupported audit plan")
    safe_name(plan["audit_id"])
    frozen_at = datetime.fromisoformat(plan["frozen_at"].replace("Z", "+00:00"))
    require(frozen_at.tzinfo is not None and frozen_at <= datetime.now(timezone.utc), "frozen_at must be a past UTC-aware timestamp")
    require(plan["decision_policy"] == POLICY, "Audit cannot tune, select, or omit declared runs")
    require(plan["metric"] == {"primary": "accuracy", "logit_threshold": 0.0, "prediction_rule": "logit >= 0",
                                "real_label": 0, "fake_label": 1}, "Metric and threshold must be frozen")
    selection = plan["selection"]
    require(set(selection) == {"selected_arm", "reason", "development_evidence", "development_evidence_sha256"},
            "Development-based selection must be declared before audit")
    require(selection["selected_arm"] in ARMS and isinstance(selection["reason"], str) and selection["reason"].strip(),
            "Preselected arm and explanation are required")
    evidence_path = resolved_project_file(selection["development_evidence"])
    require(evidence_path.is_relative_to(ROOT / "analysis") or evidence_path.is_relative_to(ROOT / "research"),
            "Development evidence must be an analysis/research artifact")
    require(not evidence_path.is_relative_to(OUTPUT_ROOT), "Audit outputs cannot justify the preselection")
    checked_bytes(evidence_path, selection["development_evidence_sha256"])
    protocol = plan["evaluation"]
    protocol_keys = {"split", "condition", "dataset", "aggregation", "normalization", "device", "precision",
                     "cpu_diagnostic", "num_workers", "torch_threads", "cudnn_benchmark", "cudnn_deterministic",
                     "cuda_matmul_allow_tf32"}
    require(set(protocol) == protocol_keys, "Evaluation protocol must specify every supported field")
    require(protocol["split"] == "audit" and protocol["condition"] == "original", "Final audit is original-image audit only")
    require(protocol["dataset"] == "src.data.ImageDataset" and protocol["aggregation"] == "mean_logit_per_image",
            "Unsupported data/aggregation protocol")
    require(protocol["normalization"] == {"mean": list(RGB_MEAN), "std": list(RGB_STD)}, "Normalization differs")
    require(protocol["device"] == arguments.device, "Execution device differs from frozen protocol")
    require(type(protocol["num_workers"]) is int and 0 <= protocol["num_workers"] <= 16, "Invalid worker count")
    require(type(protocol["torch_threads"]) is int and 1 <= protocol["torch_threads"] <= 32, "Invalid thread count")
    require(protocol["cudnn_benchmark"] is False and protocol["cudnn_deterministic"] is True
            and protocol["cuda_matmul_allow_tf32"] is True, "CUDA flags must match training evaluation")
    if arguments.device == "cpu":
        require(arguments.cpu_diagnostic and protocol["cpu_diagnostic"] is True and protocol["precision"] == "float32",
                "CPU audit requires an explicitly frozen diagnostic protocol and --cpu-diagnostic")
        require(protocol["num_workers"] == 0 and protocol["torch_threads"] <= 2, "CPU diagnostics use zero workers and at most two threads")
    else:
        require(not arguments.cpu_diagnostic and protocol["cpu_diagnostic"] is False
                and protocol["precision"] == "training_amp", "CUDA must use each run's frozen training AMP settings")
    implementation = plan["implementation"]
    require(set(implementation) == {"evaluator_sha256", "cohort_validator_sha256", "dev_evaluator_sha256", "source_hashes"},
            "Missing implementation freeze")
    require(file_sha256(Path(__file__)) == implementation["evaluator_sha256"], "Evaluator changed after plan freeze")
    require(file_sha256(ROOT / "scripts" / "compare_cohort.py") == implementation["cohort_validator_sha256"],
            "Cohort validator changed after plan freeze")
    require(file_sha256(ROOT / "scripts" / "evaluate_dev.py") == implementation["dev_evaluator_sha256"],
            "Development evaluator changed after plan freeze")
    current_sources = {str(source.relative_to(ROOT)): file_sha256(source) for source in sorted((ROOT / "src").rglob("*.py"))}
    require(normalized_source_hashes(current_sources) == normalized_source_hashes(implementation["source_hashes"]),
            "Training source files changed after plan freeze")
    require(set(plan["data_files"]) == set(DATA_FILES), "Every data metadata file must be frozen")
    for role, relative in DATA_FILES.items():
        entry = plan["data_files"][role]
        require(set(entry) == {"path", "sha256"} and entry["path"] == relative and valid_hash(entry["sha256"]),
                f"Unexpected metadata reference for {role}")
    require(isinstance(plan["history_sources"], list) and plan["history_sources"], "Original exposure history references are required")
    require(isinstance(plan["runs"], list) and len(plan["runs"]) == 9, "Exactly three seeds in C0/C1/C2 must be frozen")
    return plan, raw, digest(raw), current_sources


def validate_data(plan):
    payloads = {role: checked_bytes(ROOT / entry["path"], entry["sha256"]) for role, entry in plan["data_files"].items()}
    rows = csv_rows(payloads["manifest"])
    metadata = parse_json(payloads["split_metadata"], "split metadata")
    cached = parse_json(payloads["training_metadata"], "training metadata")
    require(rows and all({"image_id", "label", "image_path", "group_id", "split", "previously_explored"}.issubset(row)
                         for row in rows), "Split manifest fields are incomplete")
    indexed = {row["image_id"]: row for row in rows}
    require(len(indexed) == len(rows) and all(indexed), "Empty or duplicate image identifiers")
    partitions = {split: [row for row in rows if row["split"] == split] for split in ("train", "dev", "audit")}
    require(sum(map(len, partitions.values())) == len(rows), "Unknown split values")
    allowed_root = (ROOT / "data" / "dataset" / "train").resolve()
    paths, groups, exposed_groups, marked = {}, {}, set(), set()
    for row in rows:
        require(row["label"] in {"0", "1"} and row["group_id"], "Invalid label/group")
        require(row["previously_explored"].casefold() in {"0", "1", "false", "true"}, "Exposure flag must be explicit")
        path = (ROOT / "data" / row["image_path"]).resolve()
        require(path.is_relative_to(allowed_root), "Only original competition-training image paths are allowed")
        require(path not in paths, "Duplicate resolved image paths in manifest")
        paths[path] = row["image_id"]
        group = row["group_id"]
        require(group not in groups or groups[group] == row["split"], "A group crosses train/dev/audit boundaries")
        groups[group] = row["split"]
        if row["previously_explored"].casefold() in {"1", "true"}:
            marked.add(row["image_id"])
            exposed_groups.add(group)
    for split, selected in partitions.items():
        require(selected and {row["label"] for row in selected} == {"0", "1"}, f"Both labels required in {split}")
        require(len(selected) == metadata["splits"][split]["images"], f"{split} size differs from frozen metadata")
    require(not ({row["group_id"] for row in partitions["audit"]} & exposed_groups), "Historical exposure group in audit")
    exposures = csv_rows(payloads["exposure_ids"])
    exposed_ids = {row["image_id"] for row in exposures}
    require(len(exposed_ids) == len(exposures) and exposed_ids == marked, "Exposure list and manifest flags differ")
    require(len(exposed_ids) == metadata["historically_explored_ids"], "Historical exposure count differs")
    require(len(exposed_groups) == metadata["historically_explored_groups"], "Historical exposure group count differs")
    require(plan["history_sources"] == metadata["history_sources"], "Original exposure-history references differ")
    historical_ids = set()
    for history in plan["history_sources"]:
        require(set(history) == {"path", "sha256"}, "Unexpected historical source schema")
        path = Path(history["path"]).resolve()
        require(path.suffix.casefold() in {".csv", ".json"} and not path.is_relative_to(allowed_root),
                "Exposure source must be a metadata CSV/JSON")
        payload = checked_bytes(path, history["sha256"])
        entries = csv_rows(payload) if path.suffix.casefold() == ".csv" else json.loads(payload.decode("utf-8-sig"))
        require(isinstance(entries, list), "Expected historical ID records")
        historical_ids.update(entry["image_id"] for entry in entries)
        payloads["history_" + str(len(payloads))] = payload
    require(historical_ids == exposed_ids, "Original exposure records and sealed exposure IDs differ")
    labels = csv_rows(payloads["training_labels"])
    label_map = {row["image_id"]: row for row in labels}
    require(len(label_map) == len(labels) == len(rows) and set(label_map) == set(indexed), "Original labels and split differ")
    for image_id, row in indexed.items():
        require(int(row["label"]) == int(label_map[image_id]["label"])
                and row["image_path"].replace("\\", "/") == label_map[image_id]["image_path"].replace("\\", "/"),
                "Original label/path differs from split")
    records = cached["records"]
    cache_map = {record["image_id"]: record for record in records}
    require(len(cache_map) == len(records) == len(rows) and set(cache_map) == set(indexed), "Cached file identity coverage differs")
    byte_splits = {}
    for image_id, record in cache_map.items():
        row = indexed[image_id]
        require(valid_hash(record["file_sha256"]), "Missing original image byte hash")
        require(int(record["label"]) == int(row["label"])
                and record["image_path"].replace("\\", "/") == row["image_path"].replace("\\", "/"), "Cached identity differs")
        fingerprint = record["file_sha256"]
        require(fingerprint not in byte_splits or byte_splits[fingerprint] == row["split"], "Byte-identical image crosses splits")
        byte_splits[fingerprint] = row["split"]
    require(digest(payloads["manifest"]) == metadata["manifest_sha256"], "Manifest differs from split metadata")
    require(digest(payloads["training_labels"]) == metadata["training_manifest_sha256"] == cached["manifest_sha256"],
            "Original training label identity differs")
    fingerprint = digest("\n".join(f"{record['image_id']} {record['file_sha256']}" for record in records).encode())
    require(fingerprint == metadata["training_files_fingerprint_sha256"], "Training cache fingerprint differs")
    require(metadata.get("historical_exposure_note") and metadata.get("deduplication", {}).get("limitations"),
            "Historical exposure and near-duplicate limitations must be retained")
    return partitions, cache_map, metadata, payloads


def evaluation_settings(config):
    normalized = {**EVAL_DEFAULTS, **config}
    settings = {field: normalized[field] for field in INPUT_FIELDS}
    require(settings["input_mode"] in {"native", "global"} and type(settings["input_size"]) is int and settings["input_size"] >= 16,
            "Invalid model input configuration")
    require(settings["eval_crops"] in {1, 5} and settings["amp_dtype"] in {"bfloat16", "float16"}
            and type(settings["amp"]) is bool, "Invalid crop/AMP configuration")
    require(all(type(settings[field]) is int and settings[field] > 0 for field in ("eval_batch_images", "eval_forward_batch")),
            "Invalid evaluation batching")
    return settings


def validate_development_parity(entry, run, rows, plan, snapshots):
    directory = ROOT / "analysis" / "evaluations" / entry["run_id"] / "original"
    payloads = {filename: checked_bytes(directory / filename, entry[hash_field])
                for hash_field, filename in DEVELOPMENT_FILES.items()}
    summary = parse_json(payloads["summary.json"], "development original summary")
    expected = {"run_id": entry["run_id"], "checkpoint_sha256": entry["checkpoint_sha256"],
                "config_sha256": entry["config_sha256"], "environment_sha256": entry["environment_sha256"],
                "training_csv_sha256": entry["dev_predictions_sha256"],
                "split_sha256": plan["data_files"]["manifest"]["sha256"],
                "script_sha256": plan["implementation"]["dev_evaluator_sha256"],
                "checkpoint_epoch": run.result["best"]["epoch"], "condition": "original",
                "device": "cuda", "precision_diagnostic": False, "integrity_passed": True,
                "fixed_logit_threshold": 0.0, "training_csv_available": True,
                "transformation": {"transform": "identity"},
                "precision": run.config.get("amp_dtype", "bfloat16"),
                "pillow": pillow_version, "torch": torch.__version__, "training_torch": run.environment["torch"],
                "crop_policy": {key: entry["evaluation"][key] for key in ("input_mode", "input_size", "eval_crops")}}
    for field, value in expected.items():
        require(summary.get(field) == value, f"Original development parity identity differs: {entry['run_id']}/{field}")
    require(normalized_source_hashes(summary["source_hashes"]) == normalized_source_hashes(plan["implementation"]["source_hashes"]),
            "Development parity source differs")
    finished_at = datetime.fromisoformat(summary["finished_at"].replace("Z", "+00:00"))
    frozen_at = datetime.fromisoformat(plan["frozen_at"].replace("Z", "+00:00"))
    require(finished_at.tzinfo is not None and finished_at <= frozen_at, "Development parity must precede plan freeze")
    for field in ("checkpoint_metric_check", "training_csv_metric_check", "comparison_with_training_csv"):
        require(summary[field]["consistent"] is True, f"Original development parity failed: {field}")
    predictions = csv_rows(payloads["predictions.csv"])
    metrics = validate_predictions(predictions, rows, run.config)
    assert_metrics_equal(metrics, summary["metrics"], "development original recomputed metrics")
    for metric in (*METRICS, "images"):
        require(abs(float(metrics[metric]) - float(run.result["best"][metric])) <= (1e-5 if metric == "bce" else 1e-8),
                f"Development original metric differs: {metric}")
    reference = {row["image_id"]: row for row in csv_rows(checked_bytes(ROOT / "runs" / entry["run_id"] / "predictions_dev.csv",
                                                                       entry["dev_predictions_sha256"]))}
    for prediction in predictions:
        saved = reference[prediction["image_id"]]
        require(all(prediction[field] == saved[field] for field in ("label", "group_id", "prediction", "view_count")),
                "Development original metadata or decisions differ")
        require(bool(np.isclose(float(prediction["logit"]), float(saved["logit"]), rtol=1e-5, atol=1e-5)),
                "Development original checkpoint logits differ")
    for filename, payload in payloads.items():
        snapshots[f"development_original/{entry['run_id']}/{filename}"] = payload


def validate_runs(plan, partitions, current_sources):
    runs, identities, snapshots, seen = {}, [], {}, set()
    descriptor_statistics = {}
    train_by_id = {row["image_id"]: row for row in partitions["train"]}
    dev_by_id = {row["image_id"]: row for row in partitions["dev"]}
    for entry in plan["runs"]:
        required = {"run_id", "arm", "seed", "config_sha256", "evaluation",
                    "descriptor_statistics_sha256", *RUN_FILES, *DEVELOPMENT_FILES}
        require(set(entry) == required and entry["arm"] in ARMS, "Incomplete frozen run identity")
        run_id = safe_name(entry["run_id"])
        require(run_id not in seen and type(entry["seed"]) is int and entry["seed"] >= 0, "Duplicate run/invalid seed")
        seen.add(run_id)
        directory = (ROOT / "runs" / run_id).resolve()
        require(directory.is_relative_to((ROOT / "runs").resolve()), "Run path escapes project")
        for hash_field, filename in RUN_FILES.items():
            require(valid_hash(entry[hash_field]), f"Invalid {hash_field} for {run_id}")
            require(file_sha256(directory / filename) == entry[hash_field], f"Frozen artifact differs: {run_id}/{filename}")
        run = load_completed_run(ROOT, run_id, train_by_id, dev_by_id)
        for hash_field, filename in RUN_FILES.items():
            if filename in run.file_hashes:
                require(run.file_hashes[filename] == entry[hash_field], f"Validated artifact differs from plan: {run_id}/{filename}")
        require(run.config["seed"] == entry["seed"] and run.config.get("pairing", "none") == PAIRING[entry["arm"]],
                f"Declared arm/seed differs: {run_id}")
        require(run.result["config_sha256"] == entry["config_sha256"], f"Canonical config hash differs: {run_id}")
        require(run.result["split_sha256"] == plan["data_files"]["manifest"]["sha256"], "Run used different split")
        require(normalized_source_hashes(run.result["source_hashes"]) == normalized_source_hashes(current_sources),
                "Run used different source code")
        require(resolved_project_file(run.config.get("manifest", "splits/manifest.csv")) == ROOT / DATA_FILES["manifest"],
                "Run used an unsupported manifest path")
        require(evaluation_settings(run.config) == entry["evaluation"], f"Frozen input protocol differs: {run_id}")
        status = parse_json(checked_bytes(directory / "status.json", entry["status_sha256"]), "run status")
        require(status.get("state") == "completed" and status.get("run_id") == run_id
                and status.get("epochs") == run.config["epochs"], "Run status is incomplete")
        for field in ("config_sha256", "split_sha256", "source_hashes"):
            require(status[field] == run.result[field], f"Status identity differs: {run_id}")
        for field, actual in (("python", sys.version), ("torch", torch.__version__),
                              ("torchvision", torchvision.__version__), ("cuda", torch.version.cuda)):
            require(run.environment[field] == actual, f"Runtime differs from training: {field}")
        checkpoint = torch.load(directory / "best.pt", map_location="cpu", weights_only=False)
        require(checkpoint["config"] == run.config and checkpoint["split_sha256"] == run.result["split_sha256"],
                "Checkpoint configuration or split differs")
        require(normalized_source_hashes(checkpoint["source_hashes"]) == normalized_source_hashes(current_sources),
                "Checkpoint source identity differs")
        require(checkpoint["best"]["epoch"] == run.result["best"]["epoch"], "Checkpoint epoch differs from completed result")
        assert_metrics_equal(checkpoint["best"], run.result["best"], f"{run_id} checkpoint best")
        model = build_model(run.config["model"])
        model.load_state_dict(checkpoint["model"], strict=True)
        require(file_sha256(directory / "best.pt") == entry["checkpoint_sha256"], "Checkpoint changed during preflight")
        del checkpoint, model
        if entry["arm"] == "C0":
            require(entry["descriptor_statistics_sha256"] is None, "C0 has no pairing-statistics artifact")
        else:
            statistics_payload = checked_bytes(directory / "descriptor_stats.pt", entry["descriptor_statistics_sha256"])
            statistics = torch.load(io.BytesIO(statistics_payload), map_location="cpu", weights_only=False)
            require(set(statistics) == {"mean", "std", "images", "definition"}
                    and statistics["images"] == len(train_by_id)
                    and statistics["definition"] == "gaussian_sigma_size_div64_rgb8x8_signed_grad4x4_v1",
                    "Pairing descriptor statistics provenance differs")
            require(all(isinstance(statistics[key], torch.Tensor) and statistics[key].ndim == 1
                        and bool(torch.isfinite(statistics[key]).all()) for key in ("mean", "std"))
                    and statistics["mean"].shape == statistics["std"].shape and statistics["mean"].numel() > 0
                    and bool((statistics["std"] > 0).all()), "Invalid descriptor statistics")
            descriptor_statistics[(entry["arm"], entry["seed"])] = statistics
            snapshots[f"runs/{run_id}/descriptor_stats.pt"] = statistics_payload
        validate_development_parity(entry, run, partitions["dev"], plan, snapshots)
        runs[(entry["arm"], entry["seed"])] = run
        identities.append({**entry, "best_epoch": run.result["best"]["epoch"],
                           "initial_weights_sha256": run.environment["initial_weights_sha256"]})
        for hash_field, filename in RUN_FILES.items():
            if filename != "best.pt":
                snapshots[f"runs/{run_id}/{filename}"] = checked_bytes(directory / filename, entry[hash_field])
    seeds = sorted(seed for arm, seed in runs if arm == "C0")
    require(len(seeds) == 3 and set(runs) == {(arm, seed) for arm in ARMS for seed in seeds}, "Each arm needs the same three unique seeds")
    first = runs[("C0", seeds[0])]
    excluded = {"run_id", "seed", "pairing", "pair_weight", "pair_margin"}
    pair_settings = None
    for (arm, seed), run in runs.items():
        require(not compare_keys(normalized_config(first), normalized_config(run), excluded), "Non-pairing configuration differs across arms")
        require(run.image_ids == first.image_ids and run.group_ids == first.group_ids, "Development comparison identities differ")
        baseline = runs[("C0", seed)]
        require(run.environment["initial_weights_sha256"] == baseline.environment["initial_weights_sha256"], "Same-seed initial weights differ")
        require([record["sample_order_sha256"] for record in run.epochs] == [record["sample_order_sha256"] for record in baseline.epochs],
                "Same-seed training sample order differs")
        require([record["learning_rate"] for record in run.epochs] == [record["learning_rate"] for record in baseline.epochs],
                "Training learning-rate schedule differs")
        if arm != "C0":
            settings = {field: normalized_config(run)[field] for field in ("pair_weight", "pair_margin")}
            require(math.isfinite(settings["pair_weight"]) and settings["pair_weight"] > 0
                    and math.isfinite(settings["pair_margin"]), "Invalid pair settings")
            if pair_settings is None:
                pair_settings = settings
            require(settings == pair_settings, "C1/C2 pair objectives differ")
    require(len(runs) == len(plan["runs"]), "Duplicate arm/seed entries")
    for seed in seeds:
        first_statistics, second_statistics = descriptor_statistics[("C1", seed)], descriptor_statistics[("C2", seed)]
        require(all(torch.equal(first_statistics[key], second_statistics[key]) for key in ("mean", "std")),
                "Same-seed C1/C2 descriptor normalization differs")
    return runs, identities, snapshots, seeds


def recheck_frozen_inputs(plan):
    implementation = plan["implementation"]
    require(file_sha256(Path(__file__)) == implementation["evaluator_sha256"], "Frozen evaluator changed")
    require(file_sha256(ROOT / "scripts" / "compare_cohort.py") == implementation["cohort_validator_sha256"],
            "Frozen cohort validator changed")
    require(file_sha256(ROOT / "scripts" / "evaluate_dev.py") == implementation["dev_evaluator_sha256"],
            "Frozen development evaluator changed")
    selection = plan["selection"]
    require(file_sha256(resolved_project_file(selection["development_evidence"])) == selection["development_evidence_sha256"],
            "Frozen development evidence changed")
    for history in plan["history_sources"]:
        require(file_sha256(Path(history["path"]).resolve()) == history["sha256"], "Frozen exposure-history source changed")
    for entry in plan["data_files"].values():
        require(file_sha256(ROOT / entry["path"]) == entry["sha256"], "Frozen data metadata changed")
    for entry in plan["runs"]:
        for hash_field, filename in RUN_FILES.items():
            require(file_sha256(ROOT / "runs" / entry["run_id"] / filename) == entry[hash_field],
                    f"Frozen run artifact changed: {entry['run_id']}/{filename}")
        for hash_field, filename in DEVELOPMENT_FILES.items():
            require(file_sha256(ROOT / "analysis" / "evaluations" / entry["run_id"] / "original" / filename) == entry[hash_field],
                    "Frozen development original evidence changed")
        if entry["arm"] != "C0":
            require(file_sha256(ROOT / "runs" / entry["run_id"] / "descriptor_stats.pt") == entry["descriptor_statistics_sha256"],
                    "Frozen descriptor statistics changed")
    sources = {str(path.relative_to(ROOT)): file_sha256(path) for path in sorted((ROOT / "src").rglob("*.py"))}
    require(normalized_source_hashes(sources) == normalized_source_hashes(plan["implementation"]["source_hashes"]), "Source changed")


def seal_execution(plan, raw, plan_hash, identities, metadata, payloads, snapshots, arguments):
    directory = OUTPUT_ROOT / plan_hash
    binding_path = OUTPUT_ROOT / "plan_binding.json"
    if arguments.resume:
        require(binding_path.exists(), "No permanent audit binding exists to resume")
    else:
        require(not directory.exists() and not binding_path.exists(),
                "Audit already started; use --resume for the identical sealed plan")
    binding = {"schema_version": SCHEMA, "plan_sha256": plan_hash, "audit_id": plan["audit_id"]}
    verify_or_write(binding_path, json_payload(binding), arguments.resume)
    directory.mkdir(exist_ok=True)
    runtime = {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
               "torchvision": torchvision.__version__, "pillow": pillow_version, "cuda": torch.version.cuda,
               "numpy": np.__version__, "scikit_learn": sklearn.__version__, "cudnn": torch.backends.cudnn.version(),
               "device": arguments.device, "gpu": torch.cuda.get_device_name(0) if arguments.device == "cuda" else None}
    seal = {"plan_sha256": plan_hash, "run_identities": identities, "runtime": runtime,
            "implementation": plan["implementation"], "evaluation": plan["evaluation"],
            "selection_frozen_before_audit": plan["selection"], "decision_policy": POLICY,
            "historical_exposure_note": metadata["historical_exposure_note"],
            "near_duplicate_limitations": metadata["deduplication"]["limitations"],
            "source_scope": "Only original competition train paths selected by split == audit; official test excluded",
            "data_integrity_scope": "All split/cache identities checked; audit image bytes rehashed before and after each new evaluation; historical train/dev bytes represented by frozen cache"}
    verify_or_write(directory / "plan.json", raw, arguments.resume)
    verify_or_write(directory / "seal.json", json_payload(seal), arguments.resume)
    for role, payload in payloads.items():
        verify_or_write(directory / "metadata" / f"{role}.snapshot", payload, arguments.resume)
    evidence = plan["selection"]
    snapshots["selection/development_evidence.snapshot"] = checked_bytes(resolved_project_file(evidence["development_evidence"]),
                                                                         evidence["development_evidence_sha256"])
    for relative, payload in snapshots.items():
        verify_or_write(directory / "metadata" / relative, payload, arguments.resume)
    append_event(directory, {"event": "resume" if arguments.resume else "sealed", "plan_sha256": plan_hash,
                             "pid": os.getpid(), "all_runs_preflight_passed": True})
    return directory, seal


def verify_audit_bytes(rows, cache_map):
    records = []
    for row in rows:
        path = (ROOT / "data" / row["image_path"]).resolve()
        actual = file_sha256(path)
        require(actual == cache_map[row["image_id"]]["file_sha256"], f"Audit image changed: {row['image_id']}")
        records.append(f"{row['image_id']} {actual}")
    return digest("\n".join(records).encode())


class AuditDataset(ImageDataset):
    def __init__(self, *arguments, **keywords):
        super().__init__(*arguments, **keywords)
        require(not self.training and self.jpeg_probability == 0, "Audit dataset cannot use training augmentation")
        require(self.rows and all(row["split"] == "audit" for row in self.rows), "Dataset accepts audit rows only")


def validate_predictions(predictions, rows, config):
    indexed = {row["image_id"]: row for row in rows}
    require(len(predictions) == len(rows) and len({row["image_id"] for row in predictions}) == len(rows), "Prediction coverage differs")
    require([row["image_id"] for row in predictions] == [row["image_id"] for row in rows], "Prediction order differs")
    for prediction in predictions:
        expected = indexed[prediction["image_id"]]
        require(prediction["group_id"] == expected["group_id"] and int(prediction["label"]) == int(expected["label"]),
                "Prediction identity/label differs")
        value = float(prediction["logit"])
        require(math.isfinite(value) and int(prediction["prediction"]) == int(value >= 0), "Invalid logits or changed threshold")
        count = int(prediction["view_count"])
        maximum = 1 if config["input_mode"] == "global" else config.get("eval_crops", 5)
        require(1 <= count <= maximum, "Invalid image crop count")
    return metric_values([int(row["label"]) for row in predictions], [float(row["logit"]) for row in predictions])


def verify_result(directory, expected_identity, rows, config):
    receipt = parse_json((directory / "receipt.json").read_bytes(), "audit receipt")
    require(receipt["state"] == "completed" and receipt["identity"] == expected_identity, "Completed result identity differs")
    require(set(receipt["files"]) == {"predictions.csv", "summary.json"}, "Incomplete result receipt")
    payloads = {name: checked_bytes(directory / name, checksum) for name, checksum in receipt["files"].items()}
    summary = parse_json(payloads["summary.json"], "audit summary")
    require(summary["identity"] == expected_identity and summary["state"] == "completed", "Summary identity differs")
    predictions = csv_rows(payloads["predictions.csv"])
    metrics = validate_predictions(predictions, rows, config)
    assert_metrics_equal(metrics, summary["metrics"], "sealed audit predictions")
    return summary, file_sha256(directory / "receipt.json")


def audit_identity(entry, plan, plan_hash, seal, audit_hash):
    return {"plan_sha256": plan_hash, "run_id": entry["run_id"], "arm": entry["arm"], "seed": entry["seed"],
            "checkpoint_sha256": entry["checkpoint_sha256"], "config_sha256": entry["config_sha256"],
            "result_sha256": entry["result_sha256"], "audit_image_bytes_sha256": audit_hash,
            "evaluation": plan["evaluation"], "input_protocol": entry["evaluation"],
            "runtime": seal["runtime"], "fixed_logit_threshold": 0.0}


def evaluate_run(entry, run, rows, cache_map, plan, plan_hash, seal, audit_hash, directory, arguments):
    identity = audit_identity(entry, plan, plan_hash, seal, audit_hash)
    final_directory = directory / "results" / entry["run_id"]
    if final_directory.exists():
        require(arguments.resume, "Run audit result already exists")
        return verify_result(final_directory, identity, rows, run.config)
    reject_active_training()
    checkpoint_path = ROOT / "runs" / entry["run_id"] / "best.pt"
    require(file_sha256(checkpoint_path) == entry["checkpoint_sha256"], "Checkpoint changed before evaluation")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    require(file_sha256(checkpoint_path) == entry["checkpoint_sha256"], "Checkpoint changed while loading")
    config = run.config
    seed_everything(config["seed"]) if arguments.device == "cuda" else torch.manual_seed(config["seed"])
    device = torch.device(arguments.device)
    model = build_model(config["model"])
    model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    model = model.to(device)
    protocol = plan["evaluation"]
    dataset = AuditDataset(ROOT / "data", rows, config["input_mode"], config["input_size"], config["seed"],
                           False, eval_crops=config.get("eval_crops", 5), cache_size=0)
    loader = DataLoader(dataset, batch_size=config.get("eval_batch_images", 16), shuffle=False,
                        num_workers=protocol["num_workers"], pin_memory=arguments.device == "cuda",
                        collate_fn=collate_images, generator=torch.Generator().manual_seed(config["seed"] + 10000))
    normalization = (torch.tensor(RGB_MEAN, device=device).reshape(1, 3, 1, 1),
                     torch.tensor(RGB_STD, device=device).reshape(1, 3, 1, 1))
    amp = config.get("amp", True) if arguments.device == "cuda" else False
    amp_dtype = torch.bfloat16 if config.get("amp_dtype", "bfloat16") == "bfloat16" else torch.float16
    append_event(directory, {"event": "run_started", "run_id": entry["run_id"]})
    metrics, predictions = evaluate(model, loader, device, normalization, amp, amp_dtype, config.get("eval_forward_batch", 64))
    reject_active_training()
    recomputed = validate_predictions(predictions, rows, config)
    assert_metrics_equal(metrics, recomputed, "new audit predictions")
    require(all(math.isfinite(float(value)) for value in metrics.values()), "Nonfinite final metrics")
    require(file_sha256(checkpoint_path) == entry["checkpoint_sha256"], "Checkpoint changed during evaluation")
    require(verify_audit_bytes(rows, cache_map) == audit_hash, "Audit images changed during evaluation")
    recheck_frozen_inputs(plan)
    staging = directory / "attempts" / (entry["run_id"] + "-" + uuid.uuid4().hex)
    staging.mkdir(parents=True, exist_ok=False)
    write_predictions(staging / "predictions.csv", predictions)
    summary = {"state": "completed", "identity": identity, "metrics": metrics, "finished_at": utc_now(),
               "interpretation": "CPU precision diagnostic; consumes audit" if arguments.device == "cpu" else "Frozen holdout evaluation",
               "no_model_selection_performed": True, "selected_arm_predeclared": plan["selection"]["selected_arm"]}
    immutable_write(staging / "summary.json", json_payload(summary))
    receipt = {"state": "completed", "identity": identity,
               "files": {name: file_sha256(staging / name) for name in ("predictions.csv", "summary.json")}}
    immutable_write(staging / "receipt.json", json_payload(receipt))
    final_directory.parent.mkdir(exist_ok=True)
    require(not final_directory.exists(), "Refusing to replace an audit result")
    os.rename(staging, final_directory)
    verified = verify_result(final_directory, identity, rows, config)
    append_event(directory, {"event": "run_completed", "run_id": entry["run_id"], "receipt_sha256": verified[1]})
    del model, loader, dataset
    if arguments.device == "cuda":
        torch.cuda.empty_cache()
    return verified


def finish_report(directory, plan, plan_hash, summaries, receipts, seeds, resume):
    indexed = {(summary["identity"]["arm"], summary["identity"]["seed"]): summary for summary in summaries}
    aggregates = {}
    for arm in ARMS:
        aggregates[arm] = {}
        for metric in METRICS:
            values = np.asarray([indexed[(arm, seed)]["metrics"][metric] for seed in seeds], dtype=float)
            aggregates[arm][metric] = {"mean": float(values.mean()), "sample_std": float(values.std(ddof=1)), "seeds": len(seeds)}
    contrasts = {f"C2-{reference}": {str(seed): 100 * (indexed[("C2", seed)]["metrics"]["accuracy"]
                                                           - indexed[(reference, seed)]["metrics"]["accuracy"])
                                       for seed in seeds} for reference in ("C0", "C1")}
    report = {"state": "completed", "plan_sha256": plan_hash, "selected_arm_before_audit": plan["selection"],
              "decision_policy": POLICY, "seeds": seeds, "metric": plan["metric"], "evaluation": plan["evaluation"],
              "per_run": [{"run_id": item["identity"]["run_id"], "arm": item["identity"]["arm"],
                           "seed": item["identity"]["seed"], "metrics": item["metrics"]} for item in summaries],
              "aggregates": aggregates, "paired_seed_accuracy_difference_percentage_points": contrasts,
              "result_receipts_sha256": receipts, "audit_winner": None,
              "limitations": "Descriptive fixed-cohort comparisons; no significance claim, threshold search, checkpoint selection or audit-based model choice"}
    payload = json_payload(report)
    verify_or_write(directory / "summary.json", payload, resume)
    completion = {"state": "completed", "plan_sha256": plan_hash, "summary_sha256": digest(payload),
                  "result_receipts_sha256": receipts}
    verify_or_write(directory / "completed.json", json_payload(completion), resume)
    return report


def main():
    parser = argparse.ArgumentParser(description="Execute one predeclared C0/C1/C2 final audit, preserving every result and frozen identity. No plan generation or model selection.")
    parser.add_argument("--plan", type=Path, required=True, help="Pre-frozen full manifest JSON; a new plan cannot replace a started audit")
    parser.add_argument("--execute", action="store_true", help="Explicitly authorize opening audit images according to this sealed plan")
    parser.add_argument("--resume", action="store_true", help="Resume only the byte-identical plan; verify and reuse completed results")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="Must match plan; CUDA preserves training AMP")
    parser.add_argument("--cpu-diagnostic", action="store_true", help="Required for CPU float32; still consumes the audit and fixes this plan")
    arguments = parser.parse_args()
    if not arguments.execute:
        parser.error("No audit images are read without --execute and a complete frozen --plan")
    reject_active_training()
    plan, raw, plan_hash, sources = read_plan(arguments.plan.resolve(), arguments)
    if (OUTPUT_ROOT / "plan_binding.json").exists():
        binding = parse_json((OUTPUT_ROOT / "plan_binding.json").read_bytes(), "existing audit binding")
        require(arguments.resume and binding["plan_sha256"] == plan_hash, "An audit is already bound; only the identical --resume is allowed")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    lock_handle = (OUTPUT_ROOT / "execution.lock").open("a+b")
    if lock_handle.tell() == 0:
        lock_handle.write(b"0")
        lock_handle.flush()
    lock_handle.seek(0)
    msvcrt.locking(lock_handle.fileno(), msvcrt.LK_NBLCK, 1)
    directory = None
    try:
        reject_active_training()
        partitions, cache_map, metadata, payloads = validate_data(plan)
        runs, identities, snapshots, seeds = validate_runs(plan, partitions, sources)
        recheck_frozen_inputs(plan)
        torch.set_num_threads(plan["evaluation"]["torch_threads"])
        torch.set_num_interop_threads(1)
        if arguments.device == "cuda":
            require(torch.cuda.is_available(), "CUDA unavailable; changing device requires a separately frozen pre-audit plan")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = True
        reject_active_training()
        directory, seal = seal_execution(plan, raw, plan_hash, identities, metadata, payloads, snapshots, arguments)
        audit_rows = partitions["audit"]
        expected_audit_hash = digest("\n".join(f"{row['image_id']} {cache_map[row['image_id']]['file_sha256']}"
                                               for row in audit_rows).encode())
        completed = {}
        for entry in plan["runs"]:
            result_directory = directory / "results" / entry["run_id"]
            if result_directory.exists():
                require(arguments.resume, "Completed audit result requires --resume")
                identity = audit_identity(entry, plan, plan_hash, seal, expected_audit_hash)
                completed[entry["run_id"]] = verify_result(result_directory, identity, audit_rows,
                                                             runs[(entry["arm"], entry["seed"])].config)
        summaries, receipts = [], {}
        for entry in plan["runs"]:
            reject_active_training()
            recheck_frozen_inputs(plan)
            audit_hash = verify_audit_bytes(audit_rows, cache_map)
            require(audit_hash == expected_audit_hash, "Audit image fingerprint differs")
            if entry["run_id"] in completed:
                summary, receipt_hash = completed[entry["run_id"]]
            else:
                summary, receipt_hash = evaluate_run(entry, runs[(entry["arm"], entry["seed"])], audit_rows, cache_map, plan,
                                                    plan_hash, seal, audit_hash, directory, arguments)
            summaries.append(summary)
            receipts[entry["run_id"]] = receipt_hash
        recheck_frozen_inputs(plan)
        for entry in plan["runs"]:
            identity = audit_identity(entry, plan, plan_hash, seal, expected_audit_hash)
            _, receipt_hash = verify_result(directory / "results" / entry["run_id"], identity, audit_rows,
                                             runs[(entry["arm"], entry["seed"])].config)
            require(receipt_hash == receipts[entry["run_id"]], "Completed receipt changed during audit")
        report = finish_report(directory, plan, plan_hash, summaries, receipts, seeds, arguments.resume)
        append_event(directory, {"event": "all_declared_runs_completed", "run_count": len(report["per_run"]),
                                 "summary_sha256": file_sha256(directory / "summary.json")})
        print(json.dumps({"state": "completed", "directory": str(directory), "plan_sha256": plan_hash,
                          "runs": len(report["per_run"]), "audit_winner_selected": False}, ensure_ascii=False))
    except BaseException as error:
        if directory is not None:
            append_event(directory, {"event": "interrupted_or_failed", "error": repr(error)})
        raise
    finally:
        lock_handle.seek(0)
        msvcrt.locking(lock_handle.fileno(), msvcrt.LK_UNLCK, 1)
        lock_handle.close()


if __name__ == "__main__":
    main()


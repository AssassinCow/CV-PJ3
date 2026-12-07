import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys
from zoneinfo import ZoneInfo

import numpy as np
from sklearn.metrics import roc_auc_score


PROJECT = Path(__file__).resolve().parents[1]
METRICS = ("accuracy", "bce", "auc", "real_recall", "fake_recall")
RUN_FILES = ("result.json", "config.json", "environment.json", "metrics.jsonl", "predictions_dev.csv")
PAIR_DEFAULTS = {"pair_weight": 0.1, "pair_margin": 0.0}
SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")


class ComparisonError(ValueError):
    pass


@dataclass
class CompletedRun:
    run_id: str
    config: dict
    result: dict
    environment: dict
    epochs: list
    image_ids: tuple
    group_ids: tuple
    labels: np.ndarray
    logits: np.ndarray
    metrics: dict
    file_hashes: dict

    @property
    def correctness(self):
        return (self.logits >= 0) == self.labels


def require(condition, message):
    if not condition:
        raise ComparisonError(message)


def safe_name(value, context):
    require(isinstance(value, str) and bool(SAFE_NAME.fullmatch(value)), f"Unsafe {context}: {value!r}")
    return value


def hash_bytes(payload):
    return hashlib.sha256(payload).hexdigest()


def valid_hash(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{64}", value))


def read_json_bytes(payload, context):
    try:
        value = json.loads(payload.decode("utf-8-sig"))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ComparisonError(f"Invalid JSON in {context}: {error}") from error
    require(isinstance(value, dict), f"Expected a JSON object in {context}")
    return value


def read_split_metadata(project, split):
    require(split in {"train", "dev"}, "Only train/dev metadata is permitted")
    path = project / "splits" / f"{split}.csv"
    payload = path.read_bytes()
    rows = list(csv.DictReader(io.StringIO(payload.decode("utf-8-sig"))))
    require(rows and all(row["split"] == split for row in rows), f"Invalid {split} metadata")
    by_id = {row["image_id"]: row for row in rows}
    require(len(by_id) == len(rows), f"Duplicate IDs in {split} metadata")
    require({int(row["label"]) for row in rows} == {0, 1}, f"Both labels required in {split}")
    return by_id, hash_bytes(payload)


def normalized_source_hashes(mapping):
    require(isinstance(mapping, dict) and mapping, "Missing source hashes")
    normalized = {key.replace("\\", "/"): value for key, value in mapping.items()}
    require(len(normalized) == len(mapping) and all(valid_hash(value) for value in normalized.values()), "Invalid source hashes")
    require({"src/train.py", "src/data.py"}.issubset(normalized), "Missing training/data implementation hashes")
    return normalized


def metrics_from_logits(labels, logits):
    labels = np.asarray(labels, dtype=np.int64)
    logits = np.asarray(logits, dtype=np.float64)
    require(labels.ndim == logits.ndim == 1 and labels.shape == logits.shape and len(labels), "Invalid prediction array dimensions")
    require(set(labels.tolist()) == {0, 1} and np.isfinite(logits).all(), "Finite logits and both binary labels required")
    predictions = logits >= 0
    return {"accuracy": float(np.mean(predictions == labels)),
            "bce": float(np.mean(np.logaddexp(0, logits) - labels * logits)),
            "auc": float(roc_auc_score(labels, logits)),
            "real_recall": float(np.mean(~predictions[labels == 0])),
            "fake_recall": float(np.mean(predictions[labels == 1])), "images": len(labels)}


def assert_metrics_equal(first, second, context):
    for metric in METRICS:
        require(metric in first and metric in second, f"Missing {metric}: {context}")
        observed, expected = float(first[metric]), float(second[metric])
        require(math.isfinite(observed) and math.isfinite(expected), f"Nonfinite {metric}: {context}")
        require(math.isclose(observed, expected, rel_tol=1e-8, abs_tol=1e-8), f"Metric mismatch {metric}: {context}")
    require(first["images"] == second["images"], f"Image count mismatch: {context}")


def load_completed_run(project, run_id, train_metadata, dev_metadata):
    safe_name(run_id, "run_id")
    require(not run_id.startswith("health_"), "Health-check runs cannot enter a cohort")
    directory = project / "runs" / run_id
    missing = [name for name in RUN_FILES if not (directory / name).is_file()]
    require(not missing, f"{run_id}: missing {', '.join(missing)}; no partial result or zero imputation")
    payloads = {name: (directory / name).read_bytes() for name in RUN_FILES}
    result = read_json_bytes(payloads["result.json"], f"{run_id}/result.json")
    require(result.get("state") == "completed", f"{run_id}: run is not completed")
    config = read_json_bytes(payloads["config.json"], f"{run_id}/config.json")
    environment = read_json_bytes(payloads["environment.json"], f"{run_id}/environment.json")
    require(config["run_id"] == result["run_id"] == run_id, f"{run_id}: inconsistent run identity")
    require(isinstance(config["seed"], int) and config["seed"] >= 0, f"{run_id}: invalid seed")
    require(isinstance(config["epochs"], int) and config["epochs"] > 0, f"{run_id}: invalid epoch budget")
    require(result["epochs"] == config["epochs"], f"{run_id}: incomplete epoch budget")
    require(not any(config.get(key) for key in ("debug_train_per_class", "debug_dev_per_class", "limit_train", "limit_dev")), f"{run_id}: subset run rejected")
    config_hash = hash_bytes(json.dumps(config, sort_keys=True).encode())
    require(config_hash == result["config_sha256"] == environment["config_sha256"], f"{run_id}: config hash mismatch")
    require(valid_hash(result["split_sha256"]) and result["split_sha256"] == environment["split_sha256"], f"{run_id}: split hash mismatch")
    require(valid_hash(environment["initial_weights_sha256"]), f"{run_id}: missing initial weight hash")
    require(environment.get("pretrained_weights", "missing") is None, f"{run_id}: absent or non-null pretrained declaration")
    require(environment["train_images"] == len(train_metadata) and environment["dev_images"] == len(dev_metadata), f"{run_id}: incomplete train/dev metadata scope")
    require(environment["epoch_exposures"] == len(train_metadata) and environment["class_imbalance_omissions_per_epoch"] == 0, f"{run_id}: epoch does not cover all training images")
    require(normalized_source_hashes(result["source_hashes"]) == normalized_source_hashes(environment["source_hashes"]), f"{run_id}: source hash mismatch")
    records = []
    for line_number, line in enumerate(payloads["metrics.jsonl"].decode("utf-8-sig").splitlines(), 1):
        if line.strip():
            records.append(read_json_bytes(line.encode(), f"{run_id}/metrics.jsonl:{line_number}"))
    require([record["epoch"] for record in records] == list(range(1, config["epochs"] + 1)), f"{run_id}: missing, duplicate, or out-of-order epochs")
    for record in records:
        require(record["run_id"] == run_id, f"{run_id}: wrong epoch identity")
        require(record["train_images"] == len(train_metadata) and record["dev"]["images"] == len(dev_metadata), f"{run_id}: incomplete epoch data scope")
        require(valid_hash(record["sample_order_sha256"]), f"{run_id}: missing per-epoch sample order hash")
        assert_metrics_equal(record["dev"], record["dev"], f"{run_id} epoch {record['epoch']}")
        require(all(0 <= float(record["dev"][metric]) <= 1 for metric in METRICS if metric != "bce") and record["dev"]["bce"] >= 0, f"{run_id}: invalid epoch metric range")
        require(math.isfinite(record["learning_rate"]) and record["learning_rate"] >= 0, f"{run_id}: invalid learning rate")
    best_record = max(records, key=lambda record: (record["dev"]["accuracy"], -record["dev"]["bce"]))
    require(result["best"]["epoch"] == best_record["epoch"], f"{run_id}: best epoch violates Accuracy then BCE selection rule")
    assert_metrics_equal(result["best"], best_record["dev"], f"{run_id} best record")
    predictions = list(csv.DictReader(io.StringIO(payloads["predictions_dev.csv"].decode("utf-8-sig"))))
    indexed = {row["image_id"]: row for row in predictions}
    require(len(indexed) == len(predictions) == len(dev_metadata) and set(indexed) == set(dev_metadata), f"{run_id}: predictions must cover every unique dev ID exactly once")
    ordered_ids = tuple(sorted(dev_metadata))
    for image_id in ordered_ids:
        row, expected = indexed[image_id], dev_metadata[image_id]
        require(row["group_id"] == expected["group_id"] and int(row["label"]) == int(expected["label"]), f"{run_id}: metadata mismatch for {image_id}")
        require(int(row["prediction"]) == int(float(row["logit"]) >= 0), f"{run_id}: nonstandard prediction threshold")
        require(int(row["view_count"]) >= 1, f"{run_id}: invalid view count")
    labels = np.asarray([int(indexed[image_id]["label"]) for image_id in ordered_ids])
    logits = np.asarray([float(indexed[image_id]["logit"]) for image_id in ordered_ids])
    metrics = metrics_from_logits(labels, logits)
    assert_metrics_equal(metrics, result["best"], f"{run_id} recomputed predictions")
    hashes = {name: hash_bytes(payload) for name, payload in payloads.items()}
    require(all(hash_bytes((directory / name).read_bytes()) == digest for name, digest in hashes.items()), f"{run_id}: source files changed during parsing")
    return CompletedRun(run_id, config, result, environment, records, ordered_ids,
                        tuple(dev_metadata[image_id]["group_id"] for image_id in ordered_ids), labels, logits, metrics, hashes)


def normalized_config(run):
    return {**PAIR_DEFAULTS, **run.config}


def compare_keys(first, second, excluded):
    return {key: {"first": first.get(key, "<missing>"), "second": second.get(key, "<missing>")}
            for key in sorted(set(first) | set(second))
            if key not in excluded and (key not in first or key not in second or first[key] != second[key])}


def mean_sample_std(values):
    array = np.asarray(values, dtype=np.float64)
    require(array.ndim == 1 and len(array) >= 2 and np.isfinite(array).all(), "Sample standard deviation needs at least two finite observations")
    return {"mean": float(array.mean()), "sample_std": float(array.std(ddof=1)), "count": len(array)}


def seed_averaged_correctness_difference(left, right):
    left = np.asarray(left)
    right = np.asarray(right)
    require(left.shape == right.shape and left.ndim == 2 and left.shape[0] == 3 and left.shape[1] > 0, "Exactly three seeds and aligned nonempty image dimensions are required")
    require(np.isin(left, [0, 1]).all() and np.isin(right, [0, 1]).all(), "Correctness arrays must contain only 0/1")
    return (left.astype(np.float64) - right.astype(np.float64)).mean(axis=0)


def paired_group_bootstrap(image_differences, group_ids, replicates, bootstrap_seed, confidence):
    differences = np.asarray(image_differences, dtype=np.float64)
    groups = np.asarray(group_ids, dtype=str)
    require(differences.ndim == groups.ndim == 1 and len(differences) == len(groups) > 0, "Invalid aligned group bootstrap inputs")
    require(np.isfinite(differences).all() and np.abs(differences).max() <= 1, "Correctness differences must be finite in [-1,1]")
    require(isinstance(replicates, int) and 100 <= replicates <= 100000, "Bootstrap replicates must be an integer in [100,100000]")
    require(isinstance(bootstrap_seed, int) and bootstrap_seed >= 0 and 0 < confidence < 1, "Invalid bootstrap seed/confidence")
    unique_groups, indices = np.unique(groups, return_inverse=True)
    require(len(unique_groups) >= 2 and all(unique_groups), "At least two nonempty groups are required")
    group_totals = np.bincount(indices, weights=differences)
    group_sizes = np.bincount(indices)
    generator = np.random.default_rng(bootstrap_seed)
    estimates = np.empty(replicates, dtype=np.float64)
    for start in range(0, replicates, 128):
        stop = min(start + 128, replicates)
        selected = generator.integers(0, len(unique_groups), size=(stop - start, len(unique_groups)))
        estimates[start:stop] = group_totals[selected].sum(axis=1) / group_sizes[selected].sum(axis=1)
    tail = (1 - confidence) / 2
    lower, upper = np.quantile(estimates, [tail, 1 - tail], method="linear")
    return {"point_percentage_points": float(differences.mean() * 100),
            "lower_percentage_points": float(lower * 100), "upper_percentage_points": float(upper * 100),
            "confidence": confidence, "replicates": replicates, "bootstrap_seed": bootstrap_seed,
            "images": len(differences), "groups": len(unique_groups),
            "minimum_group_size": int(group_sizes.min()), "maximum_group_size": int(group_sizes.max()),
            "estimator": "image-weighted mean of per-image three-seed correctness differences",
            "resampling": "sample groups uniformly with replacement; retain every image and multiplicity within each selected group",
            "interval": "two-sided percentile, numpy linear quantile; conditional on the fixed three trained seeds"}


def validate_common(runs):
    first = runs[0]
    for run in runs[1:]:
        require(run.result["split_sha256"] == first.result["split_sha256"], "Different split hashes across selected runs")
        require(run.image_ids == first.image_ids and run.group_ids == first.group_ids and np.array_equal(run.labels, first.labels), "Prediction alignment mismatch across selected runs")


def pairing_analysis(manifest, runs):
    arms = manifest["runs"]
    require(set(arms) == {"C0", "C1", "C2"}, "Pairing manifest requires exactly C0/C1/C2")
    require(all(isinstance(mapping, dict) for mapping in arms.values()), "Each arm must map seed strings to run IDs")
    seed_keys = set(arms["C0"])
    require(len(seed_keys) == 3 and all(set(mapping) == seed_keys for mapping in arms.values()), "All arms require the same exactly three seeds")
    require(all(str(int(seed)) == seed and int(seed) >= 0 for seed in seed_keys), "Seed keys must be canonical nonnegative integer strings")
    seeds = sorted(map(int, seed_keys))
    selected = [runs[arms[arm][str(seed)]] for arm in ("C0", "C1", "C2") for seed in seeds]
    validate_common(selected)
    first = selected[0]
    expected_pairing = {"C0": "none", "C1": "random", "C2": "matched"}
    excluded = {"run_id", "pairing", "seed", "pair_weight", "pair_margin"}
    active_pair_settings = None
    checks = []
    for arm in ("C0", "C1", "C2"):
        for seed in seeds:
            run = runs[arms[arm][str(seed)]]
            require(run.config["seed"] == seed and run.config.get("pairing", "none") == expected_pairing[arm], f"{run.run_id}: incorrect declared seed or pairing arm")
            normalized = normalized_config(run)
            differing = compare_keys(normalized_config(first), normalized, excluded)
            require(not differing, f"{run.run_id}: shared training/input configuration differs: {json.dumps(differing, ensure_ascii=False)}")
            require(normalized_source_hashes(run.result["source_hashes"]) == normalized_source_hashes(first.result["source_hashes"]), f"{run.run_id}: source version differs")
            for field in ("python", "torch", "torchvision", "cuda", "parameters"):
                require(run.environment[field] == first.environment[field], f"{run.run_id}: runtime field differs: {field}")
            if arm != "C0":
                settings = {key: normalized[key] for key in PAIR_DEFAULTS}
                require(math.isfinite(settings["pair_weight"]) and settings["pair_weight"] > 0 and math.isfinite(settings["pair_margin"]), f"{run.run_id}: invalid active pairing parameters")
                if active_pair_settings is None:
                    active_pair_settings = settings
                require(settings == active_pair_settings, f"{run.run_id}: C1/C2 effective pair weight or margin differs")
    for seed in seeds:
        baseline = runs[arms["C0"][str(seed)]]
        for arm in ("C1", "C2"):
            run = runs[arms[arm][str(seed)]]
            require(run.environment["initial_weights_sha256"] == baseline.environment["initial_weights_sha256"], f"seed {seed}: initial weights differ in {arm}")
            require([record["sample_order_sha256"] for record in run.epochs] == [record["sample_order_sha256"] for record in baseline.epochs], f"seed {seed}: per-epoch sample order differs in {arm}")
            require([record["learning_rate"] for record in run.epochs] == [record["learning_rate"] for record in baseline.epochs], f"seed {seed}: recorded learning-rate schedule differs in {arm}")
        checks.append({"seed": seed, "initial_weights_sha256": baseline.environment["initial_weights_sha256"],
                       "sample_order_epochs_compared": len(baseline.epochs),
                       "sample_order_sequence_sha256": hash_bytes("\n".join(record["sample_order_sha256"] for record in baseline.epochs).encode()),
                       "checks_passed": True})
    per_seed = [{"seed": seed, "arm": arm, "run_id": arms[arm][str(seed)],
                 "best_epoch": runs[arms[arm][str(seed)]].result["best"]["epoch"],
                 **{metric: runs[arms[arm][str(seed)]].metrics[metric] for metric in METRICS}}
                for seed in seeds for arm in ("C0", "C1", "C2")]
    aggregates = {arm: {metric: mean_sample_std([runs[arms[arm][str(seed)]].metrics[metric] for seed in seeds])
                        for metric in METRICS} for arm in ("C0", "C1", "C2")}
    bootstrap_options = manifest.get("bootstrap", {})
    require(isinstance(bootstrap_options, dict) and set(bootstrap_options).issubset({"replicates", "seed", "confidence"}), "Unknown bootstrap settings")
    contrasts, difference_rows = {}, []
    left = np.stack([runs[arms["C2"][str(seed)]].correctness for seed in seeds])
    for reference in ("C0", "C1"):
        right = np.stack([runs[arms[reference][str(seed)]].correctness for seed in seeds])
        differences = seed_averaged_correctness_difference(left, right)
        seed_differences = (left.astype(float) - right.astype(float)).mean(axis=1) * 100
        interval = paired_group_bootstrap(differences, first.group_ids, bootstrap_options.get("replicates", 10000),
                                          bootstrap_options.get("seed", 20261119), bootstrap_options.get("confidence", 0.95))
        contrast = f"C2-{reference}"
        contrasts[contrast] = {"per_seed_percentage_points": {str(seed): float(value) for seed, value in zip(seeds, seed_differences)},
                               "across_seed_difference_summary_percentage_points": mean_sample_std(seed_differences),
                               "paired_group_bootstrap": interval}
        for index, image_id in enumerate(first.image_ids):
            difference_rows.append({"contrast": contrast, "image_id": image_id, "group_id": first.group_ids[index],
                                    "label": int(first.labels[index]), "three_seed_mean_correctness_difference": float(differences[index]),
                                    **{f"seed_{seed}_correctness_difference": int(left[position, index]) - int(right[position, index])
                                       for position, seed in enumerate(seeds)}})
    return {"mode": "pairing", "seeds": seeds, "per_seed": per_seed, "aggregates": aggregates,
            "contrasts": contrasts, "fairness_checks": checks, "active_pair_settings": active_pair_settings}, difference_rows


def encoding_analysis(manifest, runs):
    require(set(manifest["runs"]) == {"p0", "p0.3", "p1"}, "Encoding manifest requires exactly p0/p0.3/p1 run IDs")
    selected = [runs[manifest["runs"][name]] for name in ("p0", "p0.3", "p1")]
    validate_common(selected)
    first = selected[0]
    differences, table = {}, []
    for name, probability, run in zip(("p0", "p0.3", "p1"), (0.0, 0.3, 1.0), selected):
        require(math.isclose(run.config.get("jpeg_probability", 0), probability, abs_tol=1e-12), f"{run.run_id}: encoding label probability mismatch")
        require(all(run.config.get(field) == first.config.get(field) for field in ("model", "seed", "input_mode", "input_size", "eval_crops")), f"{run.run_id}: encoding comparison must use the same backbone, seed and input/evaluation protocol")
        require(run.config.get("pairing", "none") == "none", f"{run.run_id}: encoding table expects BCE-only runs")
        differences[name] = {"other_config_differences": compare_keys(normalized_config(first), normalized_config(run), {"run_id", "jpeg_probability"}),
                             "same_initial_weights": run.environment["initial_weights_sha256"] == first.environment["initial_weights_sha256"],
                             "same_epoch_sample_order": [record["sample_order_sha256"] for record in run.epochs] == [record["sample_order_sha256"] for record in first.epochs],
                             "same_source_hashes": normalized_source_hashes(run.result["source_hashes"]) == normalized_source_hashes(first.result["source_hashes"]),
                             "runtime_differences": compare_keys({key: first.environment.get(key) for key in ("python", "torch", "torchvision", "cuda", "parameters")},
                                                                  {key: run.environment.get(key) for key in ("python", "torch", "torchvision", "cuda", "parameters")}, set())}
        table.append({"arm": name, "seed": run.config["seed"], "run_id": run.run_id,
                      "jpeg_probability": probability, "best_epoch": run.result["best"]["epoch"], **{metric: run.metrics[metric] for metric in METRICS}})
    return {"mode": "encoding", "per_seed": table, "differences_from_p0": differences,
            "interpretation": "single-seed descriptive encoding comparison, not a fair pairing-mechanism ablation or causal attribution"}, []


def run_provenance(run):
    return {"run_id": run.run_id, "config": run.config, "file_sha256": run.file_hashes,
            "split_sha256": run.result["split_sha256"],
            "source_sha256": normalized_source_hashes(run.result["source_hashes"]),
            "initial_weights_sha256": run.environment["initial_weights_sha256"],
            "pair_defaults_applied": {key: value for key, value in PAIR_DEFAULTS.items() if key not in run.config},
            "effective_pair_parameters": {key: normalized_config(run)[key] for key in PAIR_DEFAULTS},
            "pair_parameters_active": run.config.get("pairing", "none") != "none"}


def metric_row(row):
    return f"{100 * row['accuracy']:.4f}% | {row['bce']:.6f} | {row['auc']:.6f} | {100 * row['real_recall']:.4f}% | {100 * row['fake_recall']:.4f}%"


def render_report(report):
    lines = [f"# {report['name']} 开发集对照", "", f"生成时间：{report['generated_at']}。模式：{report['mode']}。", "",
             "仅处理显式清单中的完整已完成运行。分数从最佳checkpoint保存的每图dev logit重算，固定logit>=0；不加载权重，不运行模型，不读audit/test。", "",
             "| Seed | 对照 | Run | 最佳epoch | Accuracy | BCE | AUC | 真实召回 | 生成召回 |",
             "|---:|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in report["per_seed"]:
        lines.append(f"| {row['seed']} | {row['arm']} | {row['run_id']} | {row['best_epoch']} | {metric_row(row)} |")
    if report["mode"] == "pairing":
        lines.extend(["", "## 三种子均值与标准差", "",
                      "均值±样本标准差（ddof=1），仅描述这三个训练种子的观测波动；Accuracy/recall的均值以%显示、标准差以百分点显示。三个最佳开发checkpoint分别计分，没有平均logit或概率。", "",
                      "| 对照 | Accuracy (%) ± SD (pp) | BCE ± SD | AUC ± SD | 真实召回 (%) ± SD (pp) | 生成召回 (%) ± SD (pp) |",
                      "|---|---:|---:|---:|---:|---:|"])
        for arm, metrics in report["aggregates"].items():
            cells = []
            for metric in METRICS:
                scale = 100 if metric in {"accuracy", "real_recall", "fake_recall"} else 1
                cells.append(f"{metrics[metric]['mean'] * scale:.6f} ± {metrics[metric]['sample_std'] * scale:.6f}")
            lines.append(f"| {arm} | " + " | ".join(cells) + " |")
        lines.extend(["", "## C2的配对差值", "",
                      "正值表示C2准确率更高；所有差值和区间单位均为百分点。区间为条件于这三个已训练模型的group配对bootstrap，未做多重比较校正。", "",
                      "| 对照 | 各seed差值 (pp) | 差值均值 ± SD (pp) | group bootstrap区间 (pp) |",
                      "|---|---|---:|---|"])
        for name, contrast in report["contrasts"].items():
            observed = contrast["across_seed_difference_summary_percentage_points"]
            interval = contrast["paired_group_bootstrap"]
            seed_text = "; ".join(f"{seed}: {value:+.4f}" for seed, value in contrast["per_seed_percentage_points"].items())
            lines.append(f"| {name} | {seed_text} | {observed['mean']:+.4f} ± {observed['sample_std']:.4f} | {interval['confidence'] * 100:g}% [{interval['lower_percentage_points']:+.4f}, {interval['upper_percentage_points']:+.4f}] |")
        interval = report["contrasts"]["C2-C0"]["paired_group_bootstrap"]
        lines.extend(["",
                      "估计过程：先对同一张图、同seed的两个方法计算正确性差(−1/0/1)，再对三seed取平均；随后把每个group作为重采样单位，有放回抽取与原group总数相同的group，每次保留其全部图像及重复抽中的倍数，按图像数重新计算平均差。种子和模型不重采样，也不重新选择checkpoint。", "",
                      f"本次{interval['images']}张图、{interval['groups']}个group（组大小{interval['minimum_group_size']}–{interval['maximum_group_size']}）；重采样{interval['replicates']}次，bootstrap seed={interval['bootstrap_seed']}，双侧percentile区间、numpy linear分位数。", "",
                      "**这不是模型集成。** 三seed只对每图正确性差取平均，没有合并概率。bootstrap区间只描述当前dev group的重采样不确定性，不代表训练seed不确定性、无偏泛化保证或未见生成器性能；训练seed波动另外由三seed样本标准差描述。", "",
                      "## 配对实验一致性", "",
                      "已检查：完整相同dev图像/标签/group；相同split hash、源码、骨干、输入与其余训练配置；同seed C0/C1/C2初始权重hash一致；每个epoch样本顺序hash和记录学习率一致；C1/C2有效pair_weight和pair_margin一致。逐seed证据见report.json的fairness_checks。", "",
                      "pair_weight缺省按0.1、pair_margin缺省按0.0规范化，来源为src/train.py中的config.get默认值。C0的pairing=none，因此这两项不生效、只记录，不要求修改历史配置或重跑。C1/C2这两项及其他配置严格一致，唯一活动差异为random/matched配对。不同seed允许seed及其派生初值/样本次序变化；不能用同seed跨方法一致来声称不同seed次序也相同。"])
    else:
        lines.extend(["", "这是同骨干、同seed、同输入/评估协议的编码增强描述表。没有三seed均值/标准差或group区间，也不宣称公平机制消融。即使配置除了JPEG概率外一致，也不能仅由此证明某种生成机制或排除全部来源混杂。", "",
                      "各运行相对p0的其他配置、源码、初值、逐epoch顺序和运行环境差异：", "",
                      "```json", json.dumps(report["differences_from_p0"], ensure_ascii=False, indent=2), "```"])
    lines.extend(["", "## 溯源与限制", "",
                  "所有运行都用同一dev选择各自最佳epoch（Accuracy优先、同分取更低BCE），因此报告不能替代方案冻结后的独立审查。源码/配置/hash相符不等于重新推理验证；本脚本验证保存记录的一致性。逐epoch顺序hash只证明记录的图像索引顺序相同，不能独立证明每次增强像素完全相同。", "",
                  "来源混杂及近重复筛查边界仍然存在，group bootstrap不能修复未识别的同源关系。两个bootstrap区间未经多重比较校正，不自动宣布“创新有效”或“方法胜出”。", "",
                  "缺省补齐记录、每个输入文件hash、完整配置见report.json的runs。源码默认值补齐仅作用于统计比较，不写回训练配置。清单、报告和逐图差值仅写入analysis/cohorts下，不写runs、splits或src。", "",
                  f"清单SHA256：`{report['manifest_sha256']}`。", ""])
    return "\n".join(lines)


def csv_text(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def atomic_write(path, text):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def run_manifest(project, path):
    manifest_payload = path.read_bytes()
    manifest = read_json_bytes(manifest_payload, str(path))
    require(set(manifest).issubset({"name", "mode", "runs", "bootstrap"}) and {"name", "mode", "runs"}.issubset(manifest), "Unknown/missing manifest fields")
    safe_name(manifest["name"], "cohort name")
    require(manifest["mode"] in {"pairing", "encoding"} and isinstance(manifest["runs"], dict), "Invalid cohort mode/runs")
    if manifest["mode"] == "pairing":
        require(set(manifest["runs"]) == {"C0", "C1", "C2"} and all(isinstance(value, dict) for value in manifest["runs"].values()), "Pairing requires C0/C1/C2 seed mappings")
        run_ids = [value for mapping in manifest["runs"].values() for value in mapping.values()]
        require(len(run_ids) == 9, "Exactly nine pairing runs required")
    else:
        require(set(manifest["runs"]) == {"p0", "p0.3", "p1"} and "bootstrap" not in manifest, "Encoding requires p0/p0.3/p1 and no bootstrap options")
        run_ids = list(manifest["runs"].values())
    for run_id in run_ids:
        safe_name(run_id, "run_id")
    require(len(set(run_ids)) == len(run_ids), "A run ID cannot be reused across cohort cells")
    train, train_hash = read_split_metadata(project, "train")
    dev, dev_hash = read_split_metadata(project, "dev")
    require(not set(train) & set(dev), "Train/dev metadata IDs overlap")
    require(not {row["group_id"] for row in train.values()} & {row["group_id"] for row in dev.values()}, "Train/dev groups overlap")
    runs = {run_id: load_completed_run(project, run_id, train, dev) for run_id in run_ids}
    analysis, differences = pairing_analysis(manifest, runs) if manifest["mode"] == "pairing" else encoding_analysis(manifest, runs)
    report = {"name": manifest["name"], "generated_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
              "manifest_sha256": hash_bytes(manifest_payload), "metadata_sha256": {"train.csv": train_hash, "dev.csv": dev_hash},
              **analysis, "runs": [run_provenance(run) for run in runs.values()]}
    output = project / "analysis" / "cohorts" / manifest["name"]
    if (output / "report.json").exists():
        previous = read_json_bytes((output / "report.json").read_bytes(), "previous report")
        require(previous["manifest_sha256"] == report["manifest_sha256"], "Existing cohort name belongs to another manifest; choose a new name")
    output.mkdir(parents=True, exist_ok=True)
    atomic_write(output / "manifest.json", manifest_payload.decode("utf-8-sig"))
    atomic_write(output / "per_seed.csv", csv_text(report["per_seed"]))
    if differences:
        atomic_write(output / "per_image_differences.csv", csv_text(differences))
    atomic_write(output / "report.json", json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    atomic_write(output / "summary.md", render_report(report))
    return {"state": "completed", "cohort": report["name"], "mode": report["mode"], "runs": len(runs), "output": str(output)}


def self_test():
    identical = np.asarray([[1, 0, 1, 0], [0, 1, 1, 0], [1, 1, 0, 0]])
    zero = seed_averaged_correctness_difference(identical, identical)
    interval = paired_group_bootstrap(zero, ["a", "a", "b", "c"], 1000, 17, 0.95)
    require(interval["point_percentage_points"] == interval["lower_percentage_points"] == interval["upper_percentage_points"] == 0, "Identical methods must have exactly zero contrast and interval")
    left = np.asarray([[1, 1, 0], [1, 0, 0], [1, 1, 1]])
    right = np.asarray([[0, 1, 1], [0, 0, 1], [0, 1, 0]])
    difference = seed_averaged_correctness_difference(left, right)
    require(np.allclose(difference, [1, 0, -1 / 3]), "Three-seed per-image average incorrect")
    require(math.isclose(float(difference.mean()), 2 / 9), "Point estimate must average correctness differences, not vote labels")
    constant = paired_group_bootstrap(np.ones(4), ["a", "a", "b", "c"], 1000, 17, 0.95)
    require(constant["lower_percentage_points"] == constant["upper_percentage_points"] == 100, "Constant improvement should retain its exact interval")
    unequal = paired_group_bootstrap([1, 1, -1], ["large", "large", "small"], 1000, 17, 0.95)
    require(math.isclose(unequal["point_percentage_points"], 100 / 3), "Unequal group sizes require image-weighted point estimate")
    require(unequal["lower_percentage_points"] == -100 and unequal["upper_percentage_points"] == 100, "Two-group bootstrap support not respected")
    require(unequal == paired_group_bootstrap([1, 1, -1], ["large", "large", "small"], 1000, 17, 0.95), "Bootstrap must be deterministic with fixed inputs")
    summary = mean_sample_std([1, 2, 3])
    require(summary["mean"] == 2 and summary["sample_std"] == 1, "Sample SD must use ddof=1")
    invalid_calls = [lambda: mean_sample_std([1]),
                     lambda: seed_averaged_correctness_difference([[1, 0]], [[0, 1]]),
                     lambda: paired_group_bootstrap([0, 0], ["same", "same"], 1000, 17, 0.95),
                     lambda: paired_group_bootstrap([float("nan"), 0], ["a", "b"], 1000, 17, 0.95)]
    for call in invalid_calls:
        try:
            call()
        except ComparisonError:
            continue
        raise ComparisonError("Invalid synthetic input unexpectedly accepted")
    return {"state": "passed", "scope": "small synthetic arrays in memory only; no experiment files read or written",
            "checks": ["zero contrast", "per-image three-seed correctness mean", "constant improvement", "unequal group weighting",
                       "paired group support", "deterministic resampling", "sample SD ddof=1", "invalid-input rejection"]}


def main():
    parser = argparse.ArgumentParser(description="Compare explicitly selected completed development runs; never load model weights or images.")
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--manifest", type=Path)
    actions.add_argument("--self-test", action="store_true")
    actions.add_argument("--inspect-run")
    arguments = parser.parse_args()
    try:
        if arguments.self_test:
            output = self_test()
        elif arguments.inspect_run:
            train, _ = read_split_metadata(PROJECT, "train")
            dev, _ = read_split_metadata(PROJECT, "dev")
            run = load_completed_run(PROJECT, arguments.inspect_run, train, dev)
            output = {"state": "validated_single_run", "run_id": run.run_id, "best_epoch": run.result["best"]["epoch"],
                      "epochs": len(run.epochs), "metrics": run.metrics,
                      "scope": "parser consistency check only; no cohort inference, no files written"}
        else:
            output = run_manifest(PROJECT, arguments.manifest)
        print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))
    except (ComparisonError, KeyError, OSError, TypeError, ValueError) as error:
        print(json.dumps({"state": "refused", "reason": str(error), "conclusion": "No cohort conclusion; missing/incompatible evidence is not replaced with zeros"}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2) from error


if __name__ == "__main__":
    main()

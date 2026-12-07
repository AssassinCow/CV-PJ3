import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import statistics

from compare_cohort import (RUN_FILES, assert_metrics_equal, compare_keys, load_completed_run,
                            metrics_from_logits, normalized_source_hashes, read_json_bytes,
                            read_split_metadata, require)


ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = {
    "original": {"transform": "identity"},
    "jpeg95": {"transform": "full_image_jpeg", "quality": 95, "subsampling": 2},
    "jpeg75": {"transform": "full_image_jpeg", "quality": 75, "subsampling": 2},
    "resize075": {"transform": "full_image_downsample_restore", "scale": 0.75,
                  "resampling": "Pillow BILINEAR", "dimensions": "max(1, round(original * 0.75))"},
}
ARMS = {"parent": "B05_npr_jpeg_s{}", "mixed": "M01_npr_mixed_s{}"}
LIMITATIONS = [
    "只读取 train/dev 元数据、日志、预测表与评估汇总；checkpoint 仅计算文件哈希，不加载模型或打开图像。",
    "逐 epoch 样本顺序、完整计数与 epoch 末学习率可核验；现有日志未保存逐 batch 学习率、梯度和实际 optimizer.step 计数，不能独立核验其完整轨迹。",
    "曝光数和 batch_size 推得每 epoch 175 个预期更新；不将该推算当作逐 step 执行日志。",
    "CPU float32 仅作独立压力诊断，不混入 GPU BF16 主指标；均值仅在全部指定 seed 完成且比较条件通过时计算。",
    "本脚本检查保存的预测与指标及哈希关系，不重新执行模型；父 CPU 评估没有 receipt.json，无法追溯验证其生成后的历史完整性。",
    "压力配对核验 Torch/Pillow 版本、变换定义与逐图 crop 数；父 CPU 汇总未记录 libjpeg 版本，不能独立核验底层编码器版本完全一致。",
    "混合编码改变逐图编码与 batch 内相关性；改善不能唯一归因于 BatchNorm，也不是测试集或跨生成器泛化证明。",
]


def file_hash(path):
    checksum = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            checksum.update(block)
    return checksum.hexdigest()


def json_file(path):
    return read_json_bytes(path.read_bytes(), str(path))


def prediction_metrics(path, run, metadata):
    payload = path.read_bytes()
    rows = list(csv.DictReader(io.StringIO(payload.decode("utf-8-sig"))))
    indexed = {row["image_id"]: row for row in rows}
    require(len(rows) == len(indexed) == len(metadata) and set(indexed) == set(metadata), "Prediction IDs differ from dev")
    original_rows = list(csv.DictReader(io.StringIO((ROOT / "runs" / run.run_id / "predictions_dev.csv").read_text(encoding="utf-8-sig"))))
    views = {row["image_id"]: int(row["view_count"]) for row in original_rows}
    for image_id, row in indexed.items():
        expected = metadata[image_id]
        require(row["group_id"] == expected["group_id"] and int(row["label"]) == int(expected["label"]), "Prediction metadata differs")
        require(int(row["prediction"]) == int(float(row["logit"]) >= 0), "Nonzero prediction threshold")
        require(int(row["view_count"]) == views[image_id], "Evaluation crop count differs from training evaluation")
    logits = [float(indexed[image_id]["logit"]) for image_id in run.image_ids]
    return metrics_from_logits(run.labels, logits), [(logit >= 0) == int(label) for logit, label in zip(logits, run.labels)]


def collect_run(seed, arm, train_metadata, dev_metadata):
    run_id = ARMS[arm].format(seed)
    directory = ROOT / "runs" / run_id
    missing = [name for name in RUN_FILES if not (directory / name).is_file()]
    if missing:
        return {"status": "incomplete", "run_id": run_id, "missing_files": missing}, None
    try:
        if json_file(directory / "result.json").get("state") != "completed":
            return {"status": "incomplete", "run_id": run_id, "reason": "result state is not completed"}, None
        run = load_completed_run(ROOT, run_id, train_metadata, dev_metadata)
        require(run.config["seed"] == seed and run.config["epochs"] == 150, "Wrong seed or epoch budget")
        require(run.result["split_sha256"] == file_hash(ROOT / "splits" / "manifest.csv"), "Current manifest differs")
        expected_model = "npr" if arm == "parent" else "npr_mixed_encoding"
        require(run.config["model"] == expected_model and run.config["jpeg_probability"] == 0.3
                and run.config["pairing"] == "none" and run.config["input_mode"] == "native"
                and run.config["input_size"] == 128 and run.config["eval_crops"] == 5
                and run.config["batch_size"] == 32, "Unexpected comparison recipe")
        require(run.environment["gpu"] and run.config["amp"] and run.config["amp_dtype"] == "bfloat16", "GPU BF16 main table expected")
        receipt = {"status": "completed", "run_id": run_id, "metrics": run.metrics,
                   "best_epoch": run.result["best"]["epoch"], "file_sha256": run.file_hashes,
                   "initial_weights_sha256": run.environment["initial_weights_sha256"],
                   "precision": "GPU bfloat16", "checkpoint_reexecuted": False}
        return receipt, run
    except (ValueError, KeyError, TypeError, OSError) as error:
        return {"status": "invalid", "run_id": run_id, "reason": str(error)}, None


def compare_training(parent, mixed):
    require(not compare_keys(parent.config, mixed.config, {"run_id", "model", "mixed_encoding"}), "Parent recipe differs")
    require(parent.environment["initial_weights_sha256"] == mixed.environment["initial_weights_sha256"], "Initial parameters differ")
    require(parent.result["split_sha256"] == mixed.result["split_sha256"], "Split hashes differ")
    require(normalized_source_hashes(parent.result["source_hashes"]) == normalized_source_hashes(mixed.result["source_hashes"]), "Source hashes differ")
    require(parent.image_ids == mixed.image_ids and parent.group_ids == mixed.group_ids
            and parent.labels.tolist() == mixed.labels.tolist(), "Original prediction identity differs")
    for field in ("python", "torch", "torchvision", "cuda", "gpu", "parameters", "epoch_exposures", "train_images", "dev_images"):
        require(parent.environment[field] == mixed.environment[field], f"Environment differs: {field}")
    for left, right in zip(parent.epochs, mixed.epochs):
        for field in ("epoch", "sample_order_sha256", "train_images"):
            require(left[field] == right[field], f"Epoch {left['epoch']} differs: {field}")
        require(left["dev"]["images"] == right["dev"]["images"], "Dev counts differ")
        require(math.isclose(left["learning_rate"], right["learning_rate"], rel_tol=1e-12, abs_tol=1e-15), "Epoch-end learning rates differ")
    frozen = mixed.config["mixed_encoding"]
    require(frozen["reference_seed"] == parent.config["seed"] and frozen["manifest_sha256"] == parent.result["split_sha256"], "Adapter identity differs")
    require(normalized_source_hashes(frozen["source_hashes"]) == normalized_source_hashes(parent.result["source_hashes"]), "Adapter source differs")
    directory = ROOT / "runs" / mixed.run_id / "mixed_encoding_adapter"
    require(file_hash(directory / "wrapper_source.py") == frozen["adapter_sha256"], "Saved wrapper differs")
    require(json_file(directory / "config_snapshot.json") == mixed.config, "Saved adapter config differs")
    for record in mixed.epochs:
        path = directory / "allocations" / f"epoch_{record['epoch']:03d}.json"
        require(file_hash(path) == frozen["epoch_allocation_sha256"][str(record["epoch"])], "Saved allocation hash differs")
        plan = json_file(path)
        require(plan["seed"] == parent.config["seed"] and plan["epoch"] == record["epoch"]
                and plan["sample_order_sha256"] == record["sample_order_sha256"], "Saved allocation/log identity differs")
    return {"status": "passed", "epochs_checked": 150, "same_initial_weights": True,
            "same_recipe_except_run_id_model_alias_adapter": True, "same_sample_order": True,
            "same_epoch_end_learning_rate": True, "same_train_dev_counts": True,
            "saved_allocation_hashes_checked": 150, "expected_updates_per_epoch": 175,
            "actual_optimizer_step_count_independently_verified": False}


def paired_errors(parent, parent_correct, mixed_correct):
    categories = {"both_correct": [], "both_wrong": [], "parent_wrong_mixed_correct": [], "parent_correct_mixed_wrong": []}
    per_class = {str(label): {key: 0 for key in categories} for label in (0, 1)}
    for image_id, label, left, right in zip(parent.image_ids, parent.labels, parent_correct, mixed_correct):
        category = "both_correct" if left and right else "both_wrong" if not left and not right else "parent_wrong_mixed_correct" if right else "parent_correct_mixed_wrong"
        categories[category].append(image_id)
        per_class[str(int(label))][category] += 1
    counts = {key: len(value) for key, value in categories.items()}
    return {"images": len(parent.image_ids), "counts": counts, "per_class_counts": per_class,
            "error_image_ids": {key: value for key, value in categories.items() if key != "both_correct"},
            "accuracy_difference_percentage_points": 100 * (counts["parent_wrong_mixed_correct"] - counts["parent_correct_mixed_wrong"]) / len(parent.image_ids)}


def collect_evaluation(run, arm, device, condition, metadata, checkpoint_hash):
    base = ROOT / "analysis"
    directory = (base / ("evaluations_cpu" if device == "cpu" else "evaluations") / run.run_id if arm == "parent"
                 else base / "mixed_encoding_evaluations" / run.run_id / ("cpu_diagnostic" if device == "cpu" else "cuda")) / condition
    required = ("summary.json", "predictions.csv") + (("receipt.json",) if arm == "mixed" else ())
    missing = [name for name in required if not (directory / name).is_file()]
    if missing:
        return {"status": "incomplete", "path": str(directory), "missing_files": missing}, None
    try:
        summary = json_file(directory / "summary.json")
        require(summary["run_id"] == run.run_id and summary["condition"] == condition, "Evaluation identity differs")
        require(summary["device"] == device and summary["precision_diagnostic"] == (device == "cpu"), "Evaluation device differs")
        require(summary["precision"] == ("float32" if device == "cpu" else "bfloat16"), "Evaluation precision differs")
        require(summary["checkpoint_sha256"] == checkpoint_hash and summary["checkpoint_epoch"] == run.result["best"]["epoch"], "Checkpoint identity differs")
        require(summary["config_sha256"] == run.result["config_sha256"] and summary["split_sha256"] == run.result["split_sha256"], "Evaluation config/split differs")
        require(normalized_source_hashes(summary["source_hashes"]) == normalized_source_hashes(run.result["source_hashes"]), "Evaluation source differs")
        require(summary["fixed_logit_threshold"] == 0.0 and summary["transformation"] == CONDITIONS[condition], "Evaluation transform/threshold differs")
        require(summary["training_artifacts_modified"] is False, "Evaluation modified training artifacts")
        if arm == "parent":
            require(summary["environment_sha256"] == run.file_hashes["environment.json"]
                    and summary["training_csv_sha256"] == run.file_hashes["predictions_dev.csv"], "Parent evaluation training evidence differs")
            require(summary["crop_policy"] == {"input_mode": "native", "input_size": 128, "eval_crops": 5}, "Parent crop policy differs")
            require(summary["aggregation"] == "mean logit over original deduplicated evaluation crop coordinates", "Parent aggregation differs")
        else:
            require(summary["mixed_encoding"] == run.config["mixed_encoding"] and summary["aggregation"] == "mean_logit_per_image", "Mixed evaluation protocol differs")
            require(summary["input_pipeline"] == "original or one external stress then native128; no canonical transform", "Unexpected canonical input")
            require(summary["training_file_sha256"] == {**run.file_hashes, "best.pt": checkpoint_hash}, "Mixed evaluation training evidence differs")
            receipt = json_file(directory / "receipt.json")
            require(receipt["checkpoint_sha256"] == checkpoint_hash, "Receipt checkpoint differs")
            require(receipt["files"] == {name: file_hash(directory / name) for name in ("summary.json", "predictions.csv")}, "Receipt file hashes differ")
        metrics, correctness = prediction_metrics(directory / "predictions.csv", run, metadata)
        assert_metrics_equal(metrics, summary["metrics"], "Recomputed stress predictions")
        if condition == "original" and device == "cuda":
            require(summary.get("integrity_passed") is True, "CUDA original reproduction failed")
            assert_metrics_equal(metrics, run.metrics, "CUDA original versus saved GPU metrics")
        if condition == "original" and device == "cpu" and arm == "parent":
            require(summary.get("artifact_integrity_passed") is True, "Parent CPU artifact integrity failed")
        runtime = summary.get("runtime", summary)
        return {"status": "completed", "path": str(directory), "metrics": metrics, "precision": summary["precision"],
                "runtime": {field: runtime.get(field) for field in ("torch", "pillow")},
                "file_sha256": {name: file_hash(directory / name) for name in required},
                "checkpoint_sha256": checkpoint_hash}, correctness
    except (ValueError, KeyError, TypeError, OSError) as error:
        return {"status": "invalid", "path": str(directory), "reason": str(error)}, None


def aggregate(records, seeds):
    if any(record.get("status") != "completed" for record in records):
        return {"status": "incomplete", "requested_seeds": seeds, "mean": None}
    fields = ("accuracy", "bce", "real_recall", "fake_recall", "auc")
    return {"status": "completed", "seeds": seeds, "count": len(seeds),
            "mean": {field: statistics.mean(record["metrics"][field] for record in records) for field in fields},
            "sample_std": {field: statistics.stdev(record["metrics"][field] for record in records) if len(records) > 1 else None for field in fields}}


def build_report(seeds):
    train_metadata, train_hash = read_split_metadata(ROOT, "train")
    dev_metadata, dev_hash = read_split_metadata(ROOT, "dev")
    report = {"created_at": datetime.now(timezone.utc).isoformat(), "seeds": seeds,
              "scope": "development only", "metadata_sha256": {"train": train_hash, "dev": dev_hash},
              "script_sha256": file_hash(Path(__file__)), "gpu_main": {}, "cpu_pressure": {}, "cuda_reevaluation": {},
              "limitations": LIMITATIONS, "errors": []}
    for seed in seeds:
        key = str(seed)
        runs = {}
        main = report["gpu_main"][key] = {}
        for arm in ARMS:
            main[arm], runs[arm] = collect_run(seed, arm, train_metadata, dev_metadata)
        if all(runs.values()):
            try:
                main["comparison_checks"] = compare_training(runs["parent"], runs["mixed"])
                main["paired_errors"] = paired_errors(runs["parent"], runs["parent"].correctness, runs["mixed"].correctness)
            except (ValueError, KeyError, TypeError, OSError) as error:
                main["comparison_checks"] = {"status": "invalid", "reason": str(error)}
        else:
            main["comparison_checks"] = {"status": "incomplete", "reason": "Both completed runs are required"}
        for device, section in (("cpu", "cpu_pressure"), ("cuda", "cuda_reevaluation")):
            report[section][key] = {}
            checkpoints = {arm: file_hash(ROOT / "runs" / run.run_id / "best.pt")
                           for arm, run in runs.items() if run and (ROOT / "runs" / run.run_id / "best.pt").is_file()}
            for condition in CONDITIONS:
                entry = report[section][key][condition] = {}
                correctness = {}
                for arm, run in runs.items():
                    if run and arm in checkpoints:
                        entry[arm], correctness[arm] = collect_evaluation(run, arm, device, condition, dev_metadata, checkpoints[arm])
                    else:
                        entry[arm] = {"status": "incomplete", "reason": "Completed run and checkpoint required"}
                ready = main["comparison_checks"]["status"] == "passed" and all(entry[arm]["status"] == "completed" for arm in ARMS)
                if ready:
                    equal_runtime = entry["parent"]["runtime"] == entry["mixed"]["runtime"] and all(entry["parent"]["runtime"].values())
                    originals_ready = condition == "original" or report[section][key]["original"].get("paired_errors") is not None
                    if equal_runtime and originals_ready:
                        entry["paired_errors"] = paired_errors(runs["parent"], correctness["parent"], correctness["mixed"])
                    else:
                        entry["comparison_checks"] = {"status": "invalid" if not equal_runtime else "incomplete",
                                                       "reason": "Runtime differs/missing or same-device original verification unavailable"}
    report["means"] = {"gpu_main": {}, "cpu_pressure": {}, "cuda_reevaluation": {}}
    all_pairs = all(report["gpu_main"][str(seed)]["comparison_checks"]["status"] == "passed" for seed in seeds)
    for arm in ARMS:
        report["means"]["gpu_main"][arm] = aggregate([report["gpu_main"][str(seed)][arm] for seed in seeds], seeds) if all_pairs else {"status": "incomplete", "mean": None}
    for section in ("cpu_pressure", "cuda_reevaluation"):
        for condition in CONDITIONS:
            entries = [report[section][str(seed)][condition] for seed in seeds]
            report["means"][section][condition] = {arm: aggregate([entry[arm] for entry in entries], seeds)
                if all("paired_errors" in entry for entry in entries) else {"status": "incomplete", "mean": None} for arm in ARMS}
    def find_invalid(value, location):
        if isinstance(value, dict):
            if value.get("status") == "invalid":
                report["errors"].append({"location": location, "reason": value.get("reason")})
            for name, nested in value.items():
                find_invalid(nested, f"{location}/{name}")
    for section in ("gpu_main", "cpu_pressure", "cuda_reevaluation"):
        find_invalid(report[section], section)
    report["status"] = "invalid" if report["errors"] else "completed" if all_pairs and all(
        report["means"]["cpu_pressure"][condition]["parent"]["status"] == "completed" for condition in CONDITIONS) else "incomplete"
    return report


def score(record):
    return f"{record['metrics']['accuracy'] * 100:.4f}%" if record.get("status") == "completed" else "未完成" if record.get("status") == "incomplete" else "校验失败"


def difference(entry):
    errors = entry.get("paired_errors")
    return f"{errors['accuracy_difference_percentage_points']:+.4f}" if errors else "—"


def render(report):
    lines = ["# NPR 批内混合编码对照", "", f"指定 seeds：{report['seeds']}；状态：{report['status']}。缺失结果不记零，不挑选最高分 seed。", "",
             "## GPU 原始 dev 主表", "", "| Seed | 父流程 Accuracy | 混合编码 Accuracy | 差值（百分点） | 公平性核验 |", "|---|---:|---:|---:|---|"]
    for seed, entry in report["gpu_main"].items():
        lines.append(f"| {seed} | {score(entry['parent'])} | {score(entry['mixed'])} | {difference(entry)} | {entry['comparison_checks']['status']} |")
    means = report["means"]["gpu_main"]
    if all(means[arm]["status"] == "completed" for arm in ARMS):
        lines.append(f"| 全部指定 seed 均值 | {means['parent']['mean']['accuracy'] * 100:.4f}% | {means['mixed']['mean']['accuracy'] * 100:.4f}% | {(means['mixed']['mean']['accuracy'] - means['parent']['mean']['accuracy']) * 100:+.4f} | 全部通过 |")
    else:
        lines.extend(["", "全部指定 seed 的配对条件尚未满足，暂不计算跨 seed 均值。"])
    for section, title in (("cpu_pressure", "CPU float32 压力诊断"), ("cuda_reevaluation", "CUDA BF16 复测附表（若已执行）")):
        lines.extend(["", f"## {title}", "", "| Seed | 条件 | 父流程 Accuracy | 混合编码 Accuracy | 差值（百分点） |", "|---|---|---:|---:|---:|"])
        for seed, conditions in report[section].items():
            for condition, entry in conditions.items():
                lines.append(f"| {seed} | {condition} | {score(entry['parent'])} | {score(entry['mixed'])} | {difference(entry)} |")
        for condition, means in report["means"][section].items():
            if all(means[arm]["status"] == "completed" for arm in ARMS):
                lines.append(f"| 全部指定 seed 均值 | {condition} | {means['parent']['mean']['accuracy'] * 100:.4f}% | {means['mixed']['mean']['accuracy'] * 100:.4f}% | {(means['mixed']['mean']['accuracy'] - means['parent']['mean']['accuracy']) * 100:+.4f} |")
    lines.extend(["", "## 逐图错误对应", "", "| 评估 | Seed | 同对 | 同错 | 父错→混合对 | 父对→混合错 |", "|---|---|---:|---:|---:|---:|"])
    comparisons = [("GPU original", seed, entry) for seed, entry in report["gpu_main"].items()]
    comparisons.extend((f"{section} {condition}", seed, entry) for section in ("cpu_pressure", "cuda_reevaluation")
                       for seed, conditions in report[section].items() for condition, entry in conditions.items())
    for label, seed, entry in comparisons:
        if "paired_errors" in entry:
            counts = entry["paired_errors"]["counts"]
            lines.append(f"| {label} | {seed} | {counts['both_correct']} | {counts['both_wrong']} | {counts['parent_wrong_mixed_correct']} | {counts['parent_correct_mixed_wrong']} |")
    lines.extend(["", "逐类计数、共有错误和互补错误的 image_id、BCE/AUC、标准差及文件哈希见分析 JSON。", "", "## 证据边界", ""])
    lines.extend(f"- {item}" for item in report["limitations"])
    if report["errors"]:
        lines.extend(["", "## 校验失败", ""])
        lines.extend(f"- {item['location']}: {item['reason']}" for item in report["errors"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Compare completed NPR mixed-encoding logs and dev prediction artifacts; no model execution.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[17], choices=(17, 29, 43))
    parser.add_argument("--check-only", action="store_true", help="Validate and report status without writing output files")
    arguments = parser.parse_args()
    if arguments.seeds not in ([17], [17, 29, 43]):
        parser.error("Use --seeds 17 or --seeds 17 29 43; do not select the best seed")
    report = build_report(arguments.seeds)
    if not arguments.check_only:
        (ROOT / "research" / "mixed_encoding_comparison.md").write_text(render(report), encoding="utf-8")
        (ROOT / "analysis" / "mixed_encoding_comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "seeds": arguments.seeds, "errors": report["errors"],
                      "gpu_run_status": {seed: {arm: entry[arm]["status"] for arm in ARMS} for seed, entry in report["gpu_main"].items()},
                      "outputs_written": not arguments.check_only}, ensure_ascii=False))
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

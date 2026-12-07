import argparse
import csv
from datetime import datetime
import hashlib
import io
import json
import math
import os
from pathlib import Path
from zoneinfo import ZoneInfo

from compare_cohort import (
    assert_metrics_equal,
    compare_keys,
    load_completed_run,
    metrics_from_logits,
    normalized_source_hashes,
    read_split_metadata,
    require,
)


ROOT = Path(__file__).resolve().parents[1]
PARENT = "B01_npr_base_s17"
CANDIDATE = "I01_npr_scale_s17"
CONDITIONS = {
    "original": {"transform": "identity"},
    "jpeg95": {"transform": "full_image_jpeg", "quality": 95, "subsampling": 2},
    "jpeg75": {"transform": "full_image_jpeg", "quality": 75, "subsampling": 2},
    "resize075": {"transform": "full_image_downsample_restore", "scale": 0.75,
                  "resampling": "Pillow BILINEAR", "dimensions": "max(1, round(original * 0.75))"},
}


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    require(isinstance(value, dict), f"Expected JSON object: {path}")
    return value


def check_evaluation_protocol(summary, condition, config):
    require(summary["device"] == "cuda" and summary.get("precision_diagnostic") is False,
            "Only non-diagnostic CUDA evaluation is comparable")
    require(config.get("amp") is True and summary["precision"] == config["amp_dtype"] == "bfloat16",
            "Expected the fixed CUDA bfloat16 evaluation contract")
    require(summary["condition"] == condition and summary["transformation"] == CONDITIONS[condition],
            f"Unexpected evaluation transform: {condition}")
    require(summary["crop_policy"] == {"input_mode": "native", "input_size": 128, "eval_crops": 5},
            "Evaluation crop policy differs")
    require(summary["aggregation"] == "mean logit over original deduplicated evaluation crop coordinates"
            and summary["fixed_logit_threshold"] == 0.0, "Aggregation or threshold differs")
    require(summary["scope"] == "dev images only; no audit/test images read"
            and summary["original_dimensions_preserved"] is True
            and summary["training_artifacts_modified"] is False, "Unexpected evaluation scope or side effect")
    require(summary["metrics"]["images"] == 1200, "Evaluation must cover all 1200 development images")
    if condition == "original":
        for field in ("integrity_passed", "training_csv_available"):
            require(summary.get(field) is True, f"Original evaluation failed {field}")
        for field in ("checkpoint_metric_check", "training_csv_metric_check", "comparison_with_training_csv"):
            require(summary.get(field, {}).get("consistent") is True, f"Original evaluation failed {field}")
    else:
        require(summary["comparison_with_reevaluated_original"]["metadata_equal"] is True,
                "Stress evaluation metadata differs from original")


def evaluation_predictions(path, metadata):
    payload = path.read_bytes()
    rows = list(csv.DictReader(io.StringIO(payload.decode("utf-8-sig"))))
    indexed = {row["image_id"]: row for row in rows}
    require(len(rows) == len(indexed) == len(metadata) and set(indexed) == set(metadata),
            f"Evaluation predictions do not cover exactly the fixed development set: {path}")
    ordered_ids = sorted(metadata)
    for image_id in ordered_ids:
        row, expected = indexed[image_id], metadata[image_id]
        require(int(row["label"]) == int(expected["label"]) and row["group_id"] == expected["group_id"],
                f"Prediction metadata differs: {image_id}")
        require(math.isfinite(float(row["logit"])) and int(row["prediction"]) == int(float(row["logit"]) >= 0),
                f"Invalid logit or prediction threshold: {image_id}")
        require(1 <= int(row["view_count"]) <= 5, f"Unexpected deduplicated view count: {image_id}")
    metrics = metrics_from_logits([int(indexed[image_id]["label"]) for image_id in ordered_ids],
                                 [float(indexed[image_id]["logit"]) for image_id in ordered_ids])
    return metrics, hashlib.sha256(payload).hexdigest()


def load_evaluations(run, metadata):
    checkpoint_hash = file_hash(ROOT / "runs" / run.run_id / "best.pt")
    evaluations, hashes = {}, {}
    for condition in CONDITIONS:
        directory = ROOT / "analysis/evaluations" / run.run_id / condition
        summary_path = directory / "summary.json"
        summary_hash = file_hash(summary_path)
        summary = read_json(summary_path)
        check_evaluation_protocol(summary, condition, run.config)
        require(summary["run_id"] == run.run_id and summary["checkpoint_sha256"] == checkpoint_hash,
                f"Wrong checkpoint/run identity: {run.run_id}/{condition}")
        require(Path(summary["checkpoint"]).resolve() == (ROOT / "runs" / run.run_id / "best.pt").resolve(),
                "Evaluation checkpoint path differs")
        require(summary["checkpoint_epoch"] == run.result["best"]["epoch"]
                and summary["config_sha256"] == run.result["config_sha256"]
                and summary["split_sha256"] == run.result["split_sha256"]
                and normalized_source_hashes(summary["source_hashes"]) == normalized_source_hashes(run.result["source_hashes"]),
                "Checkpoint-bound evaluation configuration/source/split identity differs")
        require(summary["environment_sha256"] == run.file_hashes["environment.json"]
                and summary["training_csv_sha256"] == run.file_hashes["predictions_dev.csv"],
                "Evaluation references changed training artifacts")
        require(summary["script_sha256"] == file_hash(ROOT / "scripts/evaluate_dev.py"),
                "Evaluator implementation changed")
        require(summary["torch"] == summary["training_torch"] == run.environment["torch"],
                "Evaluation Torch version differs from training")
        prediction_metrics, prediction_hash = evaluation_predictions(directory / "predictions.csv", metadata)
        assert_metrics_equal(summary["metrics"], prediction_metrics, f"{run.run_id}/{condition} saved evaluation")
        if condition == "original":
            assert_metrics_equal(summary["metrics"], run.result["best"], f"{run.run_id} checkpoint original replay")
        evaluations[condition] = summary
        hashes[str(summary_path.relative_to(ROOT))] = summary_hash
        hashes[str((directory / "predictions.csv").relative_to(ROOT))] = prediction_hash
    require(file_hash(ROOT / "runs" / run.run_id / "best.pt") == checkpoint_hash,
            "Checkpoint changed while comparing")
    return evaluations, {**hashes, f"runs/{run.run_id}/best.pt": checkpoint_hash}


def build_report():
    train_metadata, train_hash = read_split_metadata(ROOT, "train")
    dev_metadata, dev_hash = read_split_metadata(ROOT, "dev")
    require(len(train_metadata) == 5600 and len(dev_metadata) == 1200, "Expected fixed train5600/dev1200")
    parent = load_completed_run(ROOT, PARENT, train_metadata, dev_metadata)
    candidate = load_completed_run(ROOT, CANDIDATE, train_metadata, dev_metadata)
    require(parent.config["model"] == "npr" and candidate.config["model"] == "npr_scale_input",
            "Unexpected parent or candidate architecture")
    require(not compare_keys(parent.config, candidate.config, {"run_id", "model", "input_adapter"}),
            "Parent and candidate differ beyond the isolated input adapter")
    require(parent.config["seed"] == candidate.config["seed"] == 17
            and parent.config["epochs"] == candidate.config["epochs"] == 150
            and parent.config["pairing"] == "none" and parent.config["jpeg_probability"] == 0,
            "This comparison is the seed17 scale-only 150-epoch trial")
    require(parent.environment["initial_weights_sha256"] == candidate.environment["initial_weights_sha256"],
            "Different random initial weights")
    require([record["sample_order_sha256"] for record in parent.epochs]
            == [record["sample_order_sha256"] for record in candidate.epochs], "Per-epoch sample order differs")
    require([record["learning_rate"] for record in parent.epochs]
            == [record["learning_rate"] for record in candidate.epochs], "Per-epoch learning rate differs")
    require(parent.result["split_sha256"] == candidate.result["split_sha256"] == file_hash(ROOT / "splits/manifest.csv"),
            "Split identity differs")
    source = normalized_source_hashes(parent.result["source_hashes"])
    require(source == normalized_source_hashes(candidate.result["source_hashes"]), "Frozen source differs")
    require(source == {str(path.relative_to(ROOT)).replace("\\", "/"): file_hash(path)
                       for path in sorted((ROOT / "src").rglob("*.py"))}, "Current source differs from frozen runs")
    for field in ("python", "torch", "torchvision", "cuda", "parameters", "gpu"):
        require(parent.environment[field] == candidate.environment[field], f"Training environment differs: {field}")
    adapter = candidate.config["input_adapter"]
    require(adapter["diagnostic"] is False and adapter["parent_run_id"] == PARENT
            and adapter["parent_files"] == parent.file_hashes, "Frozen adapter parent identity differs")
    require(adapter["manifest_sha256"] == candidate.result["split_sha256"]
            and normalized_source_hashes(adapter["source_hashes"]) == source, "Adapter source/split identity differs")
    require(adapter["scale"]["probability"] == 0.3 and adapter["scale"]["factors"] == [0.75, 0.875],
            "Unexpected scale exposure protocol")
    require(adapter["adapter_sha256"] == file_hash(ROOT / "scripts/consistent_inputs.py")
            == file_hash(ROOT / "runs" / CANDIDATE / "input_adapter_source.py"), "Adapter source snapshot changed")
    require(adapter["baseline_config_sha256"] == file_hash(ROOT / "configs/npr_base_s17.json"), "Parent configuration changed")
    require(set(adapter["dependencies"]) == {"scripts/evaluate_dev.py", "scripts/mixed_encoding.py", "scripts/compare_cohort.py"},
            "Unexpected adapter dependency set")
    for name, digest in adapter["dependencies"].items():
        require(file_hash(ROOT / name) == digest, f"Frozen dependency changed: {name}")
    parent_evaluations, parent_hashes = load_evaluations(parent, dev_metadata)
    candidate_evaluations, candidate_hashes = load_evaluations(candidate, dev_metadata)
    comparisons = []
    for condition in CONDITIONS:
        first, second = parent_evaluations[condition], candidate_evaluations[condition]
        for field in ("precision", "device", "torch", "pillow", "script_sha256", "torch_threads", "num_workers"):
            require(first[field] == second[field], f"Evaluation conditions differ: {field}")
        require(first["pillow"] == adapter["pillow"], "Evaluation Pillow differs from frozen input adapter")
        parent_count = first["metrics"]["accuracy"] * 1200
        candidate_count = second["metrics"]["accuracy"] * 1200
        require(math.isclose(parent_count, round(parent_count), abs_tol=1e-7)
                and math.isclose(candidate_count, round(candidate_count), abs_tol=1e-7), "Nonintegral correct-image count")
        comparisons.append({"condition": condition, "parent": first["metrics"], "candidate": second["metrics"],
                            "accuracy_difference_percentage_points": 100 * (second["metrics"]["accuracy"] - first["metrics"]["accuracy"]),
                            "bce_difference": second["metrics"]["bce"] - first["metrics"]["bce"],
                            "parent_correct_images": round(parent_count), "candidate_correct_images": round(candidate_count),
                            "net_correct_image_change": round(candidate_count) - round(parent_count)})
    hashes = {**parent_hashes, **candidate_hashes}
    for run in (parent, candidate):
        hashes.update({f"runs/{run.run_id}/{name}": digest for name, digest in run.file_hashes.items()})
    hashes.update({"splits/train.csv": train_hash, "splits/dev.csv": dev_hash,
                   "splits/manifest.csv": parent.result["split_sha256"], "scripts/compare_input_scale.py": file_hash(__file__)})
    require(all(file_hash(ROOT / name) == digest for name, digest in hashes.items()), "Input evidence changed during comparison")
    original = comparisons[0]
    verdict = "higher_original_accuracy" if original["net_correct_image_change"] > 0 else (
        "lower_original_accuracy" if original["net_correct_image_change"] < 0 else "equal_original_accuracy")
    return {"generated_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(), "parent": PARENT, "candidate": CANDIDATE,
            "scope": "single-seed development exploration; no audit/test images, no model loading or GPU computation",
            "validation_passed": True, "seed": 17, "epochs_per_run": 150, "train_images": 5600, "dev_images": 1200,
            "same_initial_weights": True, "same_150_epoch_sample_order": True, "same_learning_rate_sequence": True,
            "same_source_split_and_non_adapter_config": True, "original_replay_integrity_passed": True,
            "adapter": adapter, "comparisons": comparisons, "original_outcome": verdict,
            "promoted": False, "primary_metric": "original image-level Accuracy; lower BCE breaks ties; fixed logit threshold 0",
            "confirmation_required": "seeds17/29/43 under a fixed protocol, then frozen untouched audit; one seed cannot establish efficacy",
            "checkpoint_binding": "best.pt byte hash matches the evaluator's loaded checkpoint identity; this script does not deserialize weights",
            "evidence_sha256": hashes}


def markdown(report):
    lines = ["# 输入尺度增强单种子对照", "", f"生成时间：{report['generated_at']}。", "",
             "比较 `B01_npr_base_s17` 与 `I01_npr_scale_s17`。两者均随机初始化、seed17、完整150轮，训练5600/开发1200；",
             "唯一活动训练变化是以0.3概率对整批两类图像共同执行0.75或0.875倍缩小后恢复，随后使用原生128裁块。JPEG概率为0，未加入配对损失。", "",
             "已通过：同初始权重、150轮样本顺序与学习率、固定源码/划分及其余配置一致；每个条件均来自CUDA bfloat16。",
             "八份评估摘要及逐图预测均已核对，原图重推理完整性通过，checkpoint字节哈希与评估身份一致。本比较脚本不反序列化权重。", "",
             "| 条件 | 父模型Accuracy | 尺度模型Accuracy | 差值（百分点） | 净多判对图数 | 父模型BCE | 尺度模型BCE |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for item in report["comparisons"]:
        lines.append(f"| {item['condition']} | {100 * item['parent']['accuracy']:.4f}% | {100 * item['candidate']['accuracy']:.4f}% | "
                     f"{item['accuracy_difference_percentage_points']:+.4f} | {item['net_correct_image_change']:+d} | "
                     f"{item['parent']['bce']:.6f} | {item['candidate']['bce']:.6f} |")
    original = report["comparisons"][0]
    lines.extend(["", f"原图主指标净变化：{original['net_correct_image_change']:+d}/1200张，"
                  f"BCE差值（候选−父模型）为{original['bce_difference']:+.6f}。Accuracy相同时才用BCE判断开发选模优劣。", "",
                  "此处是单种子探索，**不自动晋升候选**。即使原图或压力条件改善，也需要固定协议下的17/29/43三种子确认；",
                  "JPEG/缩放压力结果不能替代原图主指标，也不能证明广泛的未见生成器泛化。开发集参与checkpoint选择，最终审查仍需在方案冻结后进行。", "",
                  "完整指标、身份核对及输入文件哈希见 `research/input_scale_results.json`。没有读取封存audit/test图像，没有改写原始训练数据或旧运行。", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Validate and compare the completed seed17 scale trial using saved CUDA evaluation evidence only")
    parser.add_argument("--check-only", action="store_true", help="Validate all evidence without writing reports")
    arguments = parser.parse_args()
    outputs = (ROOT / "research/input_scale_results.json", ROOT / "research/input_scale_results.md")
    if not arguments.check_only:
        require(not any(path.exists() for path in outputs), "Comparison reports already exist; refusing to overwrite")
    report = build_report()
    if not arguments.check_only:
        payloads = (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", markdown(report))
        for path, payload in zip(outputs, payloads):
            with path.open("x", encoding="utf-8", newline="\n") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
    print(json.dumps({"state": "validated" if arguments.check_only else "completed", "promoted": False,
                      "original_outcome": report["original_outcome"], "comparisons": report["comparisons"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

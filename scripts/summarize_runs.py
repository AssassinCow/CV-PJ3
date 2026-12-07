import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score


def read_json(path, warnings):
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as error:
        warnings.append(f"Cannot read {path.name}: {type(error).__name__}")
        return {}


def read_metrics(path, warnings):
    if not path.exists():
        return []
    payload = path.read_text(encoding="utf-8-sig")
    lines = payload.splitlines()
    records = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            if "epoch" not in record or "dev" not in record:
                raise ValueError("Missing metric fields")
            records.append(record)
        except (json.JSONDecodeError, ValueError):
            position = "incomplete final line" if index == len(lines) - 1 else f"line {index + 1}"
            warnings.append(f"Skipped {position} in metrics.jsonl")
    by_epoch = {}
    for record in records:
        by_epoch[int(record["epoch"])] = record
    if len(by_epoch) != len(records):
        warnings.append("Repeated epoch records found; plotting last record per epoch")
    return [by_epoch[epoch] for epoch in sorted(by_epoch)]


def read_split(path, expected):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if any(row["split"] != expected for row in rows):
        raise ValueError(f"Unexpected split contents: {path}")
    if len({row["image_id"] for row in rows}) != len(rows):
        raise ValueError(f"Repeated image IDs in {path}")
    return {row["image_id"]: row for row in rows}


def prediction_metrics(rows):
    if not rows:
        return None
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    logits = np.asarray([float(row["logit"]) for row in rows], dtype=np.float64)
    if not np.all(np.isfinite(logits)):
        raise ValueError("Prediction logits contain non-finite values")
    predictions = logits >= 0
    real_mask = labels == 0
    fake_mask = labels == 1
    return {
        "images": len(rows),
        "real_images": int(real_mask.sum()),
        "fake_images": int(fake_mask.sum()),
        "accuracy": float(np.mean(predictions == labels)),
        "bce": float(np.mean(np.logaddexp(0, logits) - labels * logits)),
        "auc": float(roc_auc_score(labels, logits)) if real_mask.any() and fake_mask.any() else None,
        "real_recall": float(np.mean(~predictions[real_mask])) if real_mask.any() else None,
        "fake_recall": float(np.mean(predictions[fake_mask])) if fake_mask.any() else None,
    }


def same_metrics(first, second):
    if not first or not second:
        return False
    for key in ["accuracy", "bce", "auc", "real_recall", "fake_recall"]:
        if first.get(key) is None or second.get(key) is None:
            if first.get(key) != second.get(key):
                return False
        elif not math.isclose(float(first[key]), float(second[key]), rel_tol=1e-8, abs_tol=1e-8):
            return False
    return int(first.get("images", -1)) == int(second.get("images", -2))


def read_predictions(path, dev_metadata, warnings):
    if not path.exists():
        return [], None
    try:
        payload = path.read_bytes()
        rows = list(csv.DictReader(io.StringIO(payload.decode("utf-8-sig"))))
        image_ids = [row["image_id"] for row in rows]
        if len(set(image_ids)) != len(image_ids):
            raise ValueError("Duplicate prediction image IDs")
        for row in rows:
            metadata = dev_metadata.get(row["image_id"])
            if metadata is None:
                raise ValueError("Prediction ID is not in the development split")
            if int(row["label"]) != int(metadata["label"]):
                raise ValueError("Prediction label differs from development metadata")
            if row.get("group_id") and row["group_id"] != metadata["group_id"]:
                raise ValueError("Prediction group differs from development metadata")
            if int(row["prediction"]) != int(float(row["logit"]) >= 0):
                raise ValueError("Stored prediction differs from fixed threshold 0.5")
        prediction_metrics(rows)
        return rows, hashlib.sha256(payload).hexdigest()
    except (OSError, ValueError, KeyError) as error:
        warnings.append(f"Predictions not summarized: {error}")
        return [], None


def finite_series(records, key, nested=False):
    values = []
    for record in records:
        source = record.get("dev", {}) if nested else record
        value = source.get(key)
        values.append(float(value) if value is not None else np.nan)
    return values


def plot_run(run_id, model, records, figure_root):
    if not records:
        return None
    safe_name = re.sub(r"[^a-zA-Z0-9_.-]+", "_", run_id)
    filename = f"{safe_name}_training.png"
    figure, axes = plt.subplots(2, 2, figsize=(12, 7.2), layout="constrained")
    epochs = [int(record["epoch"]) for record in records]
    axes[0, 0].plot(epochs, finite_series(records, "train_bce"), label="Train BCE", color="#0072B2")
    axes[0, 0].plot(epochs, finite_series(records, "bce", True), label="Dev BCE", color="#D55E00")
    axes[0, 0].set(title="Binary cross-entropy", ylabel="BCE")
    axes[0, 1].plot(epochs, finite_series(records, "train_accuracy"), label="Train accuracy", color="#0072B2")
    axes[0, 1].plot(epochs, finite_series(records, "accuracy", True), label="Dev accuracy", color="#D55E00")
    axes[0, 1].set(title="Accuracy", ylabel="Fraction", ylim=(0, 1))
    axes[1, 0].plot(epochs, finite_series(records, "real_recall", True), label="Real recall", color="#009E73")
    axes[1, 0].plot(epochs, finite_series(records, "fake_recall", True), label="AI recall", color="#CC79A7")
    axes[1, 0].plot(epochs, finite_series(records, "auc", True), label="Dev AUC", color="#E69F00", linestyle="--")
    axes[1, 0].set(title="Class recall and AUC", ylabel="Fraction", ylim=(0, 1))
    axes[1, 1].plot(epochs, finite_series(records, "learning_rate"), label="Learning rate", color="#0072B2")
    axes[1, 1].set(title="Learning-rate schedule", ylabel="Learning rate")
    for axis in axes.ravel():
        axis.set_xlabel("Completed epoch")
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    figure.suptitle(f"{model}: {run_id}\nDevelopment monitoring; single-run evidence", fontsize=13)
    figure_root.mkdir(parents=True, exist_ok=True)
    temporary = figure_root / f"{filename}.tmp"
    figure.savefig(temporary, dpi=145, format="png")
    plt.close(figure)
    os.replace(temporary, figure_root / filename)
    return filename


def format_value(value, percentage=False):
    if value is None or not math.isfinite(float(value)):
        return "—"
    return f"{100 * float(value):.2f}%" if percentage else f"{float(value):.4f}"


def metric_cells(metrics):
    if metrics is None:
        return ["—"] * 5
    return [format_value(metrics.get("accuracy"), True), format_value(metrics.get("bce")),
            format_value(metrics.get("auc")), format_value(metrics.get("real_recall"), True),
            format_value(metrics.get("fake_recall"), True)]


def summarize_run(directory, dev_metadata, figure_root):
    warnings = []
    config = read_json(directory / "config.json", warnings)
    status = read_json(directory / "status.json", warnings)
    result = read_json(directory / "result.json", warnings)
    records = read_metrics(directory / "metrics.jsonl", warnings)
    predictions, prediction_sha = read_predictions(directory / "predictions_dev.csv", dev_metadata, warnings)
    observed = prediction_metrics(predictions)
    health = directory.name.startswith("health_") or bool(config.get("limit_train") or config.get("limit_dev"))
    complete_scope = len(predictions) == len(dev_metadata) and bool(predictions)
    if predictions and not complete_scope:
        warnings.append(f"Prediction scope is {len(predictions)}/{len(dev_metadata)} development images; exclude from full-data comparison")
    state = result.get("state") or status.get("state") or ("running" if records else "not_started")
    latest_epoch = max((int(record["epoch"]) for record in records), default=0)
    candidates = [(record["epoch"], record["dev"]) for record in records]
    if status.get("best"):
        candidates.append((status["best"].get("epoch"), status["best"]))
    if result.get("best"):
        candidates.append((result["best"].get("epoch"), result["best"]))
    matching_epochs = [epoch for epoch, values in candidates if epoch is not None and same_metrics(observed, values)]
    prediction_epoch = min(matching_epochs) if matching_epochs else None
    if observed and prediction_epoch is None:
        warnings.append("Prediction snapshot does not match a logged metric record yet; epoch attribution withheld")
    if result.get("best") and observed and not same_metrics(observed, result["best"]):
        warnings.append("Completed result and prediction snapshot differ; verify before using scores")
    best_logged = max(records, key=lambda record: (record["dev"].get("accuracy", -1), -record["dev"].get("bce", math.inf), -record["epoch"])) if records else None
    subgroup_rows = [
        ("全部开发图", predictions),
        ("原图短边小于128", [row for row in predictions if int(dev_metadata[row["image_id"]]["small_image"]) == 1]),
        ("原图短边至少128", [row for row in predictions if int(dev_metadata[row["image_id"]]["small_image"]) == 0]),
        ("原图恰为128×128", [row for row in predictions if int(dev_metadata[row["image_id"]]["width"]) == 128 and int(dev_metadata[row["image_id"]]["height"]) == 128]),
    ]
    return {
        "run_id": directory.name,
        "model": config.get("model", "unknown"),
        "seed": config.get("seed", "unknown"),
        "pairing": config.get("pairing", "none"),
        "jpeg_probability": config.get("jpeg_probability", 0),
        "state": state,
        "health": health,
        "full_development_scope": complete_scope,
        "latest_epoch": latest_epoch,
        "planned_epochs": config.get("epochs", "unknown"),
        "prediction_epoch": prediction_epoch,
        "prediction_sha256": prediction_sha,
        "prediction_metrics": observed,
        "best_logged_epoch": best_logged["epoch"] if best_logged else None,
        "best_logged_metrics": best_logged["dev"] if best_logged else None,
        "subgroups": [(name, prediction_metrics(rows)) for name, rows in subgroup_rows],
        "figure": plot_run(directory.name, config.get("model", "unknown"), records, figure_root) if not health else None,
        "warnings": warnings,
        "wall_seconds": result.get("wall_seconds", status.get("wall_seconds", records[-1].get("wall_seconds") if records else None)),
    }


def build_markdown(summaries, train_metadata, dev_metadata):
    updated = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M:%S %Z")
    lines = ["# PJ3 开发实验结果摘要", "", f"生成时间：{updated}", "",
             f"固定划分：训练 {len(train_metadata)} 张，开发 {len(dev_metadata)} 张。本文仅汇总既有训练日志与开发预测，不加载模型、GPU、audit图像或test图像。", "",
             "所有分数均为开发集证据，使用AI概率0.5（logit 0）阈值。最佳checkpoint已经由开发数据选择，因此不是独立最终审查结果。单种子结果标为 provisional，不据此宣布最强方法或泛化能力。", "",
             "运行中预测文件对应最近保存的最佳checkpoint，不一定是最新epoch；下表分数从当前预测CSV重算，能与日志核对时才标注其epoch。状态来自训练进程写出的状态文件，不额外判断进程存活。", ""]
    models = defaultdict(list)
    health_runs = []
    for summary in summaries:
        if summary["health"]:
            health_runs.append(summary)
        else:
            models[summary["model"]].append(summary)
    if not models:
        lines.extend(["尚无正式实验结果。", ""])
    for model in sorted(models):
        lines.extend([f"## {model}", "", "各行是独立单种子运行（single-seed provisional）；不同配方与种子不混合求平均。", "",
                      "| Run | 状态 | Seed | 完成轮数 | 预测epoch | Accuracy | BCE | AUC | 真实召回 | AI召回 |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for summary in sorted(models[model], key=lambda item: item["run_id"]):
            row = [summary["run_id"], summary["state"], str(summary["seed"]), f"{summary['latest_epoch']}/{summary['planned_epochs']}", str(summary["prediction_epoch"] or "待核对"), *metric_cells(summary["prediction_metrics"])]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
        for summary in sorted(models[model], key=lambda item: item["run_id"]):
            lines.extend([f"### {summary['run_id']}", "",
                          f"配对策略：{summary['pairing']}；JPEG增强概率：{summary['jpeg_probability']}；完整开发范围：{'是' if summary['full_development_scope'] else '否或尚无预测'}。", ""])
            if summary["wall_seconds"] is not None:
                lines.extend([f"已记录运行时间：{summary['wall_seconds'] / 60:.2f} 分钟。", ""])
            if summary["figure"]:
                lines.extend([f"![训练与开发曲线](../analysis/figures/{summary['figure']})", ""])
            lines.extend(["| 子组 | 图数 | 真/假 | Accuracy | BCE | AUC | 真实召回 | AI召回 |",
                          "|---|---:|---:|---:|---:|---:|---:|---:|"])
            for name, values in summary["subgroups"]:
                counts = str(values["images"]) if values else "0"
                classes = f"{values['real_images']}/{values['fake_images']}" if values else "0/0"
                lines.append("| " + " | ".join([name, counts, classes, *metric_cells(values)]) + " |")
            lines.extend(["", "单类子组的AUC及不存在类别的召回记为“—”。小图／128×128子组具有类别与来源混杂，只作误差诊断，不是未见生成器验证。", ""])
            if summary["prediction_sha256"]:
                lines.extend([f"预测快照SHA256：`{summary['prediction_sha256']}`", ""])
            for warning in summary["warnings"]:
                lines.extend([f"核对事项：{warning}", ""])
    if health_runs:
        lines.extend(["## 健康检查运行", "", "这些运行只检查训练链路，使用子集或极短预算，不参与正式模型排名。", "",
                      "| Run | 模型 | 状态 | 开发图数 |",
                      "|---|---|---|---:|"])
        for summary in health_runs:
            count = summary["prediction_metrics"]["images"] if summary["prediction_metrics"] else 0
            lines.append(f"| {summary['run_id']} | {summary['model']} | {summary['state']} | {count} |")
        lines.append("")
    lines.extend(["## 解读边界", "",
                  "- 本摘要不读取最终审查预测，不选择模型、不修改checkpoint或训练配置。",
                  "- training accuracy来自随机训练视图，dev accuracy来自固定评估视图，二者并非完全同条件。",
                  "- 已完成单种子运行仍属于provisional；正式胜出判断需要配方一致的种子复核和预定审查。",
                  "- 原始训练数据的真实JPEG／生成PNG混杂仍存在，高分不能单独证明模型识别了普遍生成机制。", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    arguments = parser.parse_args()
    root = arguments.project.resolve()
    train_metadata = read_split(root / "splits" / "train.csv", "train")
    dev_metadata = read_split(root / "splits" / "dev.csv", "dev")
    if set(train_metadata) & set(dev_metadata):
        raise ValueError("Train/development overlap")
    run_root = root / "runs"
    figure_root = root / "analysis" / "figures"
    summaries = []
    if run_root.exists():
        for directory in sorted(run_root.iterdir()):
            if directory.is_dir() and any((directory / name).exists() for name in ["metrics.jsonl", "result.json", "predictions_dev.csv", "status.json"]):
                summaries.append(summarize_run(directory, dev_metadata, figure_root))
    output = root / "research" / "results_summary.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".md.tmp")
    temporary.write_text(build_markdown(summaries, train_metadata, dev_metadata), encoding="utf-8")
    os.replace(temporary, output)
    print(json.dumps({"summary": str(output), "runs": len(summaries),
                      "formal_runs": sum(not item["health"] for item in summaries),
                      "figures": sum(bool(item["figure"]) for item in summaries),
                      "warnings": {item["run_id"]: item["warnings"] for item in summaries if item["warnings"]}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

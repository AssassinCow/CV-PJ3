import csv
from collections import Counter
from datetime import datetime
import hashlib
import io
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (17, 29, 43)
ARMS = {"C0": "B01_npr_base_s{}", "C1": "B01_npr_base_random_s{}", "C2": "B01_npr_base_matched_s{}"}
EVIDENCE = {}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_bytes(relative):
    payload = (ROOT / relative).read_bytes()
    EVIDENCE[str(relative)] = hashlib.sha256(payload).hexdigest()
    return payload


def read_json(relative):
    return json.loads(read_bytes(relative).decode("utf-8-sig"))


def read_csv(relative):
    return list(csv.DictReader(io.StringIO(read_bytes(relative).decode("utf-8-sig"))))


def read_records(relative, strict=True):
    records = []
    for line in read_bytes(relative).decode("utf-8-sig", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            require(not strict, f"Invalid JSON line: {relative}")
            continue
        if isinstance(record, dict):
            records.append(record)
    return records


def confusion(labels, predictions):
    return [[int(np.sum((labels == actual) & (predictions == predicted))) for predicted in (0, 1)] for actual in (0, 1)]


def metrics(labels, logits):
    predictions = logits >= 0
    matrix = confusion(labels, predictions)
    correct = matrix[0][0] + matrix[1][1]
    return {"accuracy": correct / len(labels), "bce": float(np.mean(np.logaddexp(0, logits) - labels * logits)),
            "auc": float(roc_auc_score(labels, logits)), "real_recall": matrix[0][0] / int(np.sum(labels == 0)),
            "fake_recall": matrix[1][1] / int(np.sum(labels == 1)), "images": len(labels),
            "correct": correct, "errors": len(labels) - correct, "confusion_real_ai": matrix}


def check_metrics(actual, expected, context):
    for name in ("accuracy", "bce", "auc", "real_recall", "fake_recall"):
        require(math.isclose(actual[name], expected[name], rel_tol=1e-8, abs_tol=1e-8), f"Metric mismatch {context}: {name}")
    require(actual["images"] == expected["images"], f"Image denominator mismatch: {context}")


def describe(values):
    values = np.asarray(values, dtype=np.float64)
    return {"count": len(values), "min": float(values.min()), "mean": float(values.mean()),
            "median": float(np.median(values)), "max": float(values.max()), "sample_std": float(values.std(ddof=1)),
            "p025": float(np.quantile(values, 0.025)), "p975": float(np.quantile(values, 0.975))}


def expected_views(row):
    width, height = int(row["width"]), int(row["height"])
    if min(width, height) < 128:
        scale = 128 / min(width, height)
        width, height = max(128, math.ceil(width * scale)), max(128, math.ceil(height * scale))
    remaining_x, remaining_y = width - 128, height - 128
    return len({(remaining_x // 2, remaining_y // 2), (0, 0), (remaining_x, 0), (0, remaining_y), (remaining_x, remaining_y)})


def review_run(run_id, arm, seed, train, dev, source_hashes, split_hash, permutations):
    base = Path("runs") / run_id
    config = read_json(base / "config.json")
    environment = read_json(base / "environment.json")
    result = read_json(base / "result.json")
    records = read_records(base / "metrics.jsonl")
    predictions = read_csv(base / "predictions_dev.csv")
    require(result["state"] == "completed" and config["epochs"] == result["epochs"] == 150, f"Incomplete {run_id}")
    require(config["seed"] == seed and config["model"] == "npr", f"Unexpected run recipe: {run_id}")
    require(config["pairing"] == {"C0": "none", "C1": "random", "C2": "matched"}[arm], f"Wrong pairing: {run_id}")
    require(config["input_mode"] == "native" and config["input_size"] == 128 and config["eval_crops"] == 5,
            f"Unexpected input recipe: {run_id}")
    require(config["jpeg_probability"] == 0 and not any(config.get(key) for key in ("debug_train_per_class", "debug_dev_per_class")),
            f"Unexpected subset or JPEG recipe: {run_id}")
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    require(result["config_sha256"] == environment["config_sha256"] == config_hash, f"Config identity mismatch: {run_id}")
    require(result["source_hashes"] == environment["source_hashes"] == source_hashes, f"Source identity mismatch: {run_id}")
    require(result["split_sha256"] == environment["split_sha256"] == split_hash, f"Split identity mismatch: {run_id}")
    require(environment["pretrained_weights"] is None and environment["train_images"] == len(train) == 5600
            and environment["dev_images"] == len(dev) == 1200, f"Wrong data/pretraining declaration: {run_id}")
    require(environment["epoch_exposures"] == 5600 and environment["class_imbalance_omissions_per_epoch"] == 0,
            f"Training sample omissions: {run_id}")
    require([record["epoch"] for record in records] == list(range(1, 151)), f"Epoch sequence mismatch: {run_id}")
    require(all(record["train_images"] == 5600 and record["dev"]["images"] == 1200 for record in records), f"Epoch sample scope mismatch: {run_id}")
    best = max(records, key=lambda record: (record["dev"]["accuracy"], -record["dev"]["bce"]))
    require(result["best"]["epoch"] == best["epoch"], f"Best selection violation: {run_id}")
    check_metrics(result["best"], best["dev"], run_id)
    indexed = {row["image_id"]: row for row in predictions}
    require(len(indexed) == len(predictions) == len(dev) and set(indexed) == set(dev), f"Wrong prediction identifiers: {run_id}")
    ordered = sorted(dev)
    for image_id in ordered:
        prediction, row = indexed[image_id], dev[image_id]
        require(prediction["group_id"] == row["group_id"] and int(prediction["label"]) == int(row["label"]), f"Label/group mismatch: {run_id}/{image_id}")
        require(int(prediction["prediction"]) == int(float(prediction["logit"]) >= 0), f"Wrong threshold: {run_id}/{image_id}")
        require(int(prediction["view_count"]) == expected_views(row), f"Wrong crop count: {run_id}/{image_id}")
    labels = np.asarray([int(dev[image_id]["label"]) for image_id in ordered])
    logits = np.asarray([float(indexed[image_id]["logit"]) for image_id in ordered])
    require(np.isfinite(logits).all(), f"Nonfinite predictions: {run_id}")
    recalculated = metrics(labels, logits)
    check_metrics(recalculated, result["best"], run_id)
    tail = records[-20:]
    tail_accuracy = [record["dev"]["accuracy"] for record in tail]
    shuffled_accuracy = np.mean(permutations == (logits >= 0)[None, :], axis=1)
    last = records[-1]["dev"]
    last_confusion = [[round(600 * last["real_recall"]), 600 - round(600 * last["real_recall"])],
                      [600 - round(600 * last["fake_recall"]), round(600 * last["fake_recall"])]]
    last_correct = last_confusion[0][0] + last_confusion[1][1]
    require(math.isclose(last_correct / 1200, last["accuracy"], abs_tol=1e-10), f"Last recall/accuracy mismatch: {run_id}")
    return {"run_id": run_id, "arm": arm, "seed": seed, "best_epoch": best["epoch"], "best": recalculated,
            "last": {**last, "correct": last_correct, "errors": 1200 - last_correct,
                     "confusion_from_class_recalls": last_confusion, "per_image_last_predictions_available": False},
            "last20_accuracy": describe(tail_accuracy), "last20_bce": describe([record["dev"]["bce"] for record in tail]),
            "last20_at_least99_percent": sum(value >= 0.99 for value in tail_accuracy),
            "epochs_tied_best_accuracy": sum(record["dev"]["accuracy"] == recalculated["accuracy"] for record in records),
            "best_minus_last_percentage_points": 100 * (recalculated["accuracy"] - last["accuracy"]),
            "last20_error_count_distribution": dict(sorted(Counter(1200 - round(1200 * value) for value in tail_accuracy).items())),
            "label_permutation_control": {"seed": 20261121, "replicates": 1000, "accuracy": describe(shuffled_accuracy),
                                          "replicates_at_least_observed": int(np.sum(shuffled_accuracy >= recalculated["accuracy"])),
                                          "scope": "fixed saved predictions versus shuffled development labels; no retraining, not a leakage exclusion test"},
            "initial_weights_sha256": environment["initial_weights_sha256"],
            "sample_order_sequence_sha256": hashlib.sha256("\n".join(record["sample_order_sha256"] for record in records).encode()).hexdigest(),
            "predictions_sha256": EVIDENCE[str(base / "predictions_dev.csv")],
            "error_image_ids": [image_id for index, image_id in enumerate(ordered) if (logits[index] >= 0) != labels[index]]}


def inventory():
    entries = []
    for directory in sorted((ROOT / "runs").iterdir()):
        if not directory.is_dir() or not (directory / "config.json").is_file():
            continue
        base = directory.relative_to(ROOT)
        config = read_json(base / "config.json")
        result = read_json(base / "result.json") if (directory / "result.json").exists() else {}
        state = read_json(base / "status.json") if (directory / "status.json").exists() else {}
        error = read_json(base / "error.json") if (directory / "error.json").exists() else None
        records = read_records(base / "metrics.jsonl") if (directory / "metrics.jsonl").exists() else []
        console = read_records(base / "console.log", strict=False) if (directory / "console.log").exists() else []
        completed_events = {(item["epoch"], item["timestamp"]): item for item in [*records, *console]
                            if isinstance(item.get("dev"), dict) and "epoch" in item and "timestamp" in item}
        smoke = directory.name.startswith("health_") or bool(config.get("debug_train_per_class") or config.get("debug_dev_per_class"))
        completed = result.get("state") == "completed"
        entries.append({"run_id": directory.name, "kind": "smoke" if smoke else "formal", "completed": completed,
                        "state": "completed" if completed else state.get("state", "unknown"),
                        "historical_error_record": error is not None, "recovered_after_failure": completed and error is not None,
                        "error": error.get("error") if error else None, "durable_dev_evaluations": len(records),
                        "known_completed_dev_events_including_console": len(completed_events),
                        "full1200_dev_events": sum(item["dev"]["images"] == 1200 for item in completed_events.values()),
                        "subset_dev_events": sum(item["dev"]["images"] != 1200 for item in completed_events.values()),
                        "dev_sizes": sorted({item["dev"]["images"] for item in completed_events.values()})})
    counts = {}
    for kind in ("formal", "smoke"):
        selected = [entry for entry in entries if entry["kind"] == kind]
        counts[kind] = {"runs": len(selected), "completed": sum(entry["completed"] for entry in selected),
                        "currently_failed": sum(not entry["completed"] and entry["state"] in {"failed", "timeout"} for entry in selected),
                        "recovered_after_failure": sum(entry["recovered_after_failure"] for entry in selected),
                        "durable_dev_evaluations": sum(entry["durable_dev_evaluations"] for entry in selected),
                        "known_completed_dev_events": sum(entry["known_completed_dev_events_including_console"] for entry in selected)}
    return {"counts": counts, "runs": entries,
            "limitation": "Counts persisted training-epoch validation events, de-duplicating identical epoch/timestamp between metrics and console. Extra pressure/replay/BN diagnostics and evaluations lost before any log are excluded; this is a lower bound on all development use."}


def source_review():
    references = [
        ("src/train.py", "training_rows = read_split", "Training rows are selected with split=train; dev rows are separately selected on the next line."),
        ("src/train.py", "sampler = BalancedBatchSampler", "The training sampler receives only training_rows; each epoch log covers all5600, no omission."),
        ("src/train.py", "statistics_dataset = ImageDataset", "Pairing descriptor normalization is fitted only on training_rows, not dev."),
        ("src/train.py", "model.eval()", "Validation sets eval mode, then inference_mode; BatchNorm uses stored running statistics and does not update on dev."),
        ("src/train.py", "outputs.append(model(selected)", "Inference passes normalized RGB only. Labels, file names, dimensions and IDs are not model arguments."),
        ("src/train.py", "image_logits.index_add_", "View logits are summed by image owner then divided by count; metrics use one logit per image."),
        ("src/train.py", "logits = model((images - mean)", "Training forward also receives RGB only; labels feed BCE and normal supervised pairing loss."),
        ("src/train.py", "scaler.scale(loss).backward()", "Backpropagation is inside the training-loader loop; validation is called after this loop."),
        ("src/train.py", "improved = (validation_metrics", "Every epoch is selected against the same dev set using Accuracy then BCE; repeated selection causes optimism."),
        ("src/train.py", "if resume:", "Weight loading is guarded by resume and targets the same run last.pt with config/split/source hash validation."),
        ("src/models/__init__.py", "return NPR()", "NPR is constructed from scratch; no pretrained load path in its constructor."),
        ("src/models/__init__.py", "return convnext_tiny(weights=None", "Generic backbone builder explicitly sets weights=None; fixed normalization constants are not weights."),
        ("src/models/npr.py", "residual = images - reconstructed", "NPR amplifies local interpolation residuals; JPEG and resampling history can remain visible in pixel inputs."),
        ("src/models/residual.py", "nn.BatchNorm2d(channels)", "BatchNorm uses default track_running_stats=True; no overridden eval behavior was found."),
        ("src/data.py", "if path.is_relative_to", ""),
    ]
    output = []
    for filename, needle, explanation in references[:-1]:
        lines = read_bytes(filename).decode("utf-8").splitlines()
        matches = [index + 1 for index, line in enumerate(lines) if needle in line]
        require(matches, f"Static anchor changed: {filename}/{needle}")
        output.append({"file": filename, "line": matches[0], "finding": explanation})
    return output


def build_report():
    train_rows, dev_rows = read_csv("splits/train.csv"), read_csv("splits/dev.csv")
    train, dev = ({row["image_id"]: row for row in rows} for rows in (train_rows, dev_rows))
    manifest = read_csv("splits/manifest.csv")
    labels = {row["image_id"]: row for row in read_csv("data/train_labels.csv")}
    require(train_rows == [row for row in manifest if row["split"] == "train"]
            and dev_rows == [row for row in manifest if row["split"] == "dev"], "Split CSV differs from frozen manifest")
    require(len(train) == len(train_rows) == 5600 and len(dev) == len(dev_rows) == 1200, "Wrong split sizes")
    intersections = {}
    for field in ("image_id", "group_id"):
        overlap = {row[field] for row in train_rows} & {row[field] for row in dev_rows}
        require(not overlap, f"Cross-split {field}")
        intersections[field] = len(overlap)
    paths = [{str((ROOT / "data" / row["image_path"]).resolve()).casefold() for row in rows} for rows in (train_rows, dev_rows)]
    require(len(paths[0]) == 5600 and len(paths[1]) == 1200 and not paths[0] & paths[1], "Cross-split or repeated resolved path")
    intersections["resolved_image_path"] = 0
    for row in [*train_rows, *dev_rows]:
        original = labels[row["image_id"]]
        require(row["label"] == original["label"] and row["image_path"] == original["image_path"], "Official label/path differs")
    cached = read_json("research/input_consistency_audit.json")
    require(cached["all_file_hashes_unchanged"] and cached["manifest_sha256"] == EVIDENCE["splits/manifest.csv"], "Input audit identity differs")
    files = {row["image_id"]: row for row in cached["file_checks"]}
    byte_overlap = {files[image_id]["sha256_after"] for image_id in train} & {files[image_id]["sha256_after"] for image_id in dev}
    require(not byte_overlap, "Known byte-duplicate crosses train/dev")
    intersections["cached_file_sha256"] = 0
    confounds = {}
    for split, rows in (("train", train_rows), ("dev", dev_rows)):
        target = np.asarray([int(row["label"]) for row in rows])
        format_prediction = np.asarray([int(files[row["image_id"]]["format"] == "PNG") for row in rows])
        square_prediction = np.asarray([int(row["width"]) == int(row["height"]) for row in rows])
        confounds[split] = {"images": len(rows), "class_counts": dict(Counter(target.tolist())),
                           "format_rule_accuracy": float(np.mean(target == format_prediction)),
                           "format_confusion": confusion(target, format_prediction),
                           "square_rule_accuracy": float(np.mean(target == square_prediction)),
                           "square_confusion": confusion(target, square_prediction)}
    source_hashes = {str(path.relative_to(ROOT)): hashlib.sha256(read_bytes(path.relative_to(ROOT))).hexdigest()
                     for path in sorted((ROOT / "src").rglob("*.py"))}
    random = np.random.default_rng(20261121)
    target = np.asarray([int(dev[image_id]["label"]) for image_id in sorted(dev)])
    permutations = np.stack([random.permutation(target) for _ in range(1000)])
    results = [review_run(template.format(seed), arm, seed, train, dev, source_hashes,
                          EVIDENCE["splits/manifest.csv"], permutations) for arm, template in ARMS.items() for seed in SEEDS]
    for seed in SEEDS:
        selected = [result for result in results if result["seed"] == seed]
        require(len({result["initial_weights_sha256"] for result in selected}) == 1, "Different initial weights across matched seed")
        require(len({result["sample_order_sequence_sha256"] for result in selected}) == 1, "Different sample order across matched seed")
    report = {"generated_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(), "passed_record_consistency": True,
              "scope": "Nine completed NPR C0/C1/C2 runs; CSV/JSON/source only; no images or checkpoint tensors opened; no torch import or GPU",
              "split_intersections": intersections, "cached_image_hash_evidence_time": cached["finished_at"],
              "class_source_confounds": confounds, "runs": results, "project_inventory": inventory(), "static_trace": source_review(),
              "warnings": ["19 runs/150 epoch scores are repeated development use, not independent confirmations.",
                           "Three seeds reuse the exact same 1200 dev images and source confounds; they assess optimization noise only.",
                           "Best/last or last20 comparisons do not debias the selected score; late high scores can coexist with source shortcuts.",
                           "Permuting labels against fixed predictions is only a metric-alignment sanity control, not random-label retraining or leakage exclusion.",
                           "Image hash cache is recent saved evidence, not a new image-byte scan; unresolved source/semantic duplicates remain possible.",
                           "No dev-gradient or dev-BN-update path found in inspected code; static source and logs cannot prove tensor provenance alone.",
                           "A same-source held-out audit can estimate same-source generalization but cannot remove the real-JPEG/fake-PNG confound."]}
    require(all(hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == digest for relative, digest in EVIDENCE.items()),
            "Evidence changed while auditing")
    report["evidence_sha256"] = dict(EVIDENCE)
    return report


def markdown(report):
    counts = report["project_inventory"]["counts"]
    lines = ["# NPR 高准确率独立记录审查", "", f"审查时间：{report['generated_at']}。", "",
             "结论：九个最佳开发分数可以从保存的1200张逐图预测独立重算，未发现标签错位、错误分母、重复裁块计数、显式dev反传或dev更新BN的路径。",
             "但这些数字衡量的是当前数据来源分布；真实图全JPEG、AI图全PNG的类别混杂仍存在。它们不是99%的跨来源AI检测能力，也不是比赛排行榜分数。", "",
             "本次只读取训练/开发CSV、运行记录、已有图像审计JSON和源码；不打开任何图像、不导入torch、不加载checkpoint、不训练或调用GPU。", "",
             "| 方法/seed | 最佳轮 | 正确/错误 | 混淆矩阵 [[真实→真实,真实→AI],[AI→真实,AI→AI]] | 最佳Acc | 最后轮Acc | 最后20轮Acc均值 [最小,最大] |",
             "|---|---:|---:|---|---:|---:|---:|"]
    for run in report["runs"]:
        tail = run["last20_accuracy"]
        lines.append(f"| {run['arm']}/{run['seed']} | {run['best_epoch']} | {run['best']['correct']}/{run['best']['errors']} | "
                     f"{run['best']['confusion_real_ai']} | {100*run['best']['accuracy']:.4f}% | {100*run['last']['accuracy']:.4f}% | "
                     f"{100*tail['mean']:.4f}% [{100*tail['min']:.4f}%,{100*tail['max']:.4f}%] |")
    lines.extend(["", "完整JSON保存最佳/最后轮混淆矩阵、最后20轮Accuracy/BCE的均值/中位数/样本SD/范围/分位数、错误数分布与错误ID。最后轮没有独立逐图CSV，其混淆矩阵由日志中的600+600类别召回率重建。", "",
                  f"当前共有{counts['formal']['runs']}个正式run，{counts['formal']['completed']}个已完成，累计保存"
                  f"{counts['formal']['durable_dev_evaluations']}次完整开发集逐epoch评估；metrics与console按epoch/timestamp去重后为"
                  f"{counts['formal']['known_completed_dev_events']}次已知完成事件。另有{counts['smoke']['runs']}个smoke，共"
                  f"{counts['smoke']['durable_dev_evaluations']}次32图开发评估。正式run中当前失败{counts['formal']['currently_failed']}个，"
                  f"恢复后完成且保留历史error的{counts['formal']['recovered_after_failure']}个。", "",
                  "上述累计次数只统计训练epoch的已保存事件，不包含额外重推理、JPEG/缩放压力、BN诊断及未落日志的失败评估，因此是全部开发使用次数的下界。",
                  "训练每轮按相同dev的Accuracy优先/BCE打破平局选最佳，并在多个架构/增强/损失run之间继续选择，存在多层开发集选择偏差。三种子仍是同一1200张dev，不是三个独立泛化数据集。", "",
                  "| 固定预测的标签置乱控制 | 1000次Acc均值 | 样本SD | 2.5%–97.5%区间 | 最大值 | 达到真实最佳分数次数 |",
                  "|---|---:|---:|---:|---:|---:|"])
    for run in report["runs"]:
        control = run["label_permutation_control"]
        values = control["accuracy"]
        lines.append(f"| {run['arm']}/{run['seed']} | {100*values['mean']:.4f}% | {100*values['sample_std']:.4f}pp | "
                     f"[{100*values['p025']:.4f}%,{100*values['p975']:.4f}%] | {100*values['max']:.4f}% | {control['replicates_at_least_observed']} |")
    lines.extend(["", "置乱使用固定保存预测，打乱1200标签1000次，保持600/600平衡与统一随机种子20261121；没有重新训练。",
                  "它确认计分依赖图像与标签的对应关系，而非无论标签如何都输出99%的统计程序；即便模型真的存在泄漏，这种事后置乱也可能降到50%，因此不能用它排除泄漏。", "",
                  "源码追踪：", ""])
    for item in report["static_trace"]:
        lines.append(f"- `{item['file']}:{item['line']}`：{item['finding']}")
    lines.extend(["", "已核对train/dev图像ID、解析后的路径、group和近期缓存字节哈希均无交集；标签与比赛train_labels一致；所有预测裁块数由尺寸独立重建吻合。",
                  "但所有8000图各自一个group只是近重复筛查未合并的结果，不是来源独立证明；重裁剪/相邻照片/同模板等相关性仍可能漏检。", "",
                  f"来源混杂规则：PNG判AI/JPEG判真实在train为{100*report['class_source_confounds']['train']['format_rule_accuracy']:.2f}%、dev为"
                  f"{100*report['class_source_confounds']['dev']['format_rule_accuracy']:.2f}%；正方形判AI规则dev为"
                  f"{100*report['class_source_confounds']['dev']['square_rule_accuracy']:.2f}%。这些是数据偏差诊断，不是NPR实际机制的因果证明。",
                  "NPR虽不读格式/文件名，JPEG及重采样痕迹仍保留在RGB邻域统计中；固定尺寸裁块无法消除此来源混杂。",
                  "原图末期也保持高分只能说明高分不是单轮尖峰，不能证明其识别了跨来源生成机制。封存同来源audit同样继承这些混杂，应区别同分布可信度和跨来源泛化可信度。", "",
                  "没有发现应立即作废九个已保存开发分数的计分/标签/直接训练泄漏证据；现阶段应保留“同来源、反复选模后的开发准确率”标注，不使用99%宣传泛化能力。",
                  "完整证据和可复算统计：`research/credibility_record_review.json`；复现入口：`scripts/credibility_record_review.py`。输出已存在时拒绝覆盖。", ""])
    return "\n".join(lines)


def main():
    destinations = (ROOT / "research/credibility_record_review.json", ROOT / "research/credibility_record_review.md")
    require(not any(path.exists() for path in destinations), "Preserve existing review outputs")
    report = build_report()
    for path, text in zip(destinations, (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", markdown(report))):
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
    print(json.dumps({"passed_record_consistency": True, "runs_reviewed": len(report["runs"]),
                      "project_counts": report["project_inventory"]["counts"],
                      "output": [str(path) for path in destinations]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

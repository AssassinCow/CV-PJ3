import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import uuid

import numpy as np
import torch

import debias_v5
import debias_v6 as core
from baseline_v4_engine import setup
from canonical95 import run_lock
from debias_v6_data import CHAINS, RESTORE, Training, collate, decode, evaluation_items, prepare_cache, read_rows, require, split_rows
from debias_v6_engine import audit_predictions, audit_run, evaluate, forward_pairs, load_run
from src import train as legacy
from src.data import file_sha256


ROOT, STATE = core.ROOT, core.STATE


def event(value):
    core.old.legacy_v3.append_json(STATE / "queue/events.jsonl", {"time": core.now(), **value})


def decision(name, payload):
    path = STATE / name
    if path.exists():
        stored = core.load_json(path)
        require(stored["dependencies"] == core.dependencies(), f"Decision source identity differs: {name}")
        require(all(stored[key] == value for key, value in payload.items()), f"Decision differs: {name}")
        return stored
    value = {"time": core.now(), "dependencies": core.dependencies(), **payload}
    core.immutable_json(path, value)
    return value


def child(arguments, name):
    path = STATE / "queue" / f"{name}_{uuid.uuid4().hex[:8]}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        process = subprocess.Popen([sys.executable, str(ROOT / "scripts/debias_v6.py"), *arguments], cwd=ROOT,
                                   stdout=stream, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1"})
        started = time.monotonic()
        last_monitor = -1200.
        first_block, first_validation = False, False
        event({"event": "start", "task": name, "pid": process.pid, "log": str(path.relative_to(ROOT))})
        print(json.dumps({"event": "start", "task": name, "pid": process.pid}), flush=True)
        while process.poll() is None:
            elapsed = time.monotonic() - started
            status = {"state": "running", "task": name, "pid": process.pid, "queue_pid": os.getpid(),
                      "time": core.now(), "elapsed_seconds": elapsed, "log": str(path.relative_to(ROOT))}
            directory = ROOT / "runs" / name
            if (directory / "status.json").exists():
                status["training"] = core.load_json(directory / "status.json")
            core.atomic_json(STATE / "queue/status.json", status)
            core.atomic_json(STATE / "handoff.json", {**status, "pending_jobs": [name], "next": "reuse this queue; do not duplicate GPU jobs",
                             "incumbent": "historical Kaggle0.611, no v6 score yet", "seed": 17, "full_run_limit": 6})
            if name.startswith("V6_") and (directory / "metrics.jsonl").exists() and not first_validation:
                records = [json.loads(line) for line in (directory / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
                if records and not first_block:
                    record = records[0]
                    require(record["train_images"] == record["unique_images"] == 5600 and record["train_views"] == 11200, "First block exposure differs")
                    require(record["treatment_counts_each_class"][0] == record["treatment_counts_each_class"][1], "First block class quota differs")
                    first_block = True
                    event({"event": "first_block_verified", "task": name, "step": record["step"], "view_sizes": record["view_sizes"]})
                selected = next((row for row in records if row["metrics"] is not None), None)
                if selected:
                    predictions = audit_predictions(directory / "checkpoints" / f"step_{selected['step']:06d}.csv", selected["metrics"])
                    require(len(predictions) == 1824, "First validation coverage differs")
                    first_validation = True
                    event({"event": "first_validation_verified", "task": name, "step": selected["step"], "selection": selected["selection"]})
            if elapsed - last_monitor >= 1200:
                telemetry = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
                event({"event": "monitor", **status, "GPU": telemetry.stdout.strip()})
                last_monitor = elapsed
            if elapsed > 43200:
                import psutil
                parent = psutil.Process(process.pid)
                descendants = parent.children(recursive=True)
                for descendant in descendants:
                    descendant.terminate()
                parent.terminate()
                raise RuntimeError(f"12hour stuck guard: {name}")
            time.sleep(5 if not first_validation and name.startswith("V6_") else 20)
    require(process.returncode == 0, f"Child failed: {name}; {path}")
    event({"event": "completed", "task": name, "seconds": time.monotonic() - started})


def ensure_train(recipe, entry="raw", augmentation=None):
    config = core.config_for(recipe, entry, augmentation)
    directory = ROOT / "runs" / config["run_id"]
    if not (directory / "result.json").exists():
        arguments = ["train", "--recipe", recipe, "--entry", config["entry"], "--augmentation", config["augmentation"]]
        if (directory / "config.json").exists():
            require((directory / "last.pt").exists(), "Partial run without checkpoint")
            arguments.append("--resume")
        child(arguments, config["run_id"])
    require(core.load_json(directory / "config.json") == config, "Cached candidate identity differs")
    audit_run(config["run_id"])
    return core.load_json(directory / "result.json")


def reference_model(run_id, checkpoint):
    if run_id.startswith("V4_"):
        model = core.old.legacy_v3.build(checkpoint["config"]).cuda()
    else:
        model = debias_v5.build(checkpoint["config"]).cuda()
    model.load_state_dict(checkpoint["model"])
    return model


def references():
    target = STATE / "references"
    results = []
    for run_id, entry in (("V4_main_N0_s17", "legacy_A"), ("V5_main_R1_s17", "legacy_B")):
        selection_path = target / run_id / "selection.json"
        if selection_path.exists():
            result = core.load_json(selection_path)
            require(result["dependencies"] == core.dependencies(), "Reference dependencies differ")
            results.append(result)
            continue
        cache = prepare_cache(entry, evaluation_items(), "references")
        choices = []
        with run_lock(ROOT / "research/gpu_operation"):
            setup(17)
            model = None
            for step in range(875, 26251, 875):
                original = ROOT / "runs" / run_id / "checkpoints" / f"step_{step:06d}.pt"
                saved_path = target / run_id / f"step_{step:06d}.json"
                if saved_path.exists():
                    record = core.load_json(saved_path)
                    require(record["checkpoint_sha256"] == file_sha256(original) and record["dependencies"] == core.dependencies(), "Cached reference changed")
                    audit_predictions(saved_path.with_suffix(".csv"), record["metrics"])
                    choices.append(record)
                    continue
                checkpoint = torch.load(original, map_location="cpu", weights_only=False)
                if model is None:
                    model = reference_model(run_id, checkpoint)
                else:
                    model.load_state_dict(checkpoint["model"])
                metrics, predictions = evaluate(model, cache)
                previous = {row["image_id"]: float(row["logit"]) for row in read_rows(original.with_suffix(".csv")) if row["condition"] == "identity"}
                require(all(abs(row["logit"] - previous[row["image_id"]]) < 1e-5 for row in predictions if row["condition"] == "identity"), "Old identity output not reproduced")
                core.write_csv(saved_path.with_suffix(".csv"), predictions)
                audit_predictions(saved_path.with_suffix(".csv"), metrics)
                record = {"step": step, "selection": core.summary(metrics), "metrics": metrics,
                          "checkpoint_sha256": file_sha256(original), "dependencies": core.dependencies()}
                core.atomic_json(saved_path, record)
                choices.append(record)
                print(json.dumps({"reference": run_id, "step": step, "selection": record["selection"]}), flush=True)
                del checkpoint
            del model
            torch.cuda.empty_cache()
        winner = max(choices, key=core.rank)
        result = {**winner, "run_id": run_id, "entry": entry, "candidates": choices, "old_selection_preserved": True}
        core.immutable_json(selection_path, result)
        results.append(result)
    core.atomic_json(target / "summary.json", results)


def confidence_diagnostic(result):
    path = STATE / "confidence_diagnostic.json"
    if path.exists():
        receipt = core.load_json(path)
        require(receipt["checkpoint_sha256"] == result["checkpoint_sha256"] and receipt["dependencies"] == core.dependencies(), "Confidence diagnostic changed")
        return receipt
    rows = read_rows(STATE / "splits/fit_diagnostic.csv")
    config = core.load_json(ROOT / "runs" / result["run_id"] / "config.json")
    slots = [slot for slot in (RESTORE if config["augmentation"] == "restore" else CHAINS) if slot != "identity"]
    items = []
    for label in (0, 1):
        for position, row in enumerate([item for item in rows if int(item["label"]) == label]):
            items.append((row, slots[position % len(slots)]))
    dataset = Training([row for row, treatment in items], config)
    predictions = []
    with run_lock(ROOT / "research/gpu_operation"):
        setup(17)
        model, config, selected = load_run(result["run_id"])
        model.eval()
        initial = legacy.state_hash(model)
        with torch.inference_mode():
            for start in range(0, len(items), 8):
                values = [dataset[(index, 0, 0, items[index][1])] for index in range(start, min(start + 8, len(items)))]
                logits, labels = forward_pairs(model, collate(values))
                probabilities = logits.sigmoid()
                correct_probability = torch.where(labels[:, None].bool(), probabilities, 1 - probabilities)
                correct = (logits >= 0) == labels[:, None].bool()
                for offset in range(len(values)):
                    predictions.append({"image_id": values[offset]["image_id"], "label": values[offset]["label"],
                                        "treatment": items[start + offset][1], "weak_correct": bool(correct[offset, 0]),
                                        "strong_correct": bool(correct[offset, 1]), "weak_correct_probability": float(correct_probability[offset, 0]),
                                        "strong_correct_probability": float(correct_probability[offset, 1])})
        require(legacy.state_hash(model) == initial, "Fit diagnostic updated model")
        del model
        torch.cuda.empty_cache()
    both = [row for row in predictions if row["weak_correct"] and row["strong_correct"]]
    dropped = [row for row in both if row["weak_correct_probability"] - row["strong_correct_probability"] >= .10]
    fraction = len(dropped) / len(both) if both else None
    core.write_csv(STATE / "confidence_diagnostic.csv", predictions)
    receipt = {"time": core.now(), "checkpoint_sha256": result["checkpoint_sha256"], "run_id": result["run_id"],
               "images": len(predictions), "both_correct": len(both), "dropped_at_least_point10": len(dropped),
               "fraction": fraction, "trigger": fraction is not None and fraction >= .25,
               "fit_only": True, "dependencies": core.dependencies(), "source_sha256": file_sha256(STATE / "splits/fit_diagnostic.csv")}
    core.immutable_json(path, receipt)
    return receipt


def run():
    for name in ("selfcheck", "health"):
        receipt = core.load_json(STATE / "checks" / f"{name}.json")
        require(receipt["passed"] and receipt["dependencies"] == core.dependencies(), f"Stale {name}")
    with run_lock(STATE / "queue"):
        try:
            reference_path = STATE / "references/summary.json"
            if not reference_path.exists():
                child(["references"], "old_reference_replay")
            baseline = ensure_train("C0")
            encoded = ensure_train("C1")
            parent = encoded if core.improves(encoded, baseline) else baseline
            entry = core.load_json(ROOT / "runs" / parent["run_id"] / "config.json")["entry"]
            decision("entry_decision.json", {"run_id": parent["run_id"], "entry": entry, "C1_promoted": parent is encoded,
                                           "C0_selection": baseline["selection"], "C1_selection": encoded["selection"]})
            restore = ensure_train("C2", entry)
            chains = ensure_train("C3", entry)
            options = [result for result in (restore, chains) if core.improves(result, parent)]
            augmentation_parent = max(options, key=core.rank) if options else parent
            config = core.load_json(ROOT / "runs" / augmentation_parent["run_id"] / "config.json")
            decision("augmentation_decision.json", {"run_id": augmentation_parent["run_id"], "entry": entry,
                                                   "augmentation": config["augmentation"], "additional_training_allowed": bool(options)})
            finalists = [augmentation_parent]
            if options:
                standard = ensure_train("S0", entry, config["augmentation"])
                if core.improves(standard, augmentation_parent):
                    finalists.append(standard)
                    decision("conditional_decision.json", {"S0_promoted": True, "S1_started": False, "reason": "standard JS met promotion rule"})
                else:
                    diagnostic = confidence_diagnostic(standard)
                    decision("conditional_decision.json", {"S0_promoted": False, "S1_started": diagnostic["trigger"], "diagnostic_fraction": diagnostic["fraction"]})
                    if diagnostic["trigger"]:
                        tolerant = ensure_train("S1", entry, config["augmentation"])
                        if core.improves(tolerant, augmentation_parent):
                            finalists.append(tolerant)
            else:
                decision("conditional_decision.json", {"S0_promoted": False, "S1_started": False, "reason": "neither augmentation met promotion rule"})
            chosen = max(finalists, key=core.rank)
            decision("final_decision.json", {"run_id": chosen["run_id"], "selected_step": chosen["selected_step"],
                                           "checkpoint_sha256": chosen["checkpoint_sha256"], "selection": chosen["selection"]})
            finalize()
            report()
            core.atomic_json(STATE / "queue/status.json", {"state": "completed", "time": core.now(), "final_run": chosen["run_id"]})
            core.atomic_json(STATE / "handoff.json", {"state": "completed", "time": core.now(), "pending_jobs": [],
                             "final_run": chosen["run_id"], "report": "research/debias_v6/结果报告.md", "next": "manual single scored upload only if submission receipt exists; no metric claim before external score"})
            event({"event": "finished", "run_id": chosen["run_id"]})
        except BaseException as error:
            core.atomic_json(STATE / "queue/status.json", {"state": "failed", "time": core.now(), "error": repr(error), "traceback": traceback.format_exc()})
            event({"event": "failed", "error": repr(error)})
            raise


def subgroup_metrics(rows):
    from sklearn.metrics import roc_auc_score
    if not rows:
        return {"n_real": 0, "n_AI": 0, "accuracy": None, "BAcc": None, "AUC": None, "real_recall": None, "AI_recall": None, "BCE": None}
    labels = np.asarray([int(row["label"]) for row in rows])
    logits = np.asarray([float(row["logit"]) for row in rows])
    correct = (logits >= 0) == labels
    counts = [int((labels == label).sum()) for label in (0, 1)]
    recalls = [float(correct[labels == label].mean()) if counts[label] else None for label in (0, 1)]
    return {"n_real": counts[0], "n_AI": counts[1], "accuracy": float(correct.mean()),
            "BAcc": sum(recalls) / 2 if all(counts) else None,
            "AUC": float(roc_auc_score(labels, logits)) if all(counts) else None,
            "real_recall": recalls[0], "AI_recall": recalls[1], "BCE": float((np.logaddexp(0, logits) - labels * logits).mean())}


def export_breakdowns(results):
    content = {row["image_id"]: row["category"] for row in read_rows(ROOT / "research/debias_v5/content/annotations.csv")}
    manifest = {row["image_id"]: row for row in read_rows(STATE / "splits/main.csv")}
    groups, effects = [], []
    for result in results:
        path = ROOT / "runs" / result["run_id"] / "checkpoints" / f"step_{result['selected_step']:06d}.csv"
        rows = read_rows(path)
        identities = {row["image_id"]: row for row in rows if row["condition"] == "identity"}
        for condition in core.SELECTION:
            selected = [row for row in rows if row["condition"] == condition]
            for category in sorted(set(content.values())):
                subset = [row for row in selected if content.get(row["image_id"]) == category]
                if subset:
                    measured = subgroup_metrics(subset)
                    groups.append({"run_id": result["run_id"], "condition": condition, "group_type": "content", "group": category,
                                   **measured, "descriptive_only": min(measured["n_real"], measured["n_AI"]) < 20})
            for side in (128, 256, 512, 1024):
                subset = [row for row in selected if int(row["label"]) == 1 and int(manifest[row["image_id"]]["width"]) == side]
                if subset:
                    groups.append({"run_id": result["run_id"], "condition": condition, "group_type": "AI_export_width", "group": str(side),
                                   **subgroup_metrics(subset), "descriptive_only": True})
            stable = [row for row in selected if row["supplemented"] == "False" and identities[row["image_id"]]["supplemented"] == "False"]
            groups.append({"run_id": result["run_id"], "condition": condition, "group_type": "paired_no_supplement", "group": "after",
                           **subgroup_metrics(stable), "descriptive_only": True})
            groups.append({"run_id": result["run_id"], "condition": condition, "group_type": "paired_no_supplement", "group": "before_same_images",
                           **subgroup_metrics([identities[row["image_id"]] for row in stable]), "descriptive_only": True})
            if condition != "identity":
                shifts = []
                for label in (0, 1):
                    subset = [row for row in selected if int(row["label"]) == label]
                    differences = [float(np.exp(-np.logaddexp(0, -float(row["logit"])))) - float(np.exp(-np.logaddexp(0, -float(identities[row["image_id"]]["logit"])))) for row in subset]
                    shifts.append(float(np.mean(differences)))
                effects.append({"run_id": result["run_id"], "condition": condition, "real_probability_shift_pp": 100 * shifts[0],
                                "AI_probability_shift_pp": 100 * shifts[1], "common_shift_pp": 50 * sum(shifts), "separation_change_pp": 100 * (shifts[1] - shifts[0])})
    if groups:
        core.write_csv(STATE / "content_size_and_interpolation_results.csv", groups)
        core.write_csv(STATE / "processing_responses.csv", effects)


def report():
    results = []
    for path in sorted((ROOT / "runs").glob("V6_*/result.json")):
        config = core.load_json(path.parent / "config.json")
        if config["diagnostic"]:
            continue
        result = core.load_json(path)
        results.append(result)
    require(len(results) <= 6, "Formal run budget exceeded")
    ledger = [{"run_id": result["run_id"], "step": result["selected_step"], **result["selection"],
               "minutes": result["wall_seconds"] / 60, "checkpoint_sha256": result["checkpoint_sha256"]} for result in results]
    if ledger:
        core.write_csv(STATE / "attempt_ledger.csv", ledger)
    lines = ["# PJ3 v6单种子实验结果", "", "所有正式实验只用seed17；M为四条件开发指标，不是比赛准确率。旧select/confirm及测试分布历史已观察。", "",
             "| 运行 | 选中步 | M | 最差类别召回 | 原图Acc | 分钟 |", "|---|---:|---:|---:|---:|---:|"]
    for row in ledger:
        lines.append(f"| {row['run_id']} | {row['step']} | {100*row['M']:.3f}% | {100*row['worst_class_recall']:.3f}% | {100*row['identity_accuracy']:.3f}% | {row['minutes']:.2f} |")
    lines.extend(["", "## 因素判定", ""])
    by_recipe = {core.load_json(ROOT / "runs" / result["run_id"] / "config.json")["recipe"]: result for result in results}
    if all(name in by_recipe for name in ("C0", "C1")):
        lines.append(f"- 固定Q75：{'保留' if core.improves(by_recipe['C1'], by_recipe['C0']) else '不晋级，保留原始入口'}；差值包含各自按同一规则选点，原图/各处理代价见CSV。")
    if (STATE / "entry_decision.json").exists():
        parent = next(result for result in results if result["run_id"] == core.load_json(STATE / "entry_decision.json")["run_id"])
        for recipe in ("C2", "C3"):
            if recipe in by_recipe:
                candidate = by_recipe[recipe]
                lines.append(f"- {recipe}：{'保留候选' if core.improves(candidate, parent) else '未达到预注册相对提升'}；M变化{100*(candidate['selection']['M']-parent['selection']['M']):+.3f}点，最差召回变化{100*(candidate['selection']['worst_class_recall']-parent['selection']['worst_class_recall']):+.3f}点。")
    for name in ("augmentation_decision.json", "conditional_decision.json", "final_decision.json"):
        if (STATE / name).exists():
            value = core.load_json(STATE / name)
            lines.append(f"- {name}：{json.dumps({key: item for key,item in value.items() if key not in ('dependencies','time')}, ensure_ascii=False)}")
    if (STATE / "finalization.json").exists():
        final = core.load_json(STATE / "finalization.json")
        lines.extend(["", "## 冻结后结果", "", f"最终单模型：{final['run_id']}；新模型M是否超过最强旧参考：{final['improved_old_reference']}。",
                      f"探索性CSV：{final.get('submission', '未生成：开发M未改善旧参考')}。没有自动上传，没有新比赛分数。",
                      "边界、历史confirm及无插值相位诊断保存在final_evaluation/；不据它们回调模型、阈值或处理质量。"])
    lines.extend(["", "## 完整性与限制", "", "所有模型从零训练，固定0.5阈值；没有多种子、五折、外部权重、测试拟合或全8000重训。",
                  "逐图CSV独立重算；最终选中/末步权重独立重放。分层不足两类时AUC/BAcc留空，主题小样本仅描述。",
                  "C3同时改变尺度与压缩处理链，只归因于这一整体策略。S1门控也改变有效正则强度，不能凭单组收益宣称首创或机制唯一。",
                  f"完整训练计时合计{sum(row['minutes'] for row in ledger):.2f}分钟；不包含健康检查、缓存、旧权重重评、核验和推理，不能当作全部研究成本。",
                  "只有一次实际比赛Accuracy超过0.611才称比赛竞争力提高；局部验证和M不作其替代。"])
    core.atomic_bytes(STATE / "结果报告.md", ("\n".join(lines) + "\n").encode("utf-8"))
    export_breakdowns(results)
    core.atomic_json(STATE / "summary.json", {"time": core.now(), "full_runs": len(results), "seed": 17, "runs": ledger,
                     "completed": (STATE / "finalization.json").exists(), "test_score": None})


def final_evaluation(model, config, role, target, entry=None, boundary=False):
    cache = prepare_cache(entry or config["entry"], evaluation_items(role, boundary), f"final_{role}_{'boundary' if boundary else 'primary'}")
    metrics, predictions = evaluate(model, cache)
    core.write_csv(target.with_suffix(".csv"), predictions)
    audit_predictions(target.with_suffix(".csv"), metrics)
    core.atomic_json(target.with_suffix(".json"), {"metrics": metrics, "predictions_sha256": file_sha256(target.with_suffix(".csv"))})
    return metrics


def export_submission(model, config, frozen):
    target = STATE / "submission"
    receipt_path = target / "receipt.json"
    if receipt_path.exists():
        receipt = core.load_json(receipt_path)
        require(receipt["freeze_sha256"] == file_sha256(STATE / "final_freeze.json"), "Submission freeze differs")
        require(file_sha256(target / "result.csv") == receipt["result_sha256"], "Submission bytes changed")
        return str((target / "result.csv").relative_to(ROOT))
    template = ROOT / "data/sample_submission.csv"
    identifiers = [row["image_id"] for row in read_rows(template)]
    require(len(identifiers) == len(set(identifiers)) == 1000 and all(Path(name).name == name for name in identifiers), "Wrong template")
    rows = [{"image_id": name, "image_path": f"dataset/test/{name}", "label": -1} for name in identifiers]
    hashes = {name: file_sha256(ROOT / "data/dataset/test" / name) for name in identifiers}
    cache = prepare_cache(config["entry"], [(row, "identity") for row in rows], "frozen_test", True)
    metrics, predictions = evaluate(model, cache)
    require(not metrics and [row["image_id"] for row in predictions] == identifiers, "Test output order differs")
    core.write_csv(target / "predictions.csv", predictions)
    audit_predictions(target / "predictions.csv", {})
    output = [{"image_id": row["image_id"], "label": row["prediction"]} for row in predictions]
    core.write_csv(target / "result.csv", output)
    core.write_csv(target / "probabilities.csv", [{"image_id": row["image_id"], "probability_AI": float(np.exp(-np.logaddexp(0, -row["logit"])))} for row in predictions])
    require(all(file_sha256(ROOT / "data/dataset/test" / name) == value for name, value in hashes.items()), "Test bytes changed")
    reread = read_rows(target / "result.csv")
    require(list(reread[0]) == ["image_id", "label"] and [row["image_id"] for row in reread] == identifiers and all(row["label"] in ("0", "1") for row in reread), "CSV schema differs")
    core.immutable_json(receipt_path, {"time": core.now(), "run_id": frozen["run_id"], "step": frozen["selected_step"],
                        "freeze_sha256": file_sha256(STATE / "final_freeze.json"), "template_sha256": file_sha256(template),
                        "result_sha256": file_sha256(target / "result.csv"), "test_hashes_digest": core.digest(hashes),
                        "threshold": .5, "images": 1000, "uploaded": False, "exploratory_only": True, "test_fitting": False})
    return str((target / "result.csv").relative_to(ROOT))


def finalize():
    frozen_path = STATE / "final_freeze.json"
    final_path = STATE / "finalization.json"
    selected = core.load_json(STATE / "final_decision.json")
    references_summary = core.load_json(STATE / "references/summary.json")
    reference = max(references_summary, key=core.rank)
    result = core.load_json(ROOT / "runs" / selected["run_id"] / "result.json")
    config = core.load_json(ROOT / "runs" / selected["run_id"] / "config.json")
    improved = result["selection"]["M"] > reference["selection"]["M"] + 1e-12
    payload = {"run_id": result["run_id"], "selected_step": result["selected_step"], "checkpoint_sha256": result["checkpoint_sha256"],
               "entry": config["entry"], "augmentation": config["augmentation"], "reference_run": reference["run_id"],
               "reference_step": reference["step"], "reference_M": reference["selection"]["M"],
               "improved_old_reference": improved, "threshold": .5, "seed": 17}
    frozen = decision("final_freeze.json", payload)
    if final_path.exists():
        require(core.load_json(final_path)["freeze_sha256"] == file_sha256(frozen_path), "Final receipt changed")
        return
    audit_run(result["run_id"], True)
    metadata = core.load_json(ROOT / "analysis/data_audit/training_image_metadata.json")["records"]
    require(all(file_sha256(ROOT / "data" / row["image_path"]) == row["file_sha256"] for row in metadata), "Raw labelled files changed")
    final_directory = STATE / "final_evaluation"
    measured = []
    with run_lock(ROOT / "research/gpu_operation"):
        for owner in ("new", "reference"):
            setup(17)
            if owner == "new":
                model, candidate_config, candidate_result = load_run(result["run_id"])
                entry = config["entry"]
            else:
                path = ROOT / "runs" / reference["run_id"] / "checkpoints" / f"step_{reference['step']:06d}.pt"
                checkpoint = torch.load(path, map_location="cpu", weights_only=False)
                require(file_sha256(path) == reference["checkpoint_sha256"], "Frozen reference changed")
                model = reference_model(reference["run_id"], checkpoint)
                entry = reference["entry"]
                del checkpoint
            for role, boundary in (("select", True), ("confirm", False), ("confirm", True)):
                name = f"{owner}_{role}_{'boundary' if boundary else 'primary'}"
                metrics = final_evaluation(model, config, role, final_directory / name, entry, boundary)
                measured.append({"owner": owner, "role": role, "boundary": boundary, "metrics": metrics})
            if owner == "new":
                phase_rows = [row for row in read_rows(STATE / "splits/main_stress.csv") if min(int(row["width"]), int(row["height"])) >= 256]
                phase = prepare_cache(entry, [(row, condition) for condition in ("phase0", "phase35") for row in phase_rows], "phase_control")
                metrics, predictions = evaluate(model, phase)
                core.write_csv(final_directory / "phase_control.csv", predictions)
                audit_predictions(final_directory / "phase_control.csv", metrics)
                original_regions = {row["image_id"]: json.loads(row["entry_trace"])["raw_region_sha256"] for row in predictions if row["condition"] == "phase0"}
                require(all(json.loads(row["entry_trace"])["raw_region_sha256"] == original_regions[row["image_id"]] and json.loads(row["entry_trace"])["interpolations"] == 0 for row in predictions), "Phase control changed raw region or interpolated")
                core.atomic_json(final_directory / "phase_control.json", {"metrics": metrics, "same_region": True, "no_interpolation": True, "not_used_for_selection": True})
                submission = export_submission(model, config, frozen) if improved else None
            del model
            torch.cuda.empty_cache()
    core.immutable_json(final_path, {"time": core.now(), "run_id": result["run_id"], "freeze_sha256": file_sha256(frozen_path),
                        "improved_old_reference": improved, "submission": submission, "final_evaluations": measured,
                        "raw_training_hashes_verified": 8000, "new_competition_score": None, "uploaded": False})

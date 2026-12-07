import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import traceback
import uuid

import numpy as np
import psutil


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import canonical95_v2 as protocol
from src import train as trainer
from src.data import file_sha256, read_split
from evaluate_dev import compare_metrics, read_reference


QUEUE = ROOT / "research/queues/canonical95_v2"
EXECUTION = ROOT / "research/canonical95_v2_execution"
OUTPUT = ROOT / "research/canonical95_full_pipeline_results.json"
require = protocol.require
load_json = protocol.load_json


def evaluation_path(run_id, checkpoint, entry, external):
    return ROOT / "analysis/canonical95_v2_evaluations" / run_id / checkpoint / entry / external


def read_evaluation(run_id, checkpoint, entry, external):
    directory = evaluation_path(run_id, checkpoint, entry, external)
    summary = load_json(directory / "summary.json")
    for name, checksum in load_json(directory / "receipt.json")["files"].items():
        require(file_sha256(directory / name) == checksum, "Evaluation receipt mismatch")
    require(summary["dependencies"] == protocol.dependencies(), "Evaluator dependency changed")
    require(summary["source_hashes"] == protocol.legacy.source_hashes(), "Source changed")
    require(summary["checkpoint_sha256"] == file_sha256(ROOT / "runs" / run_id / f"{checkpoint}.pt"), "Checkpoint changed")
    require(summary["entry"] == entry and summary["external"] == external and summary["run_id"] == run_id, "Cell identity differs")
    rows = read_reference(directory / "predictions.csv", read_split(protocol.MANIFEST, "dev"))
    metrics = trainer.metric_values([row["label"] for row in rows], [row["logit"] for row in rows])
    require(compare_metrics(metrics, summary["metrics"])["consistent"], "Saved metrics differ from logits")
    return summary, rows


def tasks():
    result = []
    for seed in protocol.SEEDS:
        candidate = f"K01_npr_canonical95_s{seed}"
        result.append({"id": f"train_{seed}", "kind": "train", "run_id": candidate,
                       "arguments": ["train", "--config", f"configs/{candidate}.json"], "timeout": 43200})
        for run_id, deploy in [(candidate, "canonical95"), (f"B01_npr_base_s{seed}", "raw_bypass")]:
            other = "raw_bypass" if deploy == "canonical95" else "canonical95"
            evaluations = [("best", deploy, list(protocol.CONDITIONS)), ("best", other, ["identity"]),
                           ("last", deploy, ["identity"]), ("last", other, ["identity"])]
            for checkpoint, entry, conditions in evaluations:
                result.append({"id": f"{run_id}_{checkpoint}_{entry}", "kind": "evaluate", "run_id": run_id,
                               "checkpoint": checkpoint, "entry": entry, "conditions": conditions,
                               "arguments": ["evaluate", "--run-id", run_id, "--checkpoint", checkpoint,
                                             "--entry", entry, "--conditions", *conditions], "timeout": 1800})
    return result


def task_complete(task):
    directory = ROOT / "runs" / task["run_id"]
    if task["kind"] == "train":
        if not (directory / "result.json").exists():
            return False
        protocol.validate_config(load_json(directory / "config.json"))
        protocol.verify_parent_comparison(directory, load_json(directory / "config.json"))
        return True
    existing = [evaluation_path(task["run_id"], task["checkpoint"], task["entry"], external).exists() for external in task["conditions"]]
    if any(existing):
        for external, exists in zip(task["conditions"], existing):
            if exists:
                read_evaluation(task["run_id"], task["checkpoint"], task["entry"], external)
        task["conditions"] = [external for external, exists in zip(task["conditions"], existing) if not exists]
        if task["conditions"]:
            task["arguments"] = task["arguments"][:task["arguments"].index("--conditions") + 1] + task["conditions"]
    return all(existing)


def append_event(value):
    with (QUEUE / "events.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"time": trainer.now(), **value}, ensure_ascii=False) + "\n")


def run_task(task, index):
    command = [sys.executable, str(ROOT / "scripts/canonical95_v2.py"), *task["arguments"]]
    directory = ROOT / "runs" / task["run_id"]
    if task["kind"] == "train" and directory.exists():
        require((directory / "last.pt").exists(), "Incomplete initialization needs explicit repair")
        command.append("--resume")
    logfile = QUEUE / f"{index:02d}_{task['id']}_{uuid.uuid4().hex[:8]}.log"
    started, last_monitor = time.monotonic(), 0
    with logfile.open("x", encoding="utf-8") as log:
        child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        append_event({"event": "start", "task": task["id"], "pid": child.pid, "command": command, "log": str(logfile.relative_to(ROOT))})
        print(json.dumps({"event": "start", "task": task["id"], "pid": child.pid}), flush=True)
        try:
            while child.poll() is None:
                elapsed = time.monotonic() - started
                status = {"state": "running", "task": task["id"], "task_index": index, "updated_at": trainer.now(),
                          "queue_pid": __import__("os").getpid(), "child_pid": child.pid, "elapsed_seconds": elapsed,
                          "log": str(logfile.relative_to(ROOT))}
                if task["kind"] == "train" and (directory / "status.json").exists():
                    status["training"] = load_json(directory / "status.json")
                trainer.atomic_json(QUEUE / "status.json", status)
                if elapsed - last_monitor >= 1200 or last_monitor == 0:
                    append_event({"event": "monitor", **status})
                    last_monitor = max(elapsed, 0.001)
                if elapsed > task["timeout"]:
                    parent = psutil.Process(child.pid)
                    for process in parent.children(recursive=True):
                        process.terminate()
                    parent.terminate()
                    raise TimeoutError(f"Guard timeout: {task['id']}")
                time.sleep(20)
        except BaseException:
            if child.poll() is None:
                child.terminate()
            raise
    require(child.returncode == 0, f"Task failed ({child.returncode}): {task['id']}; {logfile}")
    append_event({"event": "completed", "task": task["id"], "seconds": time.monotonic() - started})
    print(json.dumps({"event": "completed", "task": task["id"]}), flush=True)


def run_queue():
    for name in ("selfcheck", "healthcheck"):
        prerequisite_report = load_json(EXECUTION / f"{name}.json")
        require(prerequisite_report["passed"] and prerequisite_report["dependencies"] == protocol.dependencies(), f"Missing/stale {name}")
    QUEUE.mkdir(parents=True, exist_ok=True)
    with protocol.run_lock(QUEUE):
        require(not OUTPUT.exists(), "Completed report exists")
        try:
            for index, task in enumerate(tasks(), 1):
                if task_complete(task):
                    append_event({"event": "compatible_reuse", "task": task["id"]})
                    continue
                run_task(task, index)
            report()
            trainer.atomic_json(QUEUE / "status.json", {"state": "completed", "updated_at": trainer.now(), "report": str(OUTPUT.relative_to(ROOT))})
        except BaseException as error:
            trainer.atomic_json(QUEUE / "status.json", {"state": "failed", "updated_at": trainer.now(), "error": repr(error), "traceback": traceback.format_exc()})
            append_event({"event": "failed", "error": repr(error)})
            raise


def paired_change(parent_rows, candidate_rows):
    parent = {row["image_id"]: row for row in parent_rows}
    candidate = {row["image_id"]: row for row in candidate_rows}
    require(parent.keys() == candidate.keys(), "Paired IDs differ")
    old_wrong_new_right, old_right_new_wrong, both_right, both_wrong = [], [], [], []
    flips = []
    for image_id, old in parent.items():
        new = candidate[image_id]
        require(old["label"] == new["label"] and old["group_id"] == new["group_id"], "Paired labels differ")
        old_correct, new_correct = old["prediction"] == old["label"], new["prediction"] == new["label"]
        target = both_right if old_correct and new_correct else both_wrong if not old_correct and not new_correct else old_right_new_wrong if old_correct else old_wrong_new_right
        target.append(image_id)
        if old["prediction"] != new["prediction"]:
            flips.append(image_id)
    return {"old_wrong_new_right": len(old_wrong_new_right), "old_right_new_wrong": len(old_right_new_wrong),
            "both_right": len(both_right), "both_wrong": len(both_wrong), "flips": len(flips),
            "net_correct": len(old_wrong_new_right) - len(old_right_new_wrong),
            "corrected_ids": old_wrong_new_right, "regressed_ids": old_right_new_wrong, "flip_ids": flips}


def statistics(values):
    return {"values": list(values), "mean": float(np.mean(values)), "sample_sd": float(np.std(values, ddof=1))}


def report():
    require(not OUTPUT.exists(), "Report exists")
    four_cells, stress, transitions, runs = {}, {}, {}, {}
    for seed in protocol.SEEDS:
        parent, candidate = f"B01_npr_base_s{seed}", f"K01_npr_canonical95_s{seed}"
        seed_cells = {}
        for checkpoint in ("best", "last"):
            cells, predictions = {}, {}
            for label, run_id, entry in [("A", parent, "raw_bypass"), ("B", parent, "canonical95"),
                                          ("C", candidate, "raw_bypass"), ("D", candidate, "canonical95")]:
                summary, rows = read_evaluation(run_id, checkpoint, entry, "identity")
                cells[label] = {"metrics": summary["metrics"], "epoch": summary["checkpoint_epoch"], "sha256": summary["checkpoint_sha256"]}
                predictions[label] = rows
            cells["D_minus_A_pp"] = 100 * (cells["D"]["metrics"]["accuracy"] - cells["A"]["metrics"]["accuracy"])
            cells["D_minus_B_pp"] = 100 * (cells["D"]["metrics"]["accuracy"] - cells["B"]["metrics"]["accuracy"])
            cells["C_minus_A_pp"] = 100 * (cells["C"]["metrics"]["accuracy"] - cells["A"]["metrics"]["accuracy"])
            cells["interaction_pp"] = cells["D_minus_B_pp"] - cells["C_minus_A_pp"]
            seed_cells[checkpoint] = cells
            for first, second in [("A", "D"), ("B", "D"), ("A", "C")]:
                transitions[f"seed{seed}_{checkpoint}_{second}_vs_{first}"] = paired_change(predictions[first], predictions[second])
        four_cells[str(seed)] = seed_cells
        stress[str(seed)] = {}
        for external in protocol.CONDITIONS:
            parent_summary, parent_predictions = read_evaluation(parent, "best", "raw_bypass", external)
            candidate_summary, candidate_predictions = read_evaluation(candidate, "best", "canonical95", external)
            stress[str(seed)][external] = {"parent": parent_summary["metrics"], "candidate": candidate_summary["metrics"],
                                            "difference_pp": 100 * (candidate_summary["metrics"]["accuracy"] - parent_summary["metrics"]["accuracy"])}
            transitions[f"seed{seed}_stress_{external}_candidate_vs_parent"] = paired_change(parent_predictions, candidate_predictions)
            if external != "identity":
                for run_id, entry in [(parent, "raw_bypass"), (candidate, "canonical95")]:
                    _, original_rows = read_evaluation(run_id, "best", entry, "identity")
                    _, external_rows = read_evaluation(run_id, "best", entry, external)
                    transitions[f"{run_id}_{external}_vs_identity"] = paired_change(original_rows, external_rows)
        directory = ROOT / "runs" / candidate
        protocol.verify_parent_comparison(directory, load_json(directory / "config.json"))
        record = protocol.records(directory)
        result = load_json(directory / "result.json")
        last20 = record[-20:]
        runs[str(seed)] = {"run_id": candidate, "parent_comparison": load_json(directory / "parent_comparison.json"),
                           "wall_seconds": result["wall_seconds"], "best": result["best"],
                           "last20_mean_accuracy": float(np.mean([row["dev"]["accuracy"] for row in last20])),
                           "last20_mean_bce": float(np.mean([row["dev"]["bce"] for row in last20]))}
    aggregates = {"four_cells": {}, "stress": {}}
    for checkpoint in ("best", "last"):
        aggregates["four_cells"][checkpoint] = {
            cell: {metric: statistics([four_cells[str(seed)][checkpoint][cell]["metrics"][metric] for seed in protocol.SEEDS])
                   for metric in ("accuracy", "bce", "auc", "real_recall", "fake_recall")} for cell in ("A", "B", "C", "D")}
        for delta in ("D_minus_A_pp", "D_minus_B_pp", "C_minus_A_pp", "interaction_pp"):
            aggregates["four_cells"][checkpoint][delta] = statistics([four_cells[str(seed)][checkpoint][delta] for seed in protocol.SEEDS])
    for external in protocol.CONDITIONS:
        aggregates["stress"][external] = {method: {metric: statistics([stress[str(seed)][external][method][metric] for seed in protocol.SEEDS])
                                         for metric in ("accuracy", "bce", "auc", "real_recall", "fake_recall")} for method in ("parent", "candidate")}
        aggregates["stress"][external]["difference_pp"] = statistics([stress[str(seed)][external]["difference_pp"] for seed in protocol.SEEDS])
    output = {"protocol": "pj3-canonical95-v2", "finished_at": trainer.now(), "dependencies": protocol.dependencies(),
              "four_cells": four_cells, "stress": stress, "paired_transitions": transitions,
              "aggregates": aggregates, "runs": runs, "audit_opened": False, "test_opened": False,
              "incumbent_automatically_replaced": False, "total_training_seconds": sum(item["wall_seconds"] for item in runs.values()),
              "interpretation": "Development evidence, source-confounded; full-system tradeoffs do not establish leaderboard performance."}
    protocol.immutable_write(OUTPUT, protocol.json_bytes(output))
    write_markdown(output)
    print(json.dumps({"event": "report_complete", "report": str(OUTPUT)}), flush=True)


def write_markdown(output):
    aggregates = output["aggregates"]
    def percent(item):
        return f"{100 * item['mean']:.4f}% ± {100 * item['sample_sd']:.4f}pp"
    lines = ["# 固定JPEG95入口全流程实验结果", "", "日期：2026-11-21（Asia/Shanghai）。三seed随机初始化NPR，每个150轮；无预训练。audit/test保持封存。", "",
             "## 完整系统与两入口对照", "", "A=原图训练/原图推理，B=原图训练/Q95推理，C=Q95训练/原图推理，D=Q95训练/Q95推理。", "",
             "| 检查点 | A | B | C | D |", "|---|---:|---:|---:|---:|"]
    for checkpoint in ("best", "last"):
        cells = aggregates["four_cells"][checkpoint]
        lines.append(f"| {checkpoint} | " + " | ".join(percent(cells[cell]["accuracy"]) for cell in ("A", "B", "C", "D")) + " |")
    lines += ["", "best各自按部署入口dev选模；last统一第150轮。best中的D−B包含选模差异，固定终点表用于补充分析。", "",
              "| Seed | best A | best B | best C | best D | D最佳轮 | last D | 末20轮D均值 |", "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for seed in protocol.SEEDS:
        data, run = output["four_cells"][str(seed)], output["runs"][str(seed)]
        values = [f"{100 * data['best'][cell]['metrics']['accuracy']:.4f}%" for cell in ("A", "B", "C", "D")]
        lines.append(f"| {seed} | " + " | ".join(values) + f" | {run['best']['epoch']} | {100 * data['last']['D']['metrics']['accuracy']:.4f}% | {100 * run['last20_mean_accuracy']:.4f}% |")
    lines += ["", "## 固定best的完整系统压力评估", "", "原系统f0(E(x))；新系统fT(T(E(x)))。JPEG95压力下新系统执行Q95→Q95，不是单次编码。", "",
              "| 外部条件 | 原系统Accuracy | 新系统Accuracy | 新系统真实召回 | 新系统AI召回 | 新系统AUC |", "|---|---:|---:|---:|---:|---:|"]
    for external in protocol.CONDITIONS:
        item = aggregates["stress"][external]
        lines.append(f"| {external} | {percent(item['parent']['accuracy'])} | {percent(item['candidate']['accuracy'])} | {percent(item['candidate']['real_recall'])} | {percent(item['candidate']['fake_recall'])} | {item['candidate']['auc']['mean']:.6f} |")
    lines += ["", "## 配对变化及稳定性", "", "| 比较 | seed17 | seed29 | seed43 | 均值变化(pp) |", "|---|---:|---:|---:|---:|"]
    for checkpoint in ("best", "last"):
        for delta in ("D_minus_A_pp", "D_minus_B_pp", "C_minus_A_pp", "interaction_pp"):
            item = aggregates["four_cells"][checkpoint][delta]
            lines.append(f"| {checkpoint} {delta} | " + " | ".join(f"{value:+.4f}" for value in item["values"]) + f" | {item['mean']:+.4f} |")
    lines += ["", "逐图修正/回退ID、BCE、各类召回、checkpoint哈希和所有配对结果见同名JSON。每张原图只计一次，固定logit阈值0，不把三seed当3600张独立图。", "",
              "## 判读边界", "", "是否恢复须同时看三seed的D−B及固定终点结果；完整系统比较看A与D，并列保留所有压力条件。原图分数下降但压力改善属于取舍，不自动晋升或淘汰。", "",
              "相同新增JPEG处理仍保留原文件压缩历史；Q95不是已知测试参数。这里没有获得独立来源或榜单证据，也没有自动替换历史incumbent。", "",
              f"三次正式训练合计{output['total_training_seconds'] / 60:.2f}分钟；诊断与评估耗时另见队列事件。初值、150轮采样顺序、学习率和曝光计数核对通过；部署入口best/last重放通过，评估前后参数与BN缓冲不变。", "",
              "复现：scripts/canonical95_v2.py；串行调度与汇总：scripts/canonical95_v2_cohort.py。configs/K01_npr_canonical95_s*.json及runs/保存完整训练与身份记录。"]
    protocol.immutable_write(ROOT / "research/canonical95_full_pipeline_results.md", ("\n".join(lines) + "\n").encode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description="Serial canonical95 cohort and strict saved-result comparison")
    parser.add_argument("command", choices=("run", "report"))
    arguments = parser.parse_args()
    if arguments.command == "run":
        run_queue()
    else:
        report()


if __name__ == "__main__":
    main()

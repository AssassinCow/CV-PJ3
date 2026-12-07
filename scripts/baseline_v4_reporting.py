import csv
import json

import numpy as np

import baseline_v4 as core
from baseline_v4_data import GEOMETRY, COMPRESSION


def export_findings(summary):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot
    target=core.STATE
    decision=summary["decision"]
    baseline=decision["baseline"]["metrics"]
    effects=[]
    for item in decision["candidates"]:
        metrics=item["metrics"]
        effects.append({"candidate":item["spec"]["name"],"parent":"N0_corners_raw","original_accuracy":metrics["identity"]["accuracy"],
                        "original_gain_pp":100*(metrics["identity"]["accuracy"]-baseline["identity"]["accuracy"]),"original_bce":metrics["identity"]["bce"],
                        "geometry_mean_gain_pp":100*float(np.mean([metrics[key]["accuracy"]-baseline[key]["accuracy"] for key in GEOMETRY])),
                        "compression_mean_gain_pp":100*float(np.mean([metrics[key]["accuracy"]-baseline[key]["accuracy"] for key in COMPRESSION])),
                        "evidence":"pilot_decision.json","confidence":"one training seed; repeatedly used selection set; provisional",
                        "verdict":"advance_to_confirmation" if decision["passed_pilot"] and item["spec"]==decision["selected"]["spec"] else "not_promoted"})
    core.write_csv(target/"parameter_effects.csv",effects)
    ledger=[]
    for row in summary["runs"]:
        directory=core.ROOT/"runs"/row["run_id"]
        result=core.load_json(directory/"result.json")
        ledger.append({**row,"config_sha256":result["config_sha256"],"checkpoint_sha256":result["checkpoint_sha256"],"verdict":"completed",
                       "protocol":"pj3_baseline_v4_20261123","command":f"python scripts/baseline_v4.py train --recipe {row['recipe']} --seed {row['seed']} --scope {row['scope']}"})
    core.write_csv(target/"attempt_ledger.csv",ledger)
    main=[row for row in summary["runs"] if row["scope"]=="main" and row["seed"]==17]
    figure,axes=pyplot.subplots(1,3,figsize=(13,3.8),layout="constrained")
    for row in main:
        records=[json.loads(line) for line in (core.ROOT/"runs"/row["run_id"]/"metrics.jsonl").read_text(encoding="utf-8").splitlines()]
        evaluated=[item for item in records if item["selection"]]
        axes[0].plot([item["step"] for item in records],[item["train_loss"] for item in records],label=row["recipe"])
        axes[1].plot([item["step"] for item in evaluated],[100*item["selection"]["accuracy"] for item in evaluated],label=row["recipe"])
        axes[2].plot([item["step"] for item in evaluated],[item["selection"]["bce"] for item in evaluated],label=row["recipe"])
        axes[1].scatter([row["selected_step"]],[100*row["accuracy"]],marker="x")
    for axis,title in zip(axes,("Training loss (BCE + weighted JS)","Selection original Accuracy (%)","Selection original BCE")):
        axis.set_title(title,fontsize=10)
        axis.set_xlabel("Optimizer steps")
        axis.grid(alpha=.2)
        axis.legend()
    figure.savefig(target/"training_curves.png",dpi=180)
    figure.savefig(target/"training_curves.pdf")
    pyplot.close(figure)
    confirmation=summary["confirmation"]
    next_test="Use selected model's fixed failure pairs to test content-conditioned residual statistics against an equal-capacity unconditional control on training/selection only; do not train that module in this round."
    handoff={"time":core.now(),"state":"completed","stop_reason":summary["stop_reason"],"pending_jobs":[],
             "formal_runs_completed":len(ledger),"formal_minutes":sum(row["minutes"] for row in ledger),
             "incumbent":"N0_corners_raw until all confirmation gates pass" if not confirmation or not confirmation["passed"] else decision["selected"]["spec"]["name"],
             "next_concrete_test":next_test,"test_upload":"manual only; no upload performed","limitations":["Historically observed 8000-image labelled pool","Proxy folds are size/export groups, not generator/source labels","No estimate of new Kaggle accuracy without a manual scored submission"]}
    core.atomic_json(target/"handoff.json",handoff)
    lines=["# 假设与效应记录", "", "所有下表结果来自 seed 17 的主选择集，不替代最终确认。单位为百分点。", "", "| 方案 | 原图变化 | 几何均值变化 | 压缩均值变化 | 状态 |", "|---|---:|---:|---:|---|"]
    for row in effects:
        lines.append(f"| {row['candidate']} | {row['original_gain_pp']:+.3f} | {row['geometry_mean_gain_pp']:+.3f} | {row['compression_mean_gain_pp']:+.3f} | {row['verdict']} |")
    lines.extend(["", "机制归因边界：N1同时改变构图和实际画布大小，差异归于这个预先确定的增强组合；不能单独归因于纵横比或缩放。采样比较保持权重不变、五个前向槽位，重复块有掩码。温度仅改变置信度，单模型固定阈值判别不变；融合时可能改变架构之间的有效影响。", "", "下一项候选假设："+next_test, "", "本轮停止不表示已找到了性能最优方法；表示授权的阶段与门槛已完成判断。"])
    core.atomic_bytes(target/"parameter_effects.md",("\n".join(lines)+"\n").encode("utf-8"))

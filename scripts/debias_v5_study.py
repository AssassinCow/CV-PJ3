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

import debias_v5 as core
from debias_v5_data import evaluation_items,prepare_cache,read_rows,require,split_rows
from debias_v5_engine import evaluate,load_run,setup
from canonical95 import run_lock
from src import train as legacy
from src.data import file_sha256


ROOT,STATE=core.ROOT,core.STATE


def event(value):
    core.old.legacy_v3.append_json(STATE/"queue/events.jsonl",{"time":core.now(),**value})


def child(arguments,name):
    logs=STATE/"queue"
    logs.mkdir(parents=True,exist_ok=True)
    path=logs/f"{name}_{uuid.uuid4().hex[:8]}.log"
    with path.open("x",encoding="utf-8") as stream:
        process=subprocess.Popen([sys.executable,str(ROOT/"scripts/debias_v5.py"),*arguments],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        started=time.monotonic()
        last_monitor=-1200
        event({"event":"start","task":name,"pid":process.pid,"log":str(path.relative_to(ROOT))})
        print(json.dumps({"event":"start","task":name,"pid":process.pid}),flush=True)
        while process.poll() is None:
            elapsed=time.monotonic()-started
            status={"state":"running","task":name,"pid":process.pid,"queue_pid":os.getpid(),"elapsed_seconds":elapsed,"time":core.now(),"log":str(path.relative_to(ROOT))}
            progress=ROOT/"runs"/name/"status.json"
            if progress.exists():
                status["training"]=core.load_json(progress)
            core.atomic_json(logs/"status.json",status)
            if elapsed-last_monitor>=1200:
                event({"event":"monitor",**status})
                last_monitor=elapsed
            if elapsed>43200:
                import psutil
                parent=psutil.Process(process.pid)
                descendants=parent.children(recursive=True)
                parent.terminate()
                for descendant in descendants:
                    descendant.terminate()
                raise RuntimeError(f"12hour guard: {name}")
            time.sleep(20)
    require(process.returncode==0,f"Failed {name}: {path}")
    event({"event":"completed","task":name,"seconds":time.monotonic()-started})
    print(json.dumps({"event":"completed","task":name}),flush=True)


def ensure_train(recipe,history=False,scope="main",seed=17):
    config=core.config_for(recipe,seed,scope,history)
    path=ROOT/"runs"/config["run_id"]
    if not (path/"result.json").exists():
        arguments=["train","--recipe",recipe,"--scope",scope,"--seed",str(seed)]
        if config["history"]:
            arguments.append("--history")
        if (path/"config.json").exists():
            require((path/"last.pt").exists(),"Partial run without recovery checkpoint")
            arguments.append("--resume")
        child(arguments,config["run_id"])
    require(core.load_json(path/"config.json")==config,"Cached run config changed")
    result=core.load_json(path/"result.json")
    require(result["dependencies"]==core.dependencies(),"Cached result source changed")
    return result


def replay_A():
    target=STATE/"A0_replay"
    if (target/"selection.json").exists():
        result=core.load_json(target/"selection.json")
        require(result["dependencies"]==core.dependencies(),"A0 replay stale")
        return result
    cache=prepare_cache("main","A",evaluation_items("main"))
    old_directory=ROOT/"runs/V4_main_N0_s17"
    config=core.old.validate_config(core.load_json(old_directory/"config.json"))
    choices=[]
    with run_lock(ROOT/"research/gpu_operation"):
        setup(17)
        model=core.old.legacy_v3.build(config).cuda()
        for step in range(875,26251,875):
            path=old_directory/"checkpoints"/f"step_{step:06d}.pt"
            cached=target/f"step_{step:06d}.json"
            if cached.exists():
                record=core.load_json(cached)
                require(record["checkpoint_sha256"]==file_sha256(path) and record["dependencies"]==core.dependencies(),"A0 replay record changed")
                choices.append(record)
                continue
            checkpoint=torch.load(path,map_location="cpu",weights_only=False)
            require(checkpoint["config"]==config,"Old checkpoint config mismatch")
            model.load_state_dict(checkpoint["model"])
            metrics,predictions=evaluate(model,cache)
            old_rows=read_rows(path.with_suffix(".csv"))
            original={row["image_id"]:float(row["logit"]) for row in old_rows}
            require(all(abs(row["logit"]-original[row["image_id"]])<1e-5 for row in predictions if row["condition"]=="identity"),"A0 identity not reproduced")
            core.write_csv(cached.with_suffix(".csv"),predictions)
            record={"step":step,"metrics":metrics,"selection":core.selection_summary(metrics),"checkpoint_sha256":file_sha256(path),"dependencies":core.dependencies()}
            core.atomic_json(cached,record)
            choices.append(record)
            print(json.dumps({"A0_replayed_step":step,"selection":record["selection"]}),flush=True)
            del checkpoint
        del model
        torch.cuda.empty_cache()
    selected=max(choices,key=lambda item:core.rank(item["selection"],item["step"]))
    result={**selected,"source_run":"V4_main_N0_s17","candidates":choices,"old_result_preserved":True,"time":core.now()}
    core.immutable_json(target/"selection.json",result)
    return result


def cross_entries():
    target=STATE/"cross_entry"
    if (target/"receipt.json").exists():
        require(core.load_json(target/"receipt.json")["dependencies"]==core.dependencies(),"Cross-entry implementation changed")
        return
    baseline=core.load_json(STATE/"A0_replay/selection.json")
    candidate=core.load_json(ROOT/"runs/V5_main_B0_s17/result.json")
    old_result=core.load_json(ROOT/"runs/V4_main_N0_s17/result.json")
    caches={entry:prepare_cache("main",entry,evaluation_items("main")) for entry in ("A","B")}
    points={"A":sorted({26250,old_result["selected_step"],baseline["step"]}),"B":sorted({26250,candidate["selected_step"]})}
    summary=[]
    with run_lock(ROOT/"research/gpu_operation"):
        for owner in ("A","B"):
            for step in points[owner]:
                setup(17)
                if owner=="A":
                    saved=torch.load(ROOT/"runs/V4_main_N0_s17/checkpoints"/f"step_{step:06d}.pt",map_location="cpu",weights_only=False)
                    model=core.old.legacy_v3.build(saved["config"]).cuda()
                    model.load_state_dict(saved["model"])
                else:
                    model,config,result=load_run("V5_main_B0_s17",step)
                for entry,cache in caches.items():
                    metrics,predictions=evaluate(model,cache)
                    core.write_csv(target/f"weights{owner}_step{step:06d}_entry{entry}.csv",predictions)
                    summary.append({"weights":owner,"step":step,"entry":entry,"metrics":metrics,"selection":core.selection_summary(metrics)})
                del model
                torch.cuda.empty_cache()
    core.atomic_json(target/"summary.json",summary)
    core.immutable_json(target/"receipt.json",{"time":core.now(),"dependencies":core.dependencies(),"cells":len(summary)})


def summarize():
    results=[]
    for path in sorted((ROOT/"runs").glob("V5_*/result.json")):
        result=core.load_json(path)
        config=core.load_json(path.parent/"config.json")
        if config["diagnostic"]:
            continue
        results.append({"run_id":config["run_id"],"recipe":config["recipe"],"scope":config["scope"],"history":config["history"],"seed":config["seed"],
                        "step":result["selected_step"],"eligible":result["selection"]["eligible"],"identity_accuracy":result["selection"]["identity_accuracy"],
                        "history_BAcc":result["selection"]["history_mean_BAcc"],"general_BAcc":result["selection"]["general_mean_BAcc"],"worst_recall":result["selection"]["worst_class_recall"],
                        "minutes":result["wall_seconds"]/60,"checkpoint_sha256":result["checkpoint_sha256"]})
    if results:
        core.write_csv(STATE/"attempt_ledger.csv",results)
    decisions={name:core.load_json(STATE/name) for name in ("processing_decision.json","architecture_decision.json","difficult_gate.json") if (STATE/name).exists()}
    stop="parent_failed_difficult_group_gate" if "difficult_gate.json" in decisions and not decisions["difficult_gate.json"]["passed"] else "no_qualified_RGB_parent" if "architecture_decision.json" in decisions and not decisions["architecture_decision.json"]["eligible"] else "conditional_next_stage_pending"
    summary={"time":core.now(),"state":"completed_authorized_stopping_gate" if stop!="conditional_next_stage_pending" else "in_progress","stop_reason":stop,
             "runs":results,"decisions":decisions,"source_dependencies":core.dependencies(),"test_inference":False,"test_upload":False,"historical_confirm_newly_used":False}
    core.atomic_json(STATE/"summary.json",summary)
    lines=["# v5.1实施结果", "", f"当前阶段：{summary['state']}；原因：{stop}。", "", "| 运行 | 原图Acc | 历史编码BAcc | 一般处理BAcc | 最差类别召回 | 合格 |", "|---|---:|---:|---:|---:|---|"]
    for result in results:
        lines.append(f"| {result['run_id']} | {100*result['identity_accuracy']:.3f}% | {100*result['history_BAcc']:.3f}% | {100*result['general_BAcc']:.3f}% | {100*result['worst_recall']:.3f}% | {result['eligible']} |")
    lines.extend(["", "原图Accuracy不是单独晋级依据。历史编码H75/H75-shift、一般压缩/实际缩放分开验收；所有模型同256张压力子集。旧confirm未作为新选择集，测试未进入训练或拟合。", "", "若没有合格RGB父模型或困难组失败，依计划停止创新与提交扩展。失败结果不证明架构普遍无效；它们限定于当前数据和冻结配方。", "", "训练日志、全评估检查点、逐图/逐块logit、处理轨迹和恢复检查均保留。机器事件每20分钟记录；GPU任务顺序执行。"])
    core.atomic_bytes(STATE/"结果报告.md",("\n".join(lines)+"\n").encode("utf-8"))
    export_analysis(results)
    if summary["state"].startswith("completed"):
        core.atomic_json(STATE/"handoff.json",{"time":core.now(),"state":"completed_at_predeclared_gate","stop_reason":stop,"pending_jobs":[],"full_runs":len(results),
                         "minutes":sum(row["minutes"] for row in results),"next_concrete_experiment":"Inspect fixed JPEG-history failure pairs and label-conditioned AUC/recall to distinguish information loss from threshold drift; define one changed mechanism before any new full run", "no_test_prediction_or_upload":True})
    return summary


def export_analysis(results):
    content={row["image_id"]:row for row in read_rows(STATE/"content/annotations.csv")}
    breakdown=[]
    effects=[]
    for result in results:
        directory=ROOT/"runs"/result["run_id"]
        predictions=read_rows(directory/"checkpoints"/f"step_{result['step']:06d}.csv")
        for category in sorted({row["category"] for row in content.values()}):
            for condition in ("identity","H75","jpeg85"):
                rows=[row for row in predictions if row["condition"]==condition and row["image_id"] in content and content[row["image_id"]]["category"]==category]
                if not rows:
                    continue
                labels=np.asarray([int(row["label"]) for row in rows])
                logits=np.asarray([float(row["logit"]) for row in rows])
                correct=(logits>=0)==labels
                counts=[int((labels==label).sum()) for label in (0,1)]
                entry={"run_id":result["run_id"],"content":category,"condition":condition,"n_real":counts[0],"n_AI":counts[1],"accuracy":float(correct.mean()),
                       "real_recall":float(correct[labels==0].mean()) if counts[0] else "unknown","AI_recall":float(correct[labels==1].mean()) if counts[1] else "unknown",
                       "BCE":float((np.logaddexp(0,logits)-labels*logits).mean()),"AUC":"unknown","descriptive_only":min(counts)<20}
                if all(counts):
                    entry["AUC"]=legacy.metric_values(labels,logits)["auc"]
                breakdown.append(entry)
        identities={row["image_id"]:row for row in predictions if row["condition"]=="identity"}
        for condition in core.HISTORY+core.GENERAL:
            shifts=[]
            for label in (0,1):
                rows=[row for row in predictions if row["condition"]==condition and int(row["label"])==label]
                delta=[float(np.exp(-np.logaddexp(0,-float(row["logit"]))))-float(np.exp(-np.logaddexp(0,-float(identities[row["image_id"]]["logit"])))) for row in rows]
                shifts.append(float(np.mean(delta)))
            effects.append({"run_id":result["run_id"],"condition":condition,"real_probability_shift_pp":100*shifts[0],"AI_probability_shift_pp":100*shifts[1],
                            "common_shift_pp":50*sum(shifts),"separation_change_pp":100*(shifts[1]-shifts[0]),"comparison":"paired same originals; selected models on historically observed select"})
    if breakdown:
        core.write_csv(STATE/"content_results.csv",breakdown)
    if effects:
        core.write_csv(STATE/"parameter_effects.csv",effects)
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot
    figure,axes=pyplot.subplots(1,3,figsize=(13,4),layout="constrained")
    for result in [item for item in results if item["scope"]=="main"]:
        records=[json.loads(line) for line in (ROOT/"runs"/result["run_id"]/"metrics.jsonl").read_text(encoding="utf-8").splitlines()]
        evaluated=[row for row in records if row["selection"]]
        axes[0].plot([row["step"] for row in records],[row["train_loss"] for row in records],label=result["recipe"])
        axes[1].plot([row["step"] for row in evaluated],[100*row["selection"]["identity_accuracy"] for row in evaluated],label=result["recipe"])
        axes[2].plot([row["step"] for row in evaluated],[100*row["selection"]["worst_class_recall"] for row in evaluated],label=result["recipe"])
    for axis,title in zip(axes,("Training loss","Select original Accuracy (%)","Worst class recall across7conditions (%)")):
        axis.set_title(title,fontsize=9)
        axis.set_xlabel("Optimizer steps")
        axis.grid(alpha=.2)
        axis.legend(fontsize=8)
    figure.savefig(STATE/"training_curves.png",dpi=180)
    figure.savefig(STATE/"training_curves.pdf")
    pyplot.close(figure)


def difficult_gate(decision):
    if (STATE/"difficult_gate.json").exists():
        return core.load_json(STATE/"difficult_gate.json")
    frozen={"parent_run":decision["run_id"],"history":decision["history"],"dependencies":core.dependencies(),"scope":"old H128/H512 proxy outer qualification; not new generator validation"}
    if (STATE/"parent_proxy_freeze.json").exists():
        require(core.load_json(STATE/"parent_proxy_freeze.json")==frozen,"Parent proxy freeze differs")
    else:
        core.immutable_json(STATE/"parent_proxy_freeze.json",frozen)
    recipe=decision["run_id"].split("_")[2]
    outputs=[]
    for scope in ("proxy0","proxy2"):
        result=ensure_train(recipe,decision["history"],scope=scope)
        rows=[row for row in read_rows(STATE/"splits"/f"{scope}.csv") if row["role"]=="confirm"]
        cache=prepare_cache(scope,core.config_for(recipe,scope=scope)["entry"],[(row,"identity") for row in rows])
        with run_lock(ROOT/"research/gpu_operation"):
            setup(17)
            model,config,record=load_run(result["run_id"])
            metrics,predictions=evaluate(model,cache)
            core.write_csv(STATE/"difficult_outer"/f"{scope}.csv",predictions)
            del model
            torch.cuda.empty_cache()
        measured=metrics["identity"]
        outputs.append({"scope":scope,"run_id":result["run_id"],"checkpoint_sha256":result["checkpoint_sha256"],"metrics":measured,
                        "passed":measured["balanced_accuracy"]>=.65 and min(measured["real_recall"],measured["fake_recall"])>=.60})
    result={"time":core.now(),"dependencies":core.dependencies(),"frozen_sha256":file_sha256(STATE/"parent_proxy_freeze.json"),"folds":outputs,"passed":all(row["passed"] for row in outputs)}
    core.immutable_json(STATE/"difficult_gate.json",result)
    return result


def run():
    for name in ("selfcheck","health"):
        receipt=core.load_json(STATE/"checks"/f"{name}.json")
        require(receipt["passed"] and receipt["dependencies"]==core.dependencies(),f"Stale {name}")
    content=core.load_json(STATE/"content/receipt.json")
    require(content["annotated_images"]==1200 and content["prediction_blind"],"Finish fixed content review before formal runs")
    require(content["annotations_sha256"]==file_sha256(STATE/"content/annotations.csv"),"Content annotation changed")
    with run_lock(STATE/"queue"):
        try:
            if not (ROOT/"runs/V5_main_B0_s17/result.json").exists():
                ensure_train("B0")
            if not (STATE/"A0_replay/selection.json").exists():
                child(["replay_A"],"A0_30checkpoints_replay")
            cross_entries()
            baseline=core.load_json(ROOT/"runs/V5_main_B0_s17/result.json")
            history=ensure_train("P1")
            if (STATE/"processing_decision.json").exists():
                processing=core.load_json(STATE/"processing_decision.json")
                require(processing["dependencies"]==core.dependencies(),"Processing decision stale")
            else:
                options=[baseline,history]
                winner=max(options,key=lambda result:core.rank(result["selection"],result["selected_step"]))
                processing={"time":core.now(),"dependencies":core.dependencies(),"run_id":winner["run_id"],"history":winner["run_id"].split("_")[2]=="P1","selection":winner["selection"],"diagnostic_only":not winner["selection"]["eligible"]}
                core.immutable_json(STATE/"processing_decision.json",processing)
            architecture=[ensure_train(recipe,processing["history"]) for recipe in ("R0","R1","G1")]
            if (STATE/"architecture_decision.json").exists():
                decision=core.load_json(STATE/"architecture_decision.json")
                require(decision["dependencies"]==core.dependencies(),"Architecture decision stale")
            else:
                winner=max(architecture,key=lambda result:core.rank(result["selection"],result["selected_step"]))
                decision={"time":core.now(),"dependencies":core.dependencies(),"run_id":winner["run_id"],"eligible":winner["selection"]["eligible"],"selection":winner["selection"],"history":processing["history"]}
                core.immutable_json(STATE/"architecture_decision.json",decision)
            if decision["eligible"]:
                qualification=difficult_gate(decision)
                if qualification["passed"]:
                    from debias_v5_innovation import continue_research
                    continue_research(decision)
            summary=summarize()
            core.atomic_json(STATE/"queue/status.json",{"state":summary["state"],"stop_reason":summary["stop_reason"],"time":core.now()})
            event({"event":"finished","stop_reason":summary["stop_reason"]})
        except BaseException as error:
            core.atomic_json(STATE/"queue/status.json",{"state":"failed","error":repr(error),"traceback":traceback.format_exc(),"time":core.now()})
            raise

import copy
import csv
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import uuid

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import minimize_scalar

import baseline_v4 as core
from baseline_v4_data import BOUNDARY, COMPRESSION, CONDITIONS, GEOMETRY, STRATEGIES, STATE, read_rows, require, split_rows
from canonical95 import run_lock
from src import train as legacy
from src.data import file_sha256


ROOT=core.ROOT


def event(value):
    core.legacy_v3.append_json(STATE/"queue/events.jsonl",{"time":core.now(),**value})


def child(arguments,name):
    logs=STATE/"queue"
    logs.mkdir(parents=True,exist_ok=True)
    log_path=logs/f"{name}_{uuid.uuid4().hex[:8]}.log"
    command=[sys.executable,str(ROOT/"scripts/baseline_v4.py"),*arguments]
    with log_path.open("x",encoding="utf-8") as log:
        process=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        started=time.monotonic()
        monitored=-1200
        event({"event":"start","task":name,"pid":process.pid,"command":command,"log":str(log_path.relative_to(ROOT))})
        print(json.dumps({"event":"start","task":name,"pid":process.pid}),flush=True)
        while process.poll() is None:
            elapsed=time.monotonic()-started
            status={"state":"running","task":name,"pid":process.pid,"queue_pid":os.getpid(),"elapsed_seconds":elapsed,"time":core.now(),"log":str(log_path.relative_to(ROOT))}
            if arguments[0]=="train":
                scope=arguments[arguments.index("--scope")+1]
                recipe=arguments[arguments.index("--recipe")+1]
                seed=arguments[arguments.index("--seed")+1]
                progress=ROOT/"runs"/f"V4_{scope}_{recipe}_s{seed}"/"status.json"
                if progress.exists():
                    status["training"]=core.load_json(progress)
            core.atomic_json(logs/"status.json",status)
            if elapsed-monitored>=1200:
                event({"event":"monitor",**status})
                monitored=elapsed
            if elapsed>=43200:
                import psutil
                parent=psutil.Process(process.pid)
                for descendant in parent.children(recursive=True):
                    descendant.terminate()
                parent.terminate()
                raise RuntimeError(f"12hour guard: {name}; preserve logs and investigate")
            time.sleep(20)
    require(process.returncode==0,f"Child failed {name}; {log_path}")
    event({"event":"completed","task":name,"seconds":time.monotonic()-started})
    print(json.dumps({"event":"completed","task":name}),flush=True)


def ensure_train(recipe,seed=17,scope="main"):
    config=core.config_for(recipe,seed,scope)
    directory=ROOT/"runs"/config["run_id"]
    if not (directory/"result.json").exists():
        arguments=["train","--recipe",recipe,"--seed",str(seed),"--scope",scope]
        if (directory/"config.json").exists():
            require((directory/"last.pt").exists(),"Partial initialization without checkpoint needs investigation")
            arguments.append("--resume")
        child(arguments,config["run_id"])
    require(core.load_json(directory/"config.json")==config,"Existing run identity differs")
    result=core.load_json(directory/"result.json")
    require(result["state"]=="completed" and result["dependencies"]==core.dependencies(),"Invalid/stale run")
    return config["run_id"]


def ensure_evaluation(run_id,role,strategy):
    target=STATE/"evaluations"/run_id/role/strategy
    if not (target/"receipt.json").exists():
        child(["evaluate","--run-id",run_id,"--role",role,"--strategy",strategy],f"eval_{run_id}_{role}_{strategy}")
    receipt=core.load_json(target/"receipt.json")
    require(receipt["dependencies"]==core.dependencies(),"Stale evaluation")
    require(all(file_sha256(target/name)==checksum for name,checksum in receipt["files"].items()),"Evaluation receipt changed")


def group_arrays(group,scope,role,seeds):
    maps=[]
    for seed in seeds:
        run_id=f"V4_{scope}_{group['recipe']}_s{seed}"
        ensure_evaluation(run_id,role,group["strategy"])
        rows=read_rows(STATE/"evaluations"/run_id/role/group["strategy"]/"predictions.csv")
        mapping={(row["condition"],row["image_id"]):row for row in rows}
        require(len(mapping)==len(rows),"Repeated evaluation keys")
        maps.append(mapping)
    keys=sorted(maps[0])
    require(all(set(mapping)==set(keys) for mapping in maps),"Seed IDs differ")
    reference=[maps[0][key] for key in keys]
    require(all(int(mapping[key]["label"])==int(maps[0][key]["label"]) for mapping in maps for key in keys),"Seed labels differ")
    logits=np.asarray([[float(mapping[key]["logit"]) for key in keys] for mapping in maps])
    return reference,logits


def sigmoid(values):
    return np.exp(-np.logaddexp(0,-values))


def fit_temperature(group,scope,seeds):
    rows,logits=group_arrays(group,scope,"calibrate",seeds)
    labels=np.asarray([int(row["label"]) for row in rows])
    def loss(log_temperature):
        probability=np.clip(sigmoid(logits/math.exp(log_temperature)).mean(axis=0),1e-12,1-1e-12)
        return float(np.mean(-labels*np.log(probability)-(1-labels)*np.log1p(-probability)))
    result=minimize_scalar(loss,bounds=(math.log(.25),math.log(20)),method="bounded",options={"xatol":1e-7})
    require(result.success and math.isfinite(result.fun),"Temperature optimization failed")
    return {"temperature":math.exp(float(result.x)),"bce":float(result.fun),"fit_role":"calibrate","fit_images":len(rows),"bounds":[.25,20]}


def candidate_rows(spec,scope,role,seeds,temperatures=None):
    probabilities=[]
    reference=None
    for index,group in enumerate(spec["groups"]):
        rows,logits=group_arrays(group,scope,role,seeds)
        if reference is None:
            reference=rows
        require([(row["condition"],row["image_id"]) for row in rows]==[(row["condition"],row["image_id"]) for row in reference],"Architecture IDs differ")
        temperature=1 if temperatures is None else temperatures[index]["temperature"]
        probabilities.append(sigmoid(logits/temperature).mean(axis=0))
    probability=np.mean(probabilities,axis=0)
    output=[]
    for row,value in zip(reference,probability):
        bounded=min(1-1e-12,max(1e-12,float(value)))
        output.append({"image_id":row["image_id"],"group_id":row["group_id"],"condition":row["condition"],"label":int(row["label"]),
                       "probability_ai":float(value),"logit":math.log(bounded)-math.log1p(-bounded),"prediction":int(value>=.5)})
    metrics={}
    for condition in sorted({row["condition"] for row in output}):
        selected=[row for row in output if row["condition"]==condition]
        metrics[condition]=legacy.metric_values([row["label"] for row in selected],[row["logit"] for row in selected])
        metrics[condition]["balanced_accuracy"]=(metrics[condition]["real_recall"]+metrics[condition]["fake_recall"])/2
    return metrics,output


def specification(recipe,strategy="corners",calibrated=False,second=None):
    groups=[{"recipe":recipe,"strategy":strategy}]
    if second:
        groups.append({"recipe":second,"strategy":"corners"})
    return {"name":"_".join([recipe,strategy,*([second] if second else []),"cal" if calibrated else "raw"]),"groups":groups,"calibrated":calibrated}


def rank_key(item):
    metrics=item["metrics"]["identity"]
    return (-metrics["accuracy"],metrics["bce"],len(item["spec"]["groups"]),item["spec"]["calibrated"],item["spec"]["name"])


def pilot():
    if (STATE/"pilot_decision.json").exists():
        saved=core.load_json(STATE/"pilot_decision.json")
        require(saved["dependencies"]==core.dependencies(),"Pilot implementation changed")
        return saved
    for recipe in ("N0","N1","S0"):
        ensure_train(recipe)
    candidates=[]
    for recipe in ("N0","N1","S0"):
        for strategy in (("corners",) if recipe=="S0" else STRATEGIES):
            spec=specification(recipe,strategy)
            metrics,rows=candidate_rows(spec,"main","select",[17])
            candidates.append({"spec":spec,"metrics":metrics})
    npr=min([item for item in candidates if item["spec"]["groups"][0]["recipe"]!="S0"],key=rank_key)
    npr_group=npr["spec"]["groups"][0]
    for calibrated in (False,True):
        spec=specification(npr_group["recipe"],npr_group["strategy"],calibrated,"S0")
        temperatures=[fit_temperature(group,"main",[17]) for group in spec["groups"]] if calibrated else None
        metrics,rows=candidate_rows(spec,"main","select",[17],temperatures)
        candidates.append({"spec":spec,"metrics":metrics,"temperatures":temperatures})
    baseline=next(item for item in candidates if item["spec"]["name"]=="N0_corners_raw")
    selected=min(candidates,key=rank_key)
    improved=selected["metrics"]["identity"]["accuracy"]>baseline["metrics"]["identity"]["accuracy"]
    decision={"time":core.now(),"dependencies":core.dependencies(),"baseline":baseline,"selected":selected,
              "candidates":candidates,"passed_pilot":improved,"reason":"positive_identity_accuracy" if improved else "no_identity_gain_do_not_expand"}
    core.immutable_json(STATE/"pilot_decision.json",decision)
    event({"event":"pilot_complete","passed":improved,"selected":selected["spec"]["name"]})
    return decision


def freeze_candidate(decision):
    spec=decision["selected"]["spec"]
    recipes=sorted({"N0",*[group["recipe"] for group in spec["groups"]]})
    for recipe in recipes:
        for seed in (17,29,43):
            ensure_train(recipe,seed)
    if (STATE/"candidate_freeze.json").exists():
        saved=core.load_json(STATE/"candidate_freeze.json")
        require(saved["dependencies"]==core.dependencies() and saved["spec"]==spec,"Candidate freeze differs")
        return saved
    temperatures=[fit_temperature(group,"main",[17,29,43]) for group in spec["groups"]] if spec["calibrated"] else None
    ids=[f"V4_main_{recipe}_s{seed}" for recipe in recipes for seed in (17,29,43)]
    ids.extend(f"V4_proxy{fold}_{recipe}_s17" for fold in range(4) for recipe in recipes)
    frozen={"time":core.now(),"dependencies":core.dependencies(),"spec":spec,"baseline":specification("N0"),
            "temperatures":temperatures,"seeds":[17,29,43],"recipes":recipes,"evaluation_run_ids":ids,
            "proxy_temperature_policy":"same predeclared optimizer on each fold's internal calibration only",
            "threshold_probability":.5,"no_after_confirm_retuning":True}
    core.immutable_json(STATE/"candidate_freeze.json",frozen)
    event({"event":"candidate_frozen","spec":spec["name"]})
    return frozen


def family_mean(metrics,conditions,metric="accuracy"):
    return float(np.mean([metrics[condition][metric] for condition in conditions]))


def paired_interval(first,second,conditions=("identity",)):
    old={(row["condition"],row["image_id"]):row for row in first if row["condition"] in conditions}
    new={(row["condition"],row["image_id"]):row for row in second if row["condition"] in conditions}
    require(old.keys()==new.keys(),"Paired intervals IDs differ")
    classes={0:{},1:{}}
    fixes=regressions=0
    for key,row in old.items():
        candidate=new[key]
        require(row["label"]==candidate["label"],"Paired labels differ")
        old_correct=int(row["prediction"]==row["label"])
        new_correct=int(candidate["prediction"]==candidate["label"])
        fixes+=int(new_correct and not old_correct)
        regressions+=int(old_correct and not new_correct)
        group=classes[row["label"]].setdefault(row["group_id"],[0,0])
        group[0]+=new_correct-old_correct
        group[1]+=1
    random=np.random.default_rng(20261123)
    estimates=[]
    for start in range(0,5000,100):
        numerator=np.zeros(100)
        denominator=np.zeros(100)
        for groups in classes.values():
            values=np.asarray(list(groups.values()),dtype=float)
            sampled=values[random.integers(len(values),size=(100,len(values)))].sum(axis=1)
            numerator+=sampled[:,0]
            denominator+=sampled[:,1]
        estimates.extend((100*numerator/denominator).tolist())
    return {"fixed":fixes,"regressed":regressions,"delta_pp":100*(fixes-regressions)/len(old),
            "percentile95_pp":np.quantile(estimates,[.025,.975]).tolist(),"replicates":5000,
            "unit":"original group within class; all conditions stay together","conditional_on_trained_selected_models":True}


def confirm(frozen):
    if (STATE/"confirmation.json").exists():
        return core.load_json(STATE/"confirmation.json")
    spec=frozen["spec"]
    baseline=frozen["baseline"]
    seeds=frozen["seeds"]
    proxy_results=[]
    for fold in range(4):
        scope=f"proxy{fold}"
        for recipe in frozen["recipes"]:
            ensure_train(recipe,17,scope)
        temperatures=[fit_temperature(group,scope,[17]) for group in spec["groups"]] if spec["calibrated"] else None
        old_metrics,old_rows=candidate_rows(baseline,scope,"confirm",[17])
        new_metrics,new_rows=candidate_rows(spec,scope,"confirm",[17],temperatures)
        output=STATE/"confirmation"/scope
        core.write_csv(output/"baseline.csv",old_rows)
        core.write_csv(output/"candidate.csv",new_rows)
        proxy_results.append({"scope":scope,"baseline":old_metrics,"candidate":new_metrics,"temperatures":temperatures,
                              "identity_bacc_delta_pp":100*(new_metrics["identity"]["balanced_accuracy"]-old_metrics["identity"]["balanced_accuracy"]),
                              "paired_identity":paired_interval(old_rows,new_rows),"single_training_seed":True})
    old_metrics,old_rows=candidate_rows(baseline,"main","confirm",seeds)
    new_metrics,new_rows=candidate_rows(spec,"main","confirm",seeds,frozen["temperatures"])
    core.write_csv(STATE/"confirmation/main/baseline.csv",old_rows)
    core.write_csv(STATE/"confirmation/main/candidate.csv",new_rows)
    deltas=[]
    for seed in seeds:
        first,_=candidate_rows(baseline,"main","select",[seed])
        second,_=candidate_rows(spec,"main","select",[seed],frozen["temperatures"])
        deltas.append(100*(second["identity"]["accuracy"]-first["identity"]["accuracy"]))
    gains=[item["identity_bacc_delta_pp"] for item in proxy_results]
    recall_regressions=[100*(new_metrics[condition][metric]-old_metrics[condition][metric]) for condition in new_metrics for metric in ("real_recall","fake_recall")]
    condition_regressions=[100*(new_metrics[condition]["accuracy"]-old_metrics[condition]["accuracy"]) for condition in new_metrics if condition!="identity"]
    gates={"identity_gain":100*(new_metrics["identity"]["accuracy"]-old_metrics["identity"]["accuracy"])>=1-1e-9,
           "positive_seed_directions":sum(value>0 for value in deltas)>=2,
           "geometry_mean":100*(family_mean(new_metrics,GEOMETRY)-family_mean(old_metrics,GEOMETRY))>=-1-1e-9,
           "compression_mean":100*(family_mean(new_metrics,COMPRESSION)-family_mean(old_metrics,COMPRESSION))>=-1-1e-9,
           "individual_conditions":min(condition_regressions)>=-3-1e-9,"class_recalls":min(recall_regressions)>=-3-1e-9,
           "proxy_mean":float(np.mean(gains))>=2-1e-9,"proxy_directions":sum(value>=-1e-9 for value in gains)>=3,
           "proxy_worst":min(gains)>=-3-1e-9}
    if len(spec["groups"])==2:
        npr={"groups":[spec["groups"][0]]}
        npr_metrics,_=candidate_rows(npr,"main","confirm",seeds)
        gates["fusion_nll"]=new_metrics["identity"]["bce"]<=npr_metrics["identity"]["bce"]+1e-12
    result={"time":core.now(),"frozen_sha256":file_sha256(STATE/"candidate_freeze.json"),"gates":gates,"passed":all(gates.values()),
            "main":{"baseline":old_metrics,"candidate":new_metrics,"seed_select_deltas_pp":deltas,
                    "paired_identity":paired_interval(old_rows,new_rows),"paired_geometry":paired_interval(old_rows,new_rows,GEOMETRY),
                    "paired_compression":paired_interval(old_rows,new_rows,COMPRESSION)},"proxy_folds":proxy_results}
    core.immutable_json(STATE/"confirmation.json",result)
    return result


def predict():
    confirmed=core.load_json(STATE/"confirmation.json")
    require(confirmed["passed"],"No new test prediction: offline gate failed")
    frozen=core.load_json(STATE/"candidate_freeze.json")
    require(frozen["dependencies"]==core.dependencies(),"Prediction dependencies changed")
    target=STATE/"submission"
    if (target/"receipt.json").exists():
        receipt=core.load_json(target/"receipt.json")
        require(file_sha256(target/"submission.csv")==receipt["submission_sha256"],"Frozen submission changed")
        return
    import torch
    from baseline_v4_engine import evaluate_model,selected_model,setup
    identifiers=[row["image_id"] for row in read_rows(ROOT/"data/sample_submission.csv")]
    require(len(identifiers)==1000 and len(set(identifiers))==1000,"Official test ID coverage")
    require(all(Path(identifier).name==identifier and (ROOT/"data/dataset/test"/identifier).is_file() for identifier in identifiers),"Unsafe or absent test ID")
    rows=[{"image_id":identifier,"image_path":f"dataset/test/{identifier}","label":-1} for identifier in identifiers]
    groups=[]
    receipts={}
    with run_lock(ROOT/"research/gpu_operation"):
        for index,group in enumerate(frozen["spec"]["groups"]):
            values=[]
            temperature=frozen["temperatures"][index]["temperature"] if frozen["temperatures"] else 1
            for seed in frozen["seeds"]:
                run_id=f"V4_main_{group['recipe']}_s{seed}"
                setup(seed)
                model,config,result=selected_model(run_id)
                metrics,predictions=evaluate_model(model,rows,group["recipe"],group["strategy"],test=True)
                require(not metrics and [row["image_id"] for row in predictions]==identifiers,"Test labels/IDs invalid")
                path=target/"per_model"/f"{run_id}.csv"
                core.write_csv(path,predictions)
                receipts[run_id]={"checkpoint_sha256":result["checkpoint_sha256"],"predictions_sha256":file_sha256(path)}
                values.append(sigmoid(np.asarray([row["logit"] for row in predictions])/temperature))
                del model
                torch.cuda.empty_cache()
            groups.append(np.mean(values,axis=0))
    probability=np.mean(groups,axis=0)
    require(np.isfinite(probability).all(),"Nonfinite submission")
    core.write_csv(target/"submission.csv",[{"image_id":identifier,"label":int(value>=.5)} for identifier,value in zip(identifiers,probability)])
    core.write_csv(target/"probabilities.csv",[{"image_id":identifier,"probability_ai":float(value)} for identifier,value in zip(identifiers,probability)])
    core.immutable_json(target/"receipt.json",{"time":core.now(),"images":1000,"submission_sha256":file_sha256(target/"submission.csv"),
                        "models":receipts,"threshold":.5,"uploaded":False,"test_fitting":False,"all8000_refit":False,
                        "freeze_sha256":file_sha256(STATE/"candidate_freeze.json")})


def summarize():
    decision=core.load_json(STATE/"pilot_decision.json")
    confirmed=core.load_json(STATE/"confirmation.json") if (STATE/"confirmation.json").exists() else None
    runs=[]
    for path in sorted((ROOT/"runs").glob("V4_*/result.json")):
        result=core.load_json(path)
        config=core.load_json(path.parent/"config.json")
        if config["diagnostic"]:
            continue
        runs.append({"run_id":config["run_id"],"recipe":config["recipe"],"scope":config["scope"],"seed":config["seed"],
                     "selected_step":result["selected_step"],"accuracy":result["selected_metrics"]["accuracy"],"bce":result["selected_metrics"]["bce"],
                     "minutes":result["wall_seconds"]/60})
    core.write_csv(STATE/"runs.csv",runs)
    summary={"time":core.now(),"decision":decision,"confirmation":confirmed,"runs":runs,
             "stop_reason":"offline_gates_passed" if confirmed and confirmed["passed"] else "offline_confirmation_failed" if confirmed else "pilot_no_identity_gain",
             "scope_completed":True,"innovation_deferred":"content-conditioned detail statistics; no added innovation module",
             "test_prediction_generated":(STATE/"submission/receipt.json").exists(),"historically_observed_pool":True}
    core.atomic_json(STATE/"summary.json",summary)
    lines=["# v4诊断与新基线实验结果", "", f"停止原因：{summary['stop_reason']}。本轮不将失败改写为高分承诺。", "",
           "## 主选择集筛选", "", "| 方案 | 原图Accuracy | BCE |", "|---|---:|---:|"]
    for item in sorted(decision["candidates"],key=rank_key):
        value=item["metrics"]["identity"]
        lines.append(f"| {item['spec']['name']} | {100*value['accuracy']:.3f}% | {value['bce']:.6f} |")
    if confirmed:
        lines.extend(["", "## 冻结后门槛", ""])
        lines.extend(f"- {key}: {'通过' if value else '未通过'}" for key,value in confirmed["gates"].items())
        first=confirmed["main"]["baseline"]["identity"]["accuracy"]
        second=confirmed["main"]["candidate"]["identity"]["accuracy"]
        lines.extend(["",f"最后确认集原图Accuracy：N0 {100*first:.3f}%，候选{100*second:.3f}%。",
                      "", "四个代理fold为单训练种子、AI尺寸/导出群留出，不是已知生成器或外部来源验证。"])
    lines.extend(["", "## 参数与机制结论", "", "N0/N1差异归因于实际画布缩放与构图增强的组合；采样方案使用相同权重、同最多五视图预算独立比较。校准温度仅由独立calibrate角色拟合。",
                  "", "完整逐图概率、逐块坐标/logit、所有检查点、类别曝光、处理指纹、恢复记录和失败事件均保留。原8000图历史已接触，不能把本轮重新划分称为新的外部数据。",
                  "", "若门槛失败，不生成新的测试预测；下一步根据具体失败层面设计内容条件细节建模对照，本轮不自动追加网络分支或参数网格。"])
    core.atomic_bytes(STATE/"结果报告.md",("\n".join(lines)+"\n").encode("utf-8"))
    from baseline_v4_reporting import export_findings
    export_findings(summary)
    return summary


def run():
    core.require(core.load_json(STATE/"protocol.json")==core.PROTOCOL,"Protocol changed")
    for name in ("selfcheck","health"):
        checked=core.load_json(STATE/"checks"/f"{name}.json")
        require(checked["passed"] and checked["dependencies"]==core.dependencies(),f"Missing/stale {name}")
    diagnosis=core.load_json(STATE/"diagnosis/receipt.json")
    visual=core.load_json(STATE/"diagnosis/visual_review.json")
    gpu=core.load_json(STATE/"diagnosis/gpu_diagnostics.json")
    require(diagnosis["dependencies"]==core.dependencies() and gpu["dependencies"]==core.dependencies(),"Stale diagnosis")
    require(visual["reviewed_images"]==200 and visual["test_authenticity_labels_inferred"] is False,"Complete visual review before experiments")
    with run_lock(STATE/"queue"):
        try:
            decision=pilot()
            if decision["passed_pilot"]:
                frozen=freeze_candidate(decision)
                result=confirm(frozen)
                if result["passed"]:
                    predict()
            summary=summarize()
            core.atomic_json(STATE/"queue/status.json",{"state":"completed","time":core.now(),"stop_reason":summary["stop_reason"]})
            event({"event":"all_completed","stop_reason":summary["stop_reason"]})
        except BaseException as error:
            core.atomic_json(STATE/"queue/status.json",{"state":"failed","time":core.now(),"error":repr(error),"traceback":traceback.format_exc()})
            event({"event":"failed","error":repr(error)})
            raise


def diagnose():
    target=STATE/"diagnosis"
    if (target/"receipt.json").exists():
        require(core.load_json(target/"receipt.json")["dependencies"]==core.dependencies(),"Diagnosis code changed; retain previous and create a new build identity")
        from baseline_v4_checks import legacy_diagnostics
        legacy_diagnostics()
        return
    rows=split_rows("main","fit")
    sampled=[]
    for label in (0,1):
        pool=sorted([row for row in rows if int(row["label"])==label],key=lambda row:core.digest([20261123,row["image_id"]]))
        sampled.extend({**row,"panel":f"label{label}"} for row in pool[:80])
    template=read_rows(ROOT/"data/sample_submission.csv")
    tests=sorted(template,key=lambda row:core.digest([20261123,row["image_id"]]))[:40]
    sampled.extend({"image_id":row["image_id"],"image_path":f"dataset/test/{row['image_id']}","label":"unknown","panel":"test","role":"test_readonly"} for row in tests)
    annotations=[]
    for panel in ("label0","label1","test"):
        selected=[row for row in sampled if row["panel"]==panel]
        for page_index,start in enumerate(range(0,len(selected),20)):
            canvas=Image.new("RGB",(960,1140),"white")
            draw=ImageDraw.Draw(canvas)
            for index,row in enumerate(selected[start:start+20]):
                path=ROOT/"data"/row["image_path"]
                before=file_sha256(path)
                with Image.open(path) as source:
                    image=source.convert("RGB")
                    width,height=image.size
                image.thumbnail((225,190))
                horizontal=(index%4)*240
                vertical=(index//4)*228
                canvas.paste(image,(horizontal+(230-image.width)//2,vertical))
                draw.text((horizontal+3,vertical+193),row["image_id"],fill="black")
                draw.text((horizontal+3,vertical+208),f"{width}x{height} label={row['label']}",fill="black")
                require(file_sha256(path)==before,"Diagnostic image changed")
                annotations.append({"image_id":row["image_id"],"panel":panel,"role":row["role"],"width":width,"height":height,
                                    "source_sha256":before,"content":"pending_visual_review","style":"pending_visual_review",
                                    "subject_scale":"pending_visual_review","background":"pending_visual_review"})
            stream=io.BytesIO()
            canvas.save(stream,format="PNG")
            core.atomic_bytes(target/"contact_sheets"/f"{panel}_{page_index+1}.png",stream.getvalue())
    core.write_csv(target/"visual_samples.csv",annotations)
    historical=core.load_json(ROOT/"analysis/post_submission_diagnosis_20261123/evidence.json")
    core.atomic_json(target/"saved_prediction_analysis.json",{"source_sha256":file_sha256(ROOT/"analysis/post_submission_diagnosis_20261123/evidence.json"),
                     "historical":historical,"new_models_fitted":False,"new_test_predictions":False})
    core.immutable_json(target/"receipt.json",{"time":core.now(),"dependencies":core.dependencies(),"labelled_fit_images_sampled":160,
                        "test_comparison_images":40,"test_labels_guessed":False,"selection_or_confirmation_images_in_visual_sample":False,
                        "manual_annotations_pending":True,"visual_review_required_before_interpreting_content":True})
    print(json.dumps({"diagnostic_sheets":10,"training_fit_only":160,"test_readonly":40}),flush=True)
    from baseline_v4_checks import legacy_diagnostics
    legacy_diagnostics()

import argparse
import copy
import json
import math
import os
from pathlib import Path
import statistics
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

import robust_v3 as experiment
from robust_v3_data import CONDITIONS, HOLDOUT, SELECTION
from src import train as legacy
from src.data import file_sha256


STATE = ROOT / "research/robust_v3"
QUEUE = ROOT / "research/queues/robust_v3"
SEEDS = (17, 29, 43)
require = experiment.require
load_json = experiment.load_json


def event(value):
    experiment.append_json(QUEUE / "events.jsonl", {"time": experiment.now(), **value})


def run_child(arguments, name, timeout=43200):
    QUEUE.mkdir(parents=True, exist_ok=True)
    log_path = QUEUE / f"{name}_{uuid.uuid4().hex[:8]}.log"
    started, last_monitor = time.monotonic(), -1200
    command = [sys.executable, str(ROOT / "scripts/robust_v3.py"), *arguments]
    with log_path.open("x", encoding="utf-8") as log:
        child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        event({"event": "start", "task": name, "pid": child.pid, "command": command, "log": str(log_path.relative_to(ROOT))})
        print(json.dumps({"event": "start", "task": name, "pid": child.pid}), flush=True)
        try:
            while child.poll() is None:
                elapsed = time.monotonic() - started
                status = {"state": "running", "task": name, "queue_pid": os.getpid(), "child_pid": child.pid,
                          "elapsed_seconds": elapsed, "updated_at": experiment.now(), "log": str(log_path.relative_to(ROOT))}
                if arguments[0] == "train":
                    config = load_json(arguments[arguments.index("--config") + 1])
                    training_status = ROOT / "runs" / config["run_id"] / "status.json"
                    if training_status.exists():
                        status["training"] = load_json(training_status)
                experiment.atomic_json(QUEUE / "status.json", status)
                if elapsed - last_monitor >= 1200:
                    event({"event": "monitor", **status})
                    last_monitor = elapsed
                require(elapsed < timeout, f"Run guard timeout: {name}")
                time.sleep(20)
        except BaseException:
            if child.poll() is None:
                parent = psutil.Process(child.pid)
                for descendant in parent.children(recursive=True):
                    descendant.terminate()
                parent.terminate()
            raise
    require(child.returncode == 0, f"Failed task{name},code{child.returncode}; inspect{log_path}")
    event({"event": "completed", "task": name, "wall_seconds": time.monotonic() - started})
    print(json.dumps({"event": "completed", "task": name}), flush=True)


def run_id(recipe, seed, final=False):
    return ("F3_" if final else "V3_") + "_".join([*experiment.recipe_key(recipe), f"s{seed}"])


def write_phase(name, value):
    payload = {"phase": name, "time": experiment.now(), "dependencies": experiment.dependencies(), **value}
    path = STATE / f"{name}.json"
    if path.exists():
        saved = load_json(path)
        require(saved["dependencies"] == experiment.dependencies(), "Phase implementation changed")
        return saved
    experiment.immutable_json(path, payload)
    event({"event": "phase_complete", "phase": name, "decision": value})
    print(json.dumps({"event": "phase_complete", "phase": name, "decision": value}, ensure_ascii=False), flush=True)
    return payload


def summarize_run(run_name):
    directory = ROOT / "runs" / run_name
    config = experiment.validate_config(load_json(directory / "config.json"))
    result = load_json(directory / "result.json")
    require(result["state"] == "completed" and result["config_sha256"] == experiment.digest(config), "Invalid completed run")
    require(result["dependencies"] == experiment.dependencies(), "Result source changed")
    rows = [json.loads(line) for line in (directory / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    require([row["epoch"] for row in rows] == list(range(1, config["stop_epoch"]+1)), "Incomplete/duplicate epochs")
    require(all(row["train_images"] == (8000 if config["purpose"] == "final" else 5600) and row["train_views"] == 2*row["train_images"] for row in rows), "Wrong exposures")
    if config["purpose"] == "development":
        evaluated = [row for row in rows if row["selection"] is not None]
        best = max(evaluated, key=lambda row: (row["selection"]["robust_accuracy"], -row["selection"]["robust_bce"], -row["epoch"]))
        require(best["epoch"] == result["best"]["epoch"], "Wrong best selection")
        predictions = experiment.read_predictions(directory / "predictions_dev.csv")
        metrics = {}
        expected_ids = {row["image_id"]:row for row in experiment.split_rows("dev")}
        for condition in CONDITIONS:
            selected = [row for row in predictions if row["condition"] == condition]
            require(len(selected)==len(expected_ids) and {row["image_id"] for row in selected}==set(expected_ids), "Prediction coverage differs")
            require(all(row["label"]==int(expected_ids[row["image_id"]]["label"]) and row["prediction"]==int(row["logit"]>=0) for row in selected), "Prediction labels/threshold differ")
            metrics[condition] = legacy.metric_values([row["label"] for row in selected], [row["logit"] for row in selected])
        calculated = experiment.suite_summary(metrics)
        require(all(np.isclose(calculated[key],result["best"][key],rtol=1e-8,atol=1e-8) for key in calculated), "Saved CSV score differs")
    return {"run_id":run_name,"config":config,"best":result["best"],"wall_seconds":result["wall_seconds"],
            "files":{name:file_sha256(directory/name) for name in ("config.json","result.json","metrics.jsonl","last.pt")}}


def verify_evaluation(run_name, checkpoint, split="dev", suite="selection"):
    directory = ROOT / "analysis/robust_v3" / run_name / checkpoint / split / suite
    for name, checksum in load_json(directory/"receipt.json").items():
        require(file_sha256(directory/name)==checksum,"Evaluation receipt changed")
    summary = load_json(directory/"summary.json")
    require(summary["dependencies"]==experiment.dependencies(),"Evaluation dependencies changed")
    require(summary["checkpoint_sha256"]==file_sha256(ROOT/"runs"/run_name/f"{checkpoint}.pt"),"Checkpoint changed")
    return summary


def ensure_evaluation(run_name, checkpoint="best", split="dev", suite="selection"):
    target = ROOT/"analysis/robust_v3"/run_name/checkpoint/split/suite
    if not target.exists():
        run_child(["evaluate","--run-id",run_name,"--checkpoint",checkpoint,"--split",split,"--suite",suite],
                  f"eval_{run_name}_{checkpoint}_{split}_{suite}",3600)
    return verify_evaluation(run_name,checkpoint,split,suite)


def ensure(recipe, seed=17, final=False, stop_epoch=None):
    name = run_id(recipe,seed,final)
    config = experiment.config_for(name,*experiment.recipe_key(recipe),seed=seed,purpose="final" if final else "development",stop_epoch=stop_epoch)
    path = experiment.write_config(config)
    directory = ROOT/"runs"/name
    if not (directory/"result.json").exists():
        arguments = ["train","--config",str(path)]
        if directory.exists():
            require((directory/"last.pt").exists(), "Partial initialization needs explicit repair")
            arguments.append("--resume")
        run_child(arguments,name)
        result = summarize_run(name)
        experiment.append_json(ROOT/"research/attempts.jsonl",{"attempt":name,"protocol":"robust_v3","status":"completed",
                               "config_sha256":experiment.digest(config),"best":result["best"],"seconds":result["wall_seconds"]})
    result = summarize_run(name)
    if not final:
        ensure_evaluation(name,"best")
        ensure_evaluation(name,"last")
    return result


def recipe(model="npr",entry="raw",augmentation="none",norm="default",loss="bce"):
    return {"model":model,"entry":entry,"augmentation":augmentation,"norm":norm,"loss":loss}


def rank_results(results):
    return sorted(results,key=lambda item:(-item["best"]["robust_accuracy"],item["best"]["robust_bce"],
                  ("none","jpeg","scale","jpeg_scale").index(item["config"]["augmentation"]),
                  ("raw","q95","q75").index(item["config"]["entry"]),item["config"]["norm"]!="default"))


def cohort(selected_recipe):
    return [ensure(selected_recipe,seed) for seed in SEEDS]


def cohort_score(results):
    return float(np.mean([item["best"]["robust_accuracy"] for item in results]))


def cohort_bce(results):
    return float(np.mean([item["best"]["robust_bce"] for item in results]))


def paired_verdict(parent,candidate):
    require([item["config"]["seed"] for item in parent]==list(SEEDS) and [item["config"]["seed"] for item in candidate]==list(SEEDS),"Seed mismatch")
    differences=[]
    for first,second in zip(parent,candidate):
        first_rows=[json.loads(line) for line in (ROOT/"runs"/first["run_id"]/"metrics.jsonl").read_text().splitlines()]
        second_rows=[json.loads(line) for line in (ROOT/"runs"/second["run_id"]/"metrics.jsonl").read_text().splitlines()]
        for field in ("sample_order_sha256","treatment_sha256","learning_rate","train_images","train_views"):
            require([row[field] for row in first_rows]==[row[field] for row in second_rows],f"Unmatched{field}")
        first_environment=load_json(ROOT/"runs"/first["run_id"]/"environment.json")
        second_environment=load_json(ROOT/"runs"/second["run_id"]/"environment.json")
        require(first_environment["initial_weights_sha256"]==second_environment["initial_weights_sha256"],"Mechanism initial weights differ")
        differences.append(second["best"]["robust_accuracy"]-first["best"]["robust_accuracy"])
    mean=float(np.mean(differences))
    return {"passed":mean>0 and sum(value>0 for value in differences)>=2,"differences_pp":[100*value for value in differences],"mean_difference_pp":100*mean}


def phase_abc():
    entries=[ensure(recipe(entry=entry)) for entry in ("raw","q95","q75")]
    entry=rank_results(entries)[0]["config"]["entry"]
    write_phase("phaseA",{"runs":[item["run_id"] for item in entries],"selected_entry":entry})
    augmentations=[ensure(recipe(entry=entry,augmentation=augmentation)) for augmentation in ("none","jpeg","scale","jpeg_scale")]
    ranked=rank_results(augmentations)
    group_norm=ensure({**ranked[0]["config"],"norm":"group32"})
    npr=rank_results([ranked[0],group_norm])[0]
    write_phase("phaseB",{"runs":[item["run_id"] for item in augmentations]+[group_norm["run_id"]],
                          "augmentation_ranking":[item["config"]["augmentation"] for item in ranked],"npr_selected":npr["run_id"]})
    architecture_winners=[npr]
    for model in ("freqnet","swin_t"):
        candidates=[ensure(recipe(model,entry,setting["config"]["augmentation"])) for setting in ranked[:2]]
        architecture_winners.append(rank_results(candidates)[0])
    def model_tie(item):
        return ("npr","freqnet","swin_t").index(item["config"]["model"])
    architecture_winners=sorted(architecture_winners,key=lambda item:(-item["best"]["robust_accuracy"],item["best"]["robust_bce"],model_tie(item)))
    confirmed=[cohort(item["config"]) for item in architecture_winners[:2]]
    confirmed.sort(key=lambda results:(-cohort_score(results),cohort_bce(results),model_tie(results[0])))
    write_phase("phaseC",{"pilot_winners":[item["run_id"] for item in architecture_winners],
                          "confirmed":[[item["run_id"] for item in results] for results in confirmed],
                          "selected_baseline":[item["run_id"] for item in confirmed[0]]})
    return confirmed[0],confirmed[1]


def phase_de(base,runner_up):
    parent=base[0]["config"]
    retained=[base]
    js_results=None
    if parent["augmentation"]!="none":
        js_recipe={**parent,"loss":"js"}
        pilot=ensure(js_recipe)
        if pilot["best"]["robust_accuracy"]>base[0]["best"]["robust_accuracy"]:
            attempted=cohort(js_recipe)
            verdict=paired_verdict(base,attempted)
            if verdict["passed"]:
                js_results=attempted
                retained.append(attempted)
        else:
            verdict={"passed":False,"reason":"seed17_no_positive_evidence"}
        write_phase("phaseD",{"pilot":pilot["run_id"],"verdict":verdict,"retained":js_results is not None})
    else:
        write_phase("phaseD",{"skipped":True,"reason":"identical_views_no_consistency_hypothesis"})
    random_pilot=ensure({**parent,"loss":"rank_random"})
    matched_pilot=ensure({**parent,"loss":"rank_matched"})
    rank_results_selected=None
    if max(random_pilot["best"]["robust_accuracy"],matched_pilot["best"]["robust_accuracy"])>base[0]["best"]["robust_accuracy"]:
        random_results=cohort({**parent,"loss":"rank_random"})
        matched_results=cohort({**parent,"loss":"rank_matched"})
        random_verdict=paired_verdict(base,random_results)
        matched_base=paired_verdict(base,matched_results)
        matched_random=paired_verdict(random_results,matched_results)
        candidates=[]
        if random_verdict["passed"]:
            candidates.append(random_results)
        if matched_base["passed"] and matched_random["passed"]:
            candidates.append(matched_results)
        if candidates:
            rank_results_selected=max(candidates,key=cohort_score)
            retained+=candidates
        ranking_verdict={"random_vs_bce":random_verdict,"matched_vs_bce":matched_base,"matched_vs_random":matched_random}
    else:
        ranking_verdict={"passed":False,"reason":"neither_seed17_positive"}
    write_phase("phaseE",{"pilots":[random_pilot["run_id"],matched_pilot["run_id"]],"verdict":ranking_verdict,
                          "retained":[item["run_id"] for item in rank_results_selected] if rank_results_selected else []})
    if js_results and rank_results_selected:
        combination_recipe={**parent,"loss":"js_"+rank_results_selected[0]["config"]["loss"]}
        pilot=ensure(combination_recipe)
        stronger=max([js_results,rank_results_selected],key=cohort_score)
        if pilot["best"]["robust_accuracy"]>stronger[0]["best"]["robust_accuracy"]:
            attempted=cohort(combination_recipe)
            verdict=paired_verdict(stronger,attempted)
            if verdict["passed"]:
                retained.append(attempted)
        else:
            verdict={"passed":False,"reason":"seed17_not_better_than_stronger_individual"}
        write_phase("combination",{"pilot":pilot["run_id"],"verdict":verdict})
    strongest=sorted(retained,key=lambda results:(-cohort_score(results),cohort_bce(results),len(results[0]["config"]["loss"])))[0]
    if strongest[0]["config"]["loss"]!="bce" and not ("js" in strongest[0]["config"]["loss"] and runner_up[0]["config"]["augmentation"]=="none"):
        transfer_recipe={**runner_up[0]["config"],"loss":strongest[0]["config"]["loss"]}
        pilot=ensure(transfer_recipe)
        if pilot["best"]["robust_accuracy"]>runner_up[0]["best"]["robust_accuracy"]:
            transferred=cohort(transfer_recipe)
            verdict=paired_verdict(runner_up,transferred)
            if verdict["passed"]:
                runner_up=transferred
        else:
            verdict={"passed":False,"reason":"transfer_seed17_not_positive"}
        write_phase("transfer",{"pilot":pilot["run_id"],"verdict":verdict})
    return strongest,runner_up


def ensemble_rows(groups,split="dev",suite="selection"):
    maps=[]
    for group in groups:
        group_maps=[]
        for item in group:
            if split=="dev" and suite=="selection":
                path=ROOT/"runs"/item["run_id"]/"predictions_dev.csv"
            else:
                path=ROOT/"analysis/robust_v3"/item["run_id"]/"best"/split/suite/"predictions.csv"
            group_maps.append({(row["condition"],row["image_id"]):row for row in experiment.read_predictions(path)})
        require(all(mapping.keys()==group_maps[0].keys() for mapping in group_maps),"Ensemble IDs differ")
        maps.append(group_maps)
    keys=maps[0][0].keys()
    require(all(group[0].keys()==keys for group in maps),"Architecture ensemble IDs differ")
    rows=[]
    for key in keys:
        reference=maps[0][0][key]
        probabilities=[]
        for group in maps:
            group_probabilities=[]
            for mapping in group:
                row=mapping[key]
                require(row["label"]==reference["label"],"Ensemble label differs")
                logit=row["logit"]
                probability=math.exp(-float(np.logaddexp(0,-logit)))
                group_probabilities.append(probability)
            probabilities.append(float(np.mean(group_probabilities)))
        probability=min(1-1e-12,max(1e-12,float(np.mean(probabilities))))
        rows.append({**reference,"logit":math.log(probability)-math.log1p(-probability),"prediction":int(probability>=.5)})
    metrics={condition:legacy.metric_values([row["label"] for row in rows if row["condition"]==condition],
                                         [row["logit"] for row in rows if row["condition"]==condition]) for condition in (CONDITIONS if suite=="selection" else HOLDOUT)}
    return metrics,rows


def freeze(base,first,second):
    group_candidates=[[first],[second],[first,second]]
    summaries=[]
    for groups in group_candidates:
        metrics,_=ensemble_rows(groups)
        summaries.append(experiment.suite_summary(metrics))
    single_index=max((0,1),key=lambda index:(summaries[index]["robust_accuracy"],-summaries[index]["robust_bce"]))
    chosen=2 if summaries[2]["robust_accuracy"]>summaries[single_index]["robust_accuracy"] else single_index
    groups=group_candidates[chosen]
    if experiment.FREEZE.exists():
        saved=load_json(experiment.FREEZE)
        require(saved["dependencies"]==experiment.dependencies(),"Frozen source changed")
        return saved,groups
    recipes=[]
    for group in groups:
        recipes.append({"config":group[0]["config"],"development_run_ids":[item["run_id"] for item in group],
                        "final_epoch":int(statistics.median([item["best"]["epoch"] for item in group]))})
    evaluation_ids=sorted({item["run_id"] for group in [base,*groups] for item in group})
    frozen={"time":experiment.now(),"protocol_sha256":file_sha256(experiment.PROTOCOL),"manifest_sha256":file_sha256(experiment.MANIFEST),
            "dependencies":experiment.dependencies(),"selected_recipes":recipes,"selected_groups":[[item["run_id"] for item in group] for group in groups],
            "ordinary_baseline":[item["run_id"] for item in base],"evaluation_run_ids":evaluation_ids,"ensemble_comparisons":summaries,
            "threshold_probability":.5,"selection_metric":"six_condition_equal_mean_accuracy",
            "helper_hashes":{name:file_sha256(ROOT/name) for name in ("scripts/robust_v3_queue.py","scripts/robust_v3_final.py")},
            "pretrained":False,"test_based_fitting":False,"post_audit_tuning":False}
    experiment.immutable_json(experiment.FREEZE,frozen)
    write_phase("development_freeze",{"selected_groups":frozen["selected_groups"],"ensemble_comparisons":summaries})
    return frozen,groups


def finalize(base,groups,frozen):
    for run_name in frozen["evaluation_run_ids"]:
        for split,suite in (("dev","holdout"),("audit","selection"),("audit","holdout")):
            ensure_evaluation(run_name,"best",split,suite)
    evaluations={}
    for split,suite in (("dev","selection"),("dev","holdout"),("audit","selection"),("audit","holdout")):
        baseline_metrics,baseline_rows=ensemble_rows([base],split,suite)
        selected_metrics,selected_rows=ensemble_rows(groups,split,suite)
        evaluations[f"{split}_{suite}"]={"baseline":baseline_metrics,"selected":selected_metrics}
        output=STATE/"ensemble_evaluations"/split/suite
        output.mkdir(parents=True,exist_ok=True)
        for name,rows in (("baseline",baseline_rows),("selected",selected_rows)):
            path=output/f"{name}.csv"
            if not path.exists():
                legacy.write_predictions(path,rows)
    path=STATE/"audit_results.json"
    if not path.exists():
        experiment.immutable_json(path,{"time":experiment.now(),"frozen_sha256":file_sha256(experiment.FREEZE),"evaluations":evaluations,
                                      "selection_changed_after_audit":False})
    final_groups=[]
    for item in frozen["selected_recipes"]:
        final_groups.append([ensure(item["config"],seed,True,item["final_epoch"])["run_id"] for seed in SEEDS])
    final_models={"time":experiment.now(),"frozen_sha256":file_sha256(experiment.FREEZE),"groups":final_groups}
    path=STATE/"final_models.json"
    if not path.exists():
        experiment.immutable_json(path,final_models)
    from robust_v3_final import generate_submission, generate_report
    generate_submission()
    generate_report()


def run():
    for name in ("selfcheck","gpu_fit","healthcheck"):
        checked=load_json(STATE/"checks"/f"{name}.json")
        require(checked["passed"] and checked["dependencies"]==experiment.dependencies(),f"Missing/stale{name}")
    QUEUE.mkdir(parents=True,exist_ok=True)
    with experiment.run_lock(QUEUE):
        try:
            baseline,runner_up=phase_abc()
            best,runner_up=phase_de(baseline,runner_up)
            frozen,groups=freeze(baseline,best,runner_up)
            finalize(baseline,groups,frozen)
            experiment.atomic_json(QUEUE/"status.json",{"state":"completed","updated_at":experiment.now(),"report":"research/robust_v3/final_report.md"})
            event({"event":"all_completed"})
        except BaseException as error:
            experiment.atomic_json(QUEUE/"status.json",{"state":"failed","updated_at":experiment.now(),"error":repr(error),"traceback":traceback.format_exc()})
            event({"event":"failed","error":repr(error)})
            raise


def main():
    parser=argparse.ArgumentParser(description="Predeclared staged robustv3 experiments")
    parser.add_argument("command",choices=("run",))
    parser.parse_args()
    run()


if __name__=="__main__":
    main()

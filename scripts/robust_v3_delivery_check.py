import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch


ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import robust_v3 as experiment
from robust_v3_data import CONDITIONS, SELECTION


def checksum(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as handle:
        return list(csv.DictReader(handle))


def require(condition,message):
    if not condition:
        raise RuntimeError(message)


def score_rows(rows,conditions):
    accuracies=[]
    losses=[]
    for condition in conditions:
        selected=[row for row in rows if row["condition"]==condition]
        identifiers=[row["image_id"] for row in selected]
        require(len(identifiers)==len(set(identifiers))==1200,"Incorrect image-level coverage")
        labels=np.asarray([int(row["label"]) for row in selected])
        logits=np.asarray([float(row["logit"]) for row in selected])
        predictions=logits>=0
        require(np.isfinite(logits).all(),"Nonfinite evaluation logits")
        require(all(int(row["prediction"])==int(value) for row,value in zip(selected,predictions)),"Wrong saved threshold decisions")
        accuracies.append(float(np.mean(predictions==labels)))
        losses.append(float(np.mean(np.logaddexp(0,logits)-labels*logits)))
    return float(np.mean(accuracies)),float(np.mean(losses))


def verify():
    state=ROOT/"research/robust_v3"
    frozen=experiment.load_json(experiment.FREEZE)
    require(frozen["dependencies"]==experiment.dependencies(),"Frozen training dependencies changed")
    for name,value in frozen["helper_hashes"].items():
        require(checksum(ROOT/name)==value,"Frozen finalization helper changed")
    runs=[]
    for directory in sorted((ROOT/"runs").glob("V3_*")):
        require((directory/"result.json").exists(),f"Incomplete development run {directory.name}")
        config=experiment.validate_config(experiment.load_json(directory/"config.json"))
        result=experiment.load_json(directory/"result.json")
        records=[json.loads(line) for line in (directory/"metrics.jsonl").read_text().splitlines()]
        require([row["epoch"] for row in records]==list(range(1,151)),"Missing/duplicate development epochs")
        require(all(row["train_images"]==5600 and row["train_views"]==11200 for row in records),"Unequal development exposure")
        candidates=[row for row in records if row["epoch"]%5==0]
        best=max(candidates,key=lambda row:(row["selection"]["robust_accuracy"],-row["selection"]["robust_bce"],-row["epoch"]))
        require(result["best"]["epoch"]==best["epoch"],"Incorrect best checkpoint epoch")
        score,bce=score_rows(read_csv(directory/"predictions_dev.csv"),SELECTION)
        require(math.isclose(score,result["best"]["robust_accuracy"],abs_tol=1e-12),"Best CSV accuracy differs")
        require(math.isclose(bce,result["best"]["robust_bce"],abs_tol=1e-10),"Best CSV BCE differs")
        for checkpoint_name in ("best","last"):
            evaluation=ROOT/"analysis/robust_v3"/directory.name/checkpoint_name/"dev/selection"
            receipt=experiment.load_json(evaluation/"receipt.json")
            require(all(checksum(evaluation/name)==value for name,value in receipt.items()),"Replay artifact changed")
            replay=experiment.load_json(evaluation/"summary.json")
            require(checksum(directory/f"{checkpoint_name}.pt")==replay["checkpoint_sha256"],"Replayed checkpoint differs")
        runs.append({"run_id":directory.name,"epochs":len(records),"score":score,"config_sha256":experiment.digest(config)})
    audit=experiment.load_json(state/"audit_results.json")
    require(audit["frozen_sha256"]==checksum(experiment.FREEZE) and not audit["selection_changed_after_audit"],"Audit freeze differs")
    for run_name in frozen["evaluation_run_ids"]:
        for split,suite in (("dev","holdout"),("audit","selection"),("audit","holdout")):
            evaluation=ROOT/"analysis/robust_v3"/run_name/"best"/split/suite
            receipt=experiment.load_json(evaluation/"receipt.json")
            require(all(checksum(evaluation/name)==value for name,value in receipt.items()),"Frozen evaluation artifact changed")
    for split in ("dev","audit"):
        for suite in ("selection","holdout"):
            for name in ("baseline","selected"):
                metrics=audit["evaluations"][f"{split}_{suite}"][name]
                rows=read_csv(state/"ensemble_evaluations"/split/suite/f"{name}.csv")
                for condition,values in metrics.items():
                    score,_=score_rows(rows,(condition,))
                    require(math.isclose(score,values["accuracy"],abs_tol=1e-12),"Frozen ensemble score differs")
    model_groups=experiment.load_json(state/"final_models.json")
    require(model_groups["frozen_sha256"]==checksum(experiment.FREEZE),"Final models refer to another freeze")
    checkpoints=[]
    probabilities=[]
    output=state/"submission"
    receipt=experiment.load_json(output/"receipt.json")
    identifiers=[row["image_id"] for row in read_csv(ROOT/"data/sample_submission.csv")]
    require(len(identifiers)==len(set(identifiers))==1000,"Bad official test identifier coverage")
    for group in model_groups["groups"]:
        group_probabilities=[]
        for run_name in group:
            directory=ROOT/"runs"/run_name
            config=experiment.validate_config(experiment.load_json(directory/"config.json"))
            result=experiment.load_json(directory/"result.json")
            records=[json.loads(line) for line in (directory/"metrics.jsonl").read_text().splitlines()]
            require(config["purpose"]=="final" and result["state"]=="completed","Incomplete final model")
            require([row["epoch"] for row in records]==list(range(1,config["stop_epoch"]+1)),"Final training epoch coverage differs")
            require(all(row["train_images"]==8000 and row["train_views"]==16000 and row["dev"] is None for row in records),"Final training exposure/selection differs")
            final=torch.load(directory/"final.pt",map_location="cpu",weights_only=False)
            last=torch.load(directory/"last.pt",map_location="cpu",weights_only=False)
            require(final["epoch"]==config["stop_epoch"] and final["config"]==config,"Final checkpoint identity differs")
            require(final["model"].keys()==last["model"].keys(),"Final model keys differ")
            require(all(torch.equal(value,last["model"][key]) for key,value in final["model"].items()),"Final checkpoint differs from last training state")
            del final,last
            saved=receipt["models"][run_name]
            require(checksum(directory/"final.pt")==saved["checkpoint_sha256"],"Test inference checkpoint changed")
            path=output/"per_model"/f"{run_name}.csv"
            require(checksum(path)==saved["predictions_sha256"],"Per-model test predictions changed")
            rows=read_csv(path)
            require([row["image_id"] for row in rows]==identifiers,"Per-model IDs differ")
            logits=np.asarray([float(row["logit"]) for row in rows])
            require(np.isfinite(logits).all(),"Nonfinite test logits")
            group_probabilities.append(np.exp(-np.logaddexp(0,-logits)))
            checkpoints.append({"run_id":run_name,"stop_epoch":config["stop_epoch"],"checkpoint_sha256":saved["checkpoint_sha256"]})
        probabilities.append(np.mean(group_probabilities,axis=0))
    probabilities=np.mean(probabilities,axis=0)
    saved_probability=read_csv(output/"probabilities.csv")
    submission=read_csv(output/"submission.csv")
    require([row["image_id"] for row in submission]==identifiers and [row["image_id"] for row in saved_probability]==identifiers,"Final test IDs differ")
    require(np.allclose([float(row["probability_ai"]) for row in saved_probability],probabilities,rtol=0,atol=1e-14),"Final ensemble probabilities differ")
    require([int(row["label"]) for row in submission]==(probabilities>=.5).astype(int).tolist(),"Final submission threshold differs")
    require(checksum(output/"submission.csv")==receipt["submission_sha256"],"Submission checksum differs")
    require(not receipt["kaggle_submitted"] and not receipt["test_based_fitting"],"Submission policy differs")
    paper=ROOT/"report/robust_v3"
    status=experiment.load_json(paper/"compile_status.json")
    require(status["status"]=="compiled" and (paper/"main.pdf").is_file(),"Course PDF missing")
    require(status["page_renders"]==status["total_pages"],"Paper pages were not all rendered")
    require(status["results_sha256"]==checksum(state/"final_report.json"),"Paper result source changed")
    require(status["script_sha256"]==checksum(ROOT/"scripts/robust_v3_paper.py"),"Paper generator differs from compilation")
    result={"passed":True,"time":experiment.now(),"script_sha256":checksum(Path(__file__)),"freeze_sha256":checksum(experiment.FREEZE),
            "development_runs":runs,"final_checkpoints":checkpoints,"test_images":1000,"submission_sha256":checksum(output/"submission.csv"),
            "pdf_sha256":checksum(paper/"main.pdf"),"pdf_pages":status["total_pages"],
            "checks":"Independent saved-row score/threshold recomputation; replay and audit receipts; final-vs-last tensors; equal probability ensemble; actual PDF provenance",
            "limits":"Artifact verification, not proof of unseen-generator generalization or leaderboard accuracy. PDF visual QA is recorded separately."}
    experiment.atomic_json(state/"delivery_check.json",result)
    print(json.dumps({key:result[key] for key in ("passed","test_images","pdf_pages","submission_sha256")}),flush=True)


if __name__=="__main__":
    verify()

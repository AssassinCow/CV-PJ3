import json
from pathlib import Path
import sys
import time

import numpy as np
import torch


ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"scripts"))

import baseline_v4 as core
from baseline_v4_data import read_rows,require
from baseline_v4_engine import evaluate_model,selected_model,setup
from baseline_v4_study import sigmoid
from canonical95 import run_lock
from src.data import file_sha256


TARGET=core.STATE/"exploratory_submission_20261123"


def verify_predictions(rows,identifiers):
    require(len(rows)==1000 and [row["image_id"] for row in rows]==identifiers,"Test prediction coverage/order differs")
    require(all(int(row["label"])==-1 and row["condition"]=="identity" for row in rows),"Test label or condition invalid")
    logits=np.asarray([float(row["logit"]) for row in rows])
    require(np.isfinite(logits).all(),"Nonfinite logits")
    for row in rows:
        count=int(row["view_count"])
        values=json.loads(row["view_logits"])
        coordinates=json.loads(row["view_coordinates"])
        require(1<=count<=5 and len(values)==count and len(coordinates)==count,"View coverage differs")
        require(abs(float(row["logit"])-float(np.mean(values)))<1e-12,"Masked view pooling differs")
        require(int(row["prediction"])==int(float(row["logit"])>=0),"Per-model threshold differs")
    return sigmoid(logits)


def main():
    started=time.monotonic()
    frozen_path=core.STATE/"candidate_freeze.json"
    frozen=core.load_json(frozen_path)
    confirmation_path=core.STATE/"confirmation.json"
    confirmation=core.load_json(confirmation_path)
    freeze_receipt=core.load_json(core.STATE/"npr_only_followup/freeze_receipt.json")
    require(frozen["dependencies"]==core.dependencies(),"Frozen source/data dependencies changed")
    require(file_sha256(frozen_path)==confirmation["frozen_sha256"]==freeze_receipt["candidate_freeze_sha256"],"Candidate freeze identity differs")
    require(frozen["spec"]=={"calibrated":False,"groups":[{"recipe":"N0","strategy":"interior"}],"name":"N0_interior_raw"},"Only the already frozen NPR candidate is authorized")
    require(frozen["seeds"]==[17,29,43] and frozen["temperatures"] is None and frozen["threshold_probability"]==.5,"Frozen ensemble rules changed")
    source_sha256=file_sha256(Path(__file__))
    template=ROOT/"data/sample_submission.csv"
    identifiers=[row["image_id"] for row in read_rows(template)]
    require(len(identifiers)==1000 and len(set(identifiers))==1000,"Official test template differs")
    require(all(Path(identifier).name==identifier and (ROOT/"data/dataset/test"/identifier).is_file() for identifier in identifiers),"Unsafe/missing test ID")
    intent={"schema":"pj3-v4-exploratory-submission-v1","authorization":"User explicitly requested 生成提交文件 after agreeing on one frozen exploratory test reference",
            "scope":"Generate one local CSV for manual submission; no automatic upload",
            "candidate_freeze_sha256":file_sha256(frozen_path),"confirmation_sha256":file_sha256(confirmation_path),
            "offline_gates_passed":confirmation["passed"],"offline_gates":confirmation["gates"],"predefined_gate_results_preserved":True,
            "source_sha256":source_sha256,"template_sha256":file_sha256(template),"dependencies":core.dependencies(),
            "threshold_probability":.5,"seed_ensemble":"equal mean of probabilities","input":"fixed full-image Q75, interior128, valid-view mean logits, FP32",
            "new_training":False,"new_calibration":False,"all8000_refit":False,"test_class_count_matching":False,"uploaded":False}
    with run_lock(TARGET):
        if (TARGET/"intent.json").exists():
            require(core.load_json(TARGET/"intent.json")==intent,"Existing exploratory export intent differs")
        else:
            core.immutable_json(TARGET/"intent.json",intent)
        if (TARGET/"receipt.json").exists():
            receipt=core.load_json(TARGET/"receipt.json")
            require(receipt["intent_sha256"]==file_sha256(TARGET/"intent.json"),"Exploratory intent changed")
            require(all(file_sha256(TARGET/name)==checksum for name,checksum in receipt["files"].items()),"Existing submission files changed")
            print(json.dumps({"existing_verified_submission":str(TARGET/"result.csv"),"sha256":receipt["files"]["result.csv"]}),flush=True)
            return
        rows=[{"image_id":identifier,"image_path":f"dataset/test/{identifier}","label":-1} for identifier in identifiers]
        original_hashes={identifier:file_sha256(ROOT/"data/dataset/test"/identifier) for identifier in identifiers}
        probabilities=[]
        model_receipts={}
        core.legacy_v3.reject_other_gpu_jobs()
        with run_lock(ROOT/"research/gpu_operation"):
            for seed in frozen["seeds"]:
                run_id=f"V4_main_N0_s{seed}"
                config=core.validate_config(core.load_json(ROOT/"runs"/run_id/"config.json"))
                result=core.load_json(ROOT/"runs"/run_id/"result.json")
                expected=freeze_receipt["main_models"][run_id]
                require({"selected_step":result["selected_step"],"checkpoint_sha256":result["checkpoint_sha256"]}==expected,"Selected weights differ from pre-confirmation freeze")
                require(result["dependencies"]==core.dependencies() and result["fit_images"]==5600,"Model fitting identity differs")
                path=TARGET/"per_model"/f"{run_id}.csv"
                receipt_path=path.with_suffix(".receipt.json")
                if receipt_path.exists():
                    saved=core.load_json(receipt_path)
                    require(saved["checkpoint_sha256"]==expected["checkpoint_sha256"] and saved["predictions_sha256"]==file_sha256(path) and saved["intent_sha256"]==file_sha256(TARGET/"intent.json"),"Cached inference identity differs")
                    predictions=read_rows(path)
                else:
                    setup(seed)
                    model,config,result=selected_model(run_id)
                    print(json.dumps({"event":"predict_start","run_id":run_id,"selected_step":result["selected_step"],"images":1000,"precision":"FP32"}),flush=True)
                    metrics,predictions=evaluate_model(model,rows,"N0","interior",test=True)
                    require(not metrics,"Unexpected test metrics")
                    verify_predictions(predictions,identifiers)
                    core.write_csv(path,predictions)
                    core.immutable_json(receipt_path,{"time":core.now(),"checkpoint_sha256":result["checkpoint_sha256"],"predictions_sha256":file_sha256(path),"intent_sha256":file_sha256(TARGET/"intent.json"),"model_state_unchanged":True,"precision":"FP32","tf32":False})
                    del model
                    torch.cuda.empty_cache()
                probabilities.append(verify_predictions(predictions,identifiers))
                model_receipts[run_id]={**expected,"predictions_sha256":file_sha256(path)}
                print(json.dumps({"event":"predict_completed","run_id":run_id}),flush=True)
        require(all(file_sha256(ROOT/"data/dataset/test"/identifier)==checksum for identifier,checksum in original_hashes.items()),"Test source bytes changed")
        require(frozen["dependencies"]==core.dependencies(),"Dependencies changed during inference")
        probability=np.mean(probabilities,axis=0)
        require(probability.shape==(1000,) and np.isfinite(probability).all() and ((probability>=0)&(probability<=1)).all(),"Invalid ensemble probabilities")
        output=[{"image_id":identifier,"label":int(value>=.5)} for identifier,value in zip(identifiers,probability)]
        core.write_csv(TARGET/"result.csv",output)
        core.write_csv(TARGET/"probabilities.csv",[{"image_id":identifier,"probability_ai":float(value)} for identifier,value in zip(identifiers,probability)])
        replay=read_rows(TARGET/"result.csv")
        require(list(replay[0])==["image_id","label"] and len(replay)==1000 and [row["image_id"] for row in replay]==identifiers,"Export CSV schema/order differs")
        require(all(row["label"] in ("0","1") and int(row["label"])==int(value>=.5) for row,value in zip(replay,probability)),"Export labels invalid")
        receipt={"time":core.now(),"images":1000,"intent_sha256":file_sha256(TARGET/"intent.json"),"source_sha256":source_sha256,
                 "files":{name:file_sha256(TARGET/name) for name in ("result.csv","probabilities.csv")},"models":model_receipts,
                 "source_test_sha256_manifest_digest":core.digest(original_hashes),"test_source_bytes_unchanged":True,
                 "threshold_probability":.5,"labels":{"0":int((probability<.5).sum()),"1":int((probability>=.5).sum())},
                 "wall_seconds":time.monotonic()-started,"uploaded":False,"offline_gates_passed":confirmation["passed"],"exploratory_only":True}
        core.immutable_json(TARGET/"receipt.json",receipt)
        text="""# Frozen NPR exploratory submission

Upload result.csv manually to the competition. It contains 1000 rows with image_id,label (0=real, 1=AI).

This is the already frozen N0 NPR ensemble, seeds17/29/43, interior128 valid-view mean logits, equal mean seed probabilities, threshold0.5, fixed Q75 entry and FP32 inference. The three selected checkpoints were frozen before confirmation. No training, calibration, class-count matching or all8000 refit was performed for this export.

The candidate did not pass every v4 offline robustness gate. The user explicitly authorized this one exploratory submission for an external reference. Existing protocol, confirmation and negative-control records are preserved. No claim of improved Kaggle accuracy is made before a scored upload. No automatic upload is performed.

intent.json and receipt.json record configuration, source/checkpoint/CSV hashes and integrity checks. Per-model identity predictions and ensemble probabilities are retained for audit. Prediction class counts are descriptive only and do not affect the output.
"""
        core.atomic_bytes(TARGET/"README.md",text.encode("utf-8"))
        print(json.dumps({"completed":True,"path":str(TARGET/"result.csv"),"images":1000,"sha256":receipt["files"]["result.csv"],"labels":receipt["labels"],"uploaded":False}),flush=True)


if __name__=="__main__":
    main()

import argparse
import collections
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18


ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"scripts"))
import baseline_v4 as old
from debias_v5_data import STATE,GENERAL,HISTORY,SELECTION,read_rows,require
from src.data import file_sha256
from src.models.npr import NPR


now,load_json,atomic_json,atomic_bytes,immutable_json,digest,write_csv=old.now,old.load_json,old.atomic_json,old.atomic_bytes,old.immutable_json,old.digest,old.write_csv
FILES=("debias_v5.py","debias_v5_data.py","debias_v5_engine.py","debias_v5_checks.py","debias_v5_study.py")


def dependencies():
    paths=[ROOT/"scripts"/name for name in FILES]
    paths.extend(ROOT/name for name in old.dependencies())
    paths.extend((STATE/"protocol.json",*sorted((STATE/"splits").glob("*.csv"))))
    return {str(path.relative_to(ROOT)):file_sha256(path) for path in sorted(set(paths))}


def prepare():
    original=load_json(ROOT/"analysis/data_audit/training_image_metadata.json")["records"]
    hashes={row["image_id"]:row["file_sha256"] for row in original}
    manifest=load_json(STATE/"plan_manifest.json")
    require(manifest["schema"]=="pj3-debias-v5.1-plan-20261123","Unexpected plan")
    require(old.load_json(old.STATE/"candidate_freeze.json")["dependencies"]==old.dependencies(),"Historical sources changed")
    rows=read_rows(ROOT/"splits/manifest.csv")
    require(len(rows)==8000 and len({row["group_id"] for row in rows})==8000,"Group coverage mismatch")
    for row in rows:
        require(file_sha256(ROOT/"data"/row["image_path"])==hashes[row["image_id"]],"Raw training changed")
    scopes={scope:read_rows(old.STATE/"splits"/f"{scope}.csv") for scope in ("main","proxy0","proxy2")}
    for scope,values in scopes.items():
        path=STATE/"splits"/f"{scope}.csv"
        if path.exists():
            require(read_rows(path)==values,"Existing split changed")
        else:
            write_csv(path,values)
        selecting=[row for row in values if row["role"]=="select"]
        stress=[]
        for label in (0,1):
            pool=sorted([row for row in selecting if int(row["label"])==label],key=lambda row:digest([20261123,row["image_id"]]))
            stress.extend(pool[:128])
        path=STATE/"splits"/f"{scope}_stress.csv"
        if path.exists():
            require(read_rows(path)==stress,"Existing stress subset changed")
        else:
            write_csv(path,stress)
    protocol={"schema":"pj3-debias-v5.1-execution-20261123","plan":manifest,"plan_files":{key:file_sha256(ROOT/manifest[key]) for key in ("human_plan","base_human_plan","source_diagnosis","additional_evidence")},
              "evaluation_strategy":"corners; fixed before any v5 training, no sampling search","source_records":8000,"raw_hashes_verified":8000,
              "source_hashes_digest":digest(hashes),"historical_confirm_already_observed":True,"all_labelled_pool_historically_observed":True,
              "selection_conditions":list(SELECTION),"evaluation_dtype":"FP32, TF32 disabled","training_dtype":"BF16","total_steps":26250,"block_steps":175,"eval_steps":875,
              "NPR_B0_learning_rate":.0003,"AdamW_weight_decay":.0001,"warmup_steps":875,"minimum_lr":.000001,"gradient_clip":10,
              "content_annotation_file":"research/debias_v5/content/annotations.csv","external_pretrained_or_test_fit":False,"GPU_concurrency":1,
              "selection_order":["eligible","identity_accuracy","worst_class_recall","minimum_family_BAcc","negative_identity_BCE","earlier_step"],
              "proxy_gate":{"bacc_min":.65,"class_recall_min":.60},"no_qualified_parent_stops_innovation":True}
    if (STATE/"protocol.json").exists():
        require(load_json(STATE/"protocol.json")==protocol,"Protocol changed")
    else:
        immutable_json(STATE/"protocol.json",protocol)
    print(json.dumps({"prepared":True,"hashes_verified":8000,"scopes":list(scopes)}),flush=True)


def config_for(recipe,seed=17,scope="main",history=False,diagnostic=False,name=None):
    require(recipe in ("B0","P1","R0","R1","G1") and seed in (17,29,43),"Unknown recipe/seed")
    require(scope in ("main","proxy0","proxy2"),"Scope not yet activated")
    return {"schema":"pj3-v5.1","run_id":name or f"V5_{scope}_{recipe}_s{seed}","recipe":recipe,"model":"npr" if recipe in ("B0","P1","R0") else "resnet18",
            "seed":seed,"scope":scope,"history":bool(history or recipe=="P1"),"entry":"G" if recipe=="G1" else "B",
            "steps":4 if diagnostic else 26250,"block_steps":2 if diagnostic else 175,"eval_steps":2 if diagnostic else 875,
            "learning_rate":.0003,"weight_decay":.0001,"warmup_steps":0 if diagnostic else 875,"workers":0 if diagnostic else 4,
            "diagnostic":diagnostic,"dependencies":dependencies(),"runtime":old.legacy_v3.runtime()}


def validate(config):
    require(config==config_for(config["recipe"],config["seed"],config["scope"],config["history"],config["diagnostic"],config["run_id"]),"Frozen config differs")


class RGBTrunk(NPR):
    def forward(self,images):
        features=self.conv1(images*2/3)
        features=self.maxpool(self.relu(self.bn1(features)))
        features=self.layer2(self.layer1(features))
        return self.fc1(self.avgpool(features).flatten(1))


def replace_norm(module):
    for name,child in list(module.named_children()):
        if isinstance(child,nn.BatchNorm2d):
            setattr(module,name,nn.GroupNorm(32,child.num_features,eps=child.eps,affine=child.affine))
        else:
            replace_norm(child)


def build(config):
    if config["recipe"] in ("B0","P1"):
        return old.legacy_v3.build({"model":"npr","norm":"group32"})
    model=RGBTrunk() if config["recipe"]=="R0" else resnet18(weights=None,num_classes=1)
    replace_norm(model)
    return model


def selection_summary(metrics):
    identity=metrics["identity"]
    histories=float(np.mean([metrics[key]["balanced_accuracy"] for key in HISTORY]))
    general=float(np.mean([metrics[key]["balanced_accuracy"] for key in GENERAL]))
    worst=min(metrics[key][kind] for key in SELECTION for kind in ("real_recall","fake_recall"))
    eligible=identity["accuracy"]>=.75 and histories>=.75 and general>=.75 and worst>=.60
    return {"eligible":eligible,"identity_accuracy":identity["accuracy"],"identity_bce":identity["bce"],"history_mean_BAcc":histories,"general_mean_BAcc":general,"worst_class_recall":worst,"minimum_family_BAcc":min(histories,general)}


def rank(summary,step=0):
    if summary["eligible"]:
        return (1,summary["identity_accuracy"],summary["worst_class_recall"],summary["minimum_family_BAcc"],-summary["identity_bce"],-step)
    return (0,summary["worst_class_recall"],summary["minimum_family_BAcc"],summary["identity_accuracy"],-summary["identity_bce"],-step)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=("prepare","content","selfcheck","health","train","replay_A","run","summarize"))
    parser.add_argument("--recipe",default="B0",choices=("B0","P1","R0","R1","G1"))
    parser.add_argument("--seed",type=int,default=17)
    parser.add_argument("--scope",default="main")
    parser.add_argument("--history",action="store_true")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--health-name")
    parser.add_argument("--pause-step",type=int)
    arguments=parser.parse_args()
    if arguments.command=="prepare":
        prepare()
    elif arguments.command in ("content","selfcheck","health"):
        import debias_v5_checks as checks
        return {"content":checks.prepare_content,"selfcheck":checks.selfcheck,"health":checks.health}[arguments.command]()
    elif arguments.command=="train":
        from debias_v5_engine import train
        return train(config_for(arguments.recipe,arguments.seed,arguments.scope,arguments.history,bool(arguments.health_name),arguments.health_name),arguments.resume,arguments.pause_step)
    else:
        import debias_v5_study as study
        return {"replay_A":study.replay_A,"run":study.run,"summarize":study.summarize}[arguments.command]()
    return 0


if __name__=="__main__":
    raise SystemExit(main())

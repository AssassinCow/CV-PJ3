import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys


ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"scripts"))

import robust_v3 as legacy_v3
from baseline_v4_data import BOUNDARY, COMPRESSION, CONDITIONS, GEOMETRY, STATE, read_rows, require
from src.data import file_sha256


load_json=legacy_v3.load_json
atomic_json=legacy_v3.atomic_json
atomic_bytes=legacy_v3.atomic_bytes
immutable_json=legacy_v3.immutable_json
digest=legacy_v3.digest
now=legacy_v3.now

PROTOCOL={
    "id":"pj3_baseline_v4_20261123","scope":"diagnosis and new baseline; content-conditioned innovation deferred",
    "pretrained_weights":False,"external_images":False,"split_seed":20261123,"seeds":[17,29,43],
    "main_roles":{"fit":5600,"select":800,"calibrate":800,"confirm":800},
    "proxy_fake_dimensions":[128,256,512,1024],"proxy_real_images_each":1000,
    "proxy_inner_fit_select_calibrate":[.8,.1,.1],"proxy_is_generator_identity":False,
    "optimizer_steps":26250,"block_steps":175,"evaluation_steps":875,"batch_originals":32,"views":2,
    "entry":"q75","npr_learning_rate":.0003,"npr_weight_decay":.0001,"npr_warmup_steps":875,
    "swin_learning_rate":.0001,"swin_weight_decay":.05,"swin_warmup_steps":1750,
    "minimum_learning_rate":.000001,"gradient_clip":10,"selection_bce_tolerance":.02,
    "checkpoint_selection":"identity BCE <= minimum BCE +.02, then maximum identity Accuracy, lower BCE, earlier step",
    "geometry_conditions":list(GEOMETRY),"compression_conditions":list(COMPRESSION),"boundary_conditions":list(BOUNDARY),
    "canvas_ratios":["original",4/3,3/4,16/9,9/16],"canvas_areas":[.6,.8,1.0],"canvas_scales":[.5,.75,1.0,1.5],
    "temperature_bounds":[.25,20.0],"temperature_fit":"calibration identity BCE, shared architecture temperature before seed probability average",
    "fusion":"equal architecture probability means, threshold .5; no weight or bias search",
    "gates":{"main_identity_gain_pp":1.0,"positive_seed_directions":2,"family_regression_limit_pp":1.0,
             "condition_and_class_recall_regression_limit_pp":3.0,"proxy_mean_bacc_gain_pp":2.0,
             "proxy_nonnegative_folds":3,"proxy_max_regression_pp":3.0,"fusion_bce_not_worse_than_npr":True},
    "monitor_minutes":20,"gpu_concurrency":1,"run_timeout_hours":12,
    "test_policy":"saved predictions and fixed read-only comparison only; new prediction only after all gates; no automatic upload, test calibration or class-count matching",
    "history":"all labelled images historically observed; new randomly initialized fitting and nested role isolation do not create new external sources",
    "raw_data_mutation":False,"final_all8000_refit":False
}


def dependencies():
    paths=list(ROOT.glob("scripts/baseline_v4*.py"))
    paths.extend(ROOT/name for name in legacy_v3.dependencies())
    paths.extend((STATE/"protocol.json",*sorted((STATE/"splits").glob("*.csv"))))
    return {str(path.relative_to(ROOT)):file_sha256(path) for path in sorted(set(paths))}


def write_csv(path,rows):
    require(rows,"Empty CSV")
    stream=io.StringIO(newline="")
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(path,stream.getvalue().encode("utf-8"))


def stratum(row):
    width,height=int(row["width"]),int(row["height"])
    if int(row["label"])==1:
        return f"fake_{width}_{height}"
    longest=max(width,height)
    band=0 if longest<=384 else 1 if longest<=512 else 2 if longest<=768 else 3
    return f"real_{band}"


def take_stratified(rows,count,seed):
    require(0<count<=len(rows),"Invalid stratified target")
    buckets={}
    for row in rows:
        buckets.setdefault(stratum(row),[]).append(row)
    quotas={key:count*len(values)//len(rows) for key,values in buckets.items()}
    remainder=count-sum(quotas.values())
    ranking=sorted(buckets,key=lambda key:(-(count*len(buckets[key])%len(rows)),key))
    for key in ranking[:remainder]:
        quotas[key]+=1
    chosen=[]
    for key in sorted(buckets):
        ordered=sorted(buckets[key],key=lambda row:hashlib.sha256(f"{seed}/{row['group_id']}".encode()).hexdigest())
        chosen.extend(ordered[:quotas[key]])
    selected={row["image_id"] for row in chosen}
    require(len(selected)==count,"Split target mismatch")
    return chosen,[row for row in rows if row["image_id"] not in selected]


def prepare():
    require(not (STATE/"candidate_freeze.json").exists() or (STATE/"splits/meta.json").exists(),"Existing freeze without splits")
    rows=read_rows(ROOT/"splits/manifest.csv")
    require(len(rows)==8000 and len({row["group_id"] for row in rows})==8000,"v4 preparation expects verified singleton duplicate groups")
    original=load_json(ROOT/"analysis/data_audit/training_image_metadata.json")["records"]
    hashes={row["image_id"]:row["file_sha256"] for row in original}
    for row in rows:
        require(file_sha256(ROOT/"data"/row["image_path"])==hashes[row["image_id"]],"Original training file changed")
    output=[]
    for label in (0,1):
        remaining=[row for row in rows if int(row["label"])==label]
        for offset,role in enumerate(("select","calibrate","confirm")):
            chosen,remaining=take_stratified(remaining,400,20261123+offset)
            output.extend({**row,"role":role} for row in chosen)
        output.extend({**row,"role":"fit"} for row in remaining)
    scopes={"main":sorted(output,key=lambda row:row["image_id"])}
    remaining_real=[row for row in rows if int(row["label"])==0]
    real_parts=[]
    for fold in range(3):
        selected,remaining_real=take_stratified(remaining_real,1000,20261130+fold)
        real_parts.append(selected)
    real_parts.append(remaining_real)
    for fold,dimension in enumerate((128,256,512,1024)):
        held=real_parts[fold]+[row for row in rows if int(row["label"])==1 and int(row["width"])==dimension]
        held_ids={row["image_id"] for row in held}
        fold_rows=[{**row,"role":"confirm"} for row in held]
        for label in (0,1):
            remaining=[row for row in rows if row["image_id"] not in held_ids and int(row["label"])==label]
            target=round(len(remaining)*.1)
            for offset,role in enumerate(("select","calibrate")):
                selected,remaining=take_stratified(remaining,target,20261200+fold*2+offset)
                fold_rows.extend({**row,"role":role} for row in selected)
            fold_rows.extend({**row,"role":"fit"} for row in remaining)
        scopes[f"proxy{fold}"]=sorted(fold_rows,key=lambda row:row["image_id"])
    STATE.mkdir(parents=True,exist_ok=True)
    if (STATE/"protocol.json").exists():
        require(load_json(STATE/"protocol.json")==PROTOCOL,"Existing protocol differs")
    else:
        immutable_json(STATE/"protocol.json",PROTOCOL)
    summary={}
    for name,scope_rows in scopes.items():
        require(len(scope_rows)==8000 and len({row["image_id"] for row in scope_rows})==8000,"Split coverage differs")
        groups={row["group_id"]:row["role"] for row in scope_rows}
        require(all(groups[row["group_id"]]==row["role"] for row in scope_rows),"Duplicate groups cross roles")
        path=STATE/"splits"/f"{name}.csv"
        if path.exists():
            require(read_rows(path)==scope_rows,"Existing split differs")
        else:
            write_csv(path,scope_rows)
        summary[name]={role:{str(label):sum(row["role"]==role and int(row["label"])==label for row in scope_rows) for label in (0,1)} for role in ("fit","select","calibrate","confirm")}
    meta={"time":now(),"source_manifest_sha256":file_sha256(ROOT/"splits/manifest.csv"),"original_hashes_verified":8000,
          "scopes":summary,"main_disjoint":True,"proxy_outer_prediction_coverage":8000,
          "external_unseen_data":False,"proxy_generator_identity_known":False}
    if not (STATE/"splits/meta.json").exists():
        immutable_json(STATE/"splits/meta.json",meta)
    print(json.dumps({"prepared":True,"scopes":summary}),flush=True)


def config_for(recipe,seed=17,scope="main",diagnostic=False,name=None):
    require(recipe in ("N0","N1","S0") and seed in (17,29,43),"Invalid recipe/seed")
    return {"schema":"pj3-baseline-v4","run_id":name or f"V4_{scope}_{recipe}_s{seed}","recipe":recipe,"scope":scope,"seed":seed,
            "model":"swin_t" if recipe=="S0" else "npr","norm":"default" if recipe=="S0" else "group32",
            "learning_rate":.0001 if recipe=="S0" else .0003,"weight_decay":.05 if recipe=="S0" else .0001,
            "warmup_steps":0 if diagnostic else (1750 if recipe=="S0" else 875),
            "steps":4 if diagnostic else 26250,"block_steps":2 if diagnostic else 175,"eval_steps":2 if diagnostic else 875,
            "workers":0 if diagnostic else 4,"threads":8,"diagnostic":diagnostic,"dependencies":dependencies(),"runtime":legacy_v3.runtime()}


def validate_config(config):
    expected=config_for(config["recipe"],config["seed"],config["scope"],config["diagnostic"],config["run_id"])
    require(config==expected,"Frozen v4 runtime/source/data configuration changed")
    return config


def main():
    parser=argparse.ArgumentParser(description="Independent v4 diagnosis and baseline experiments")
    commands=parser.add_subparsers(dest="command",required=True)
    for name in ("prepare","diagnose","selfcheck","health","run","summarize","predict"):
        commands.add_parser(name)
    training=commands.add_parser("train")
    training.add_argument("--recipe",choices=("N0","N1","S0"),required=True)
    training.add_argument("--seed",type=int,default=17)
    training.add_argument("--scope",default="main")
    training.add_argument("--resume",action="store_true")
    training.add_argument("--health-name")
    training.add_argument("--pause-step",type=int)
    evaluation=commands.add_parser("evaluate")
    evaluation.add_argument("--run-id",required=True)
    evaluation.add_argument("--role",choices=("select","calibrate","confirm"),default="select")
    evaluation.add_argument("--strategy",choices=("corners","interior","multiscale"),default="corners")
    arguments=parser.parse_args()
    if arguments.command=="prepare":
        prepare()
    elif arguments.command in ("selfcheck","health"):
        from baseline_v4_checks import selfcheck,health
        (selfcheck if arguments.command=="selfcheck" else health)()
    elif arguments.command in ("train","evaluate"):
        from baseline_v4_engine import train,evaluate_run
        if arguments.command=="train":
            return train(config_for(arguments.recipe,arguments.seed,arguments.scope,bool(arguments.health_name),arguments.health_name),arguments.resume,arguments.pause_step)
        evaluate_run(arguments.run_id,arguments.role,arguments.strategy)
    else:
        from baseline_v4_study import diagnose,run,summarize,predict
        return {"diagnose":diagnose,"run":run,"summarize":summarize,"predict":predict}[arguments.command]()
    return 0


if __name__=="__main__":
    raise SystemExit(main())

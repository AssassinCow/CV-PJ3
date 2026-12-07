import collections
import contextlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional
from torch.utils.data import DataLoader

import baseline_v4 as core
from baseline_v4_data import BalancedBlocks, EvaluationDataset, TrainingDataset, actual_resize, canvas_transform, collate_evaluation, external, fixed_entry, geometry, normalize, read_rows, require, split_rows, views
from baseline_v4_engine import choose_checkpoint, evaluate_model, selected_model, setup
from canonical95 import run_lock
from src import train as legacy
from src.data import file_sha256


ROOT,STATE=core.ROOT,core.STATE


def rejected(action):
    try:
        action()
    except (RuntimeError,ValueError,FileNotFoundError):
        return True
    raise RuntimeError("Negative control was accepted")


def selfcheck():
    checks={}
    original=read_rows(ROOT/"splits/manifest.csv")
    for scope in ("main","proxy0","proxy1","proxy2","proxy3"):
        rows=read_rows(STATE/"splits"/f"{scope}.csv")
        require(len(rows)==8000 and {row["image_id"] for row in rows}=={row["image_id"] for row in original},"Split coverage")
        grouped=collections.defaultdict(set)
        for row in rows:
            grouped[row["group_id"]].add(row["role"])
        require(all(len(roles)==1 for roles in grouped.values()),"Group leakage")
        counts={role:collections.Counter(int(row["label"]) for row in rows if row["role"]==role) for role in ("fit","select","calibrate","confirm")}
        if scope=="main":
            require(counts["fit"]=={0:2800,1:2800} and all(counts[role]=={0:400,1:400} for role in ("select","calibrate","confirm")),"Main counts")
        else:
            dimension=(128,256,512,1024)[int(scope[-1])]
            require(all((row["role"]=="confirm")== (int(row["width"])==dimension) for row in rows if int(row["label"])==1),"Proxy size leakage")
            require(counts["confirm"][0]==1000,"Proxy real counts")
        checks[f"{scope}_counts"]={role:dict(count) for role,count in counts.items()}
    rows=split_rows("main","fit")
    reference=list(BalancedBlocks(rows,17,"N0",1,batches=3))
    require(reference==list(BalancedBlocks(rows,17,"N1",1,batches=3)),"N0/N1 exposure mismatch")
    for recipe in ("N0","N1","S0"):
        batches=list(BalancedBlocks(rows,17,recipe,1,batches=3))
        for batch in batches:
            for label in (0,1):
                part=batch[label*16:(label+1)*16]
                require(all(int(rows[key[0]]["label"])==label for key in part),"Unbalanced batch")
            require(collections.Counter((key[3],key[4]) for key in batch[:16])==collections.Counter((key[3],key[4]) for key in batch[16:]),"Treatment quota mismatch")
            require(collections.Counter(key[5] for key in batch[:16])==collections.Counter(key[5] for key in batch[16:]),"Canvas quota mismatch")
    checks["matched_balanced_label_symmetric_exposure"]=True
    checks["confirm_locked"]=rejected(lambda:split_rows("main","confirm"))
    checks["invalid_scope_locked"]=rejected(lambda:split_rows("test","fit"))
    checks["non_fit_training_rejected"]=rejected(lambda:TrainingDataset(split_rows("main","select"),{"recipe":"N0"}))
    malicious={**rows[0],"image_path":"dataset/test/image_0001.jpg"}
    checks["test_training_rejected"]=rejected(lambda:TrainingDataset([malicious],{"recipe":"N0","seed":17})[(0,0,0,None,1,(0,1,1))])
    pixels=np.random.default_rng(7).integers(0,256,(257,413,3),dtype=np.uint8)
    image=Image.fromarray(pixels)
    require(external(image,"down05").size==(206,128) and external(image,"up15").size==(620,386),"Actual resize dimensions")
    require(canvas_transform(image,17,1,2,(3,.6,.5)).size!=image.size,"Canvas restored accidentally")
    require(not np.array_equal(np.asarray(external(image,"jpeg85_down05")),np.asarray(external(image,"down05_jpeg85"))),"Transform order control")
    for size in ((128,128),(257,413),(64,80),(129,131),(1024,1024)):
        source=image.resize(size)
        expected=geometry(source,{"seed":17,"input_mode":"native","input_size":128})
        actual,coordinates=views(source,"N0","corners")
        require(torch.equal(actual,expected),"Legacy corner parity")
        for strategy in ("corners","interior","multiscale"):
            tensors,coordinates=views(source,"N0",strategy)
            require(1<=len(tensors)<=5 and tensors.shape[1:]==(3,128,128),"Sampling shape")
            require(len({tuple(item[:4]) for item in coordinates})==len(coordinates),"Duplicate view")
    small=next(row for row in rows if int(row["label"])==1 and int(row["width"])==128)
    padded=EvaluationDataset([small],"N0","corners")[0]
    require(padded["valid"]==1 and len(padded["images"])==5,"Masked padding")
    records=[{"step":100,"selection":{"accuracy":.8,"bce":.30}}, {"step":200,"selection":{"accuracy":.9,"bce":.34}}, {"step":300,"selection":{"accuracy":.81,"bce":.31}}]
    require(choose_checkpoint(records)["step"]==300,"NLL eligibility failed")
    records.append({"step":400,"selection":{"accuracy":.81,"bce":.31}})
    require(choose_checkpoint(records)["step"]==300,"Earlier tie failed")
    labels=[0,0,1,1]
    scores=[-3,-1,1,3]
    require(legacy.metric_values(labels,scores)["accuracy"]==1 and legacy.metric_values(labels,[-score for score in scores])["accuracy"]==0,"Evaluator negative control")
    checks["geometry_order_dedup_mask_legacy_parity_selector_negative_controls"]=True
    source=rows[0]
    path=ROOT/"data"/source["image_path"]
    before=file_sha256(path)
    for recipe in ("N0","N1","S0"):
        TrainingDataset([source],{"recipe":recipe,"seed":17})[(0,1,0,75,.5,(2,.8,.75))]
    require(file_sha256(path)==before,"Raw image mutation")
    checks["raw_data_unchanged"]=True
    core.atomic_json(STATE/"checks/selfcheck.json",{"time":core.now(),"passed":True,"dependencies":core.dependencies(),"checks":checks})
    print(json.dumps({"selfcheck":"passed","checks":checks}),flush=True)


def process_train(recipe,name,resume=False,pause=False):
    command=[sys.executable,str(ROOT/"scripts/baseline_v4.py"),"train","--recipe",recipe,"--health-name",name]
    if resume:
        command.append("--resume")
    if pause:
        command.extend(("--pause-step","2"))
    path=STATE/"checks"/f"{name}_{'resume' if resume else 'initial'}.log"
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf-8") as output:
        result=subprocess.run(command,cwd=ROOT,stdout=output,stderr=subprocess.STDOUT,timeout=600)
    require(result.returncode==(75 if pause else 0),f"Health child failed; {path}")


def health():
    records=[]
    build=core.digest(core.dependencies())[:8]
    for recipe in ("N1","S0"):
        names=[f"health_v4_{build}_{recipe}_{part}" for part in ("continuous","recovery")]
        for name in names:
            require(not (ROOT/"runs"/name).exists(),"Health name already used; inspect previous evidence")
        process_train(recipe,names[0])
        process_train(recipe,names[1],pause=True)
        process_train(recipe,names[1],resume=True)
        first=torch.load(ROOT/"runs"/names[0]/"last.pt",map_location="cpu",weights_only=False)
        second=torch.load(ROOT/"runs"/names[1]/"last.pt",map_location="cpu",weights_only=False)
        require(all(torch.equal(value,second["model"][key]) for key,value in first["model"].items()),"Resume model mismatch")
        for left,right in zip(first["records"],second["records"]):
            for field in ("step","train_loss","train_bce","train_accuracy","selection","sample_order_sha256","treatment_sha256"):
                require(left[field]==right[field],f"Resume {field} mismatch")
        with run_lock(ROOT/"research/gpu_operation"):
            setup(17)
            model,config,result=selected_model(names[0])
            selecting=[row for label in (0,1) for row in [item for item in split_rows("main","select") if int(item["label"])==label][:4]]
            metrics,predictions=evaluate_model(model,selecting,recipe)
            require(metrics["identity"]==result["selected_metrics"],"Saved best independent replay differs")
            del model
            torch.cuda.empty_cache()
        records.append({"recipe":recipe,"continuous":names[0],"recovery":names[1],"bitwise_model_equal":True,"metrics_equal":True,"saved_best_replayed":True})
    with run_lock(ROOT/"research/gpu_operation"):
        setup(17)
        model=core.legacy_v3.build({"model":"npr","norm":"group32"}).cuda()
        dataset=EvaluationDataset([row for label in (0,1) for row in [item for item in split_rows("main","fit") if int(item["label"])==label][:2]],"N0","corners")
        images=normalize(torch.stack([dataset[index]["images"][0] for index in range(4)]).cuda())
        labels=torch.tensor([0.,0.,1.,1.],device="cuda")
        optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0001)
        losses=[]
        model.train()
        torch.cuda.reset_peak_memory_stats()
        for step in range(32):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                logits=model(images).reshape(-1).float()
            loss=functional.binary_cross_entropy_with_logits(logits,labels)
            require(torch.isfinite(loss).item(),"Tiny-fit nonfinite")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),10,error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        require(np.mean(losses[-4:])<np.mean(losses[:4]),"Tiny-fit loss did not decrease")
        records.append({"recipe":"N0_tiny_fit","steps":32,"first4_loss":float(np.mean(losses[:4])),"last4_loss":float(np.mean(losses[-4:])),"peak_allocated_mb":torch.cuda.max_memory_allocated()/2**20})
        del model,optimizer
        torch.cuda.empty_cache()
    core.atomic_json(STATE/"checks/health.json",{"time":core.now(),"passed":True,"dependencies":core.dependencies(),"checks":records,"formal_training":False})
    print(json.dumps({"health":"passed","checks":records}),flush=True)


def legacy_diagnostics():
    target=STATE/"diagnosis"
    if (target/"gpu_diagnostics.json").exists():
        require(core.load_json(target/"gpu_diagnostics.json")["dependencies"]==core.dependencies(),"Stale GPU diagnosis")
        return
    rows=[row for row in read_rows(ROOT/"splits/manifest.csv") if row["split"]=="dev"]
    require(len(rows)==1200,"Historical development count")
    subset=[]
    for label in (0,1):
        pool=sorted([row for row in rows if int(row["label"])==label],key=lambda row:core.digest([20261123,row["image_id"]]))
        subset.extend(pool[:128])
    results=[]
    with run_lock(ROOT/"research/gpu_operation"):
        for recipe,run_id in (("N0","V3_npr_q75_scale_group32_js_s17"),("S0","V3_swin_t_q75_jpeg_scale_default_bce_s17")):
            setup(17)
            checkpoint_path=ROOT/"runs"/run_id/"best.pt"
            saved=torch.load(checkpoint_path,map_location="cpu",weights_only=False)
            config=core.load_json(ROOT/"runs"/run_id/"config.json")
            model=core.legacy_v3.build(config).cuda()
            model.load_state_dict(saved["model"])
            model.eval()
            state_before=legacy.state_hash(model)
            outputs=[]
            for cases,conditions in ((rows,("identity",)),(subset,("legacy_restore075","down05","up15","crop43","jpeg85_down05"))):
                dataset=EvaluationDataset(cases,recipe,"corners",conditions)
                loader=DataLoader(dataset,batch_size=8,num_workers=0,collate_fn=collate_evaluation)
                with torch.inference_mode():
                    for batch in loader:
                        images=normalize(batch["images"].cuda())
                        logits={}
                        for precision in ("fp32","bf16"):
                            context=torch.autocast("cuda",dtype=torch.bfloat16) if precision=="bf16" else contextlib.nullcontext()
                            with context:
                                logits[precision]=torch.cat([model(chunk).float().reshape(-1) for chunk in images.split(32)])
                            require(torch.isfinite(logits[precision]).all().item(),"Legacy nonfinite diagnosis")
                        offset=0
                        for item in batch["items"]:
                            row={"image_id":item["image_id"],"group_id":item["group_id"],"label":item["label"],"condition":item["condition"],"valid_views":item["valid"],"coordinates":json.dumps(item["coordinates"])}
                            for precision in logits:
                                row[precision]=float(logits[precision][offset:offset+item["valid"]].mean())
                            offset+=len(item["images"])
                            outputs.append(row)
            require(legacy.state_hash(model)==state_before,"Diagnosis changed model")
            metrics={}
            for condition in sorted({row["condition"] for row in outputs}):
                selected=[row for row in outputs if row["condition"]==condition]
                metrics[condition]={precision:legacy.metric_values([row["label"] for row in selected],[row[precision] for row in selected]) for precision in ("fp32","bf16")}
                differences=np.asarray([abs(row["fp32"]-row["bf16"]) for row in selected])
                metrics[condition]["precision_comparison"]={"label_flips":sum((row["fp32"]>=0)!=(row["bf16"]>=0) for row in selected),"mean_absolute_logit_difference":float(differences.mean()),"max_absolute_logit_difference":float(differences.max())}
            core.write_csv(target/f"legacy_{recipe}_paired_precision.csv",outputs)
            results.append({"recipe":recipe,"run_id":run_id,"checkpoint_sha256":file_sha256(checkpoint_path),"historical_development_only":True,"new_test_inference":False,"metrics":metrics})
            del model,saved
            torch.cuda.empty_cache()
    core.atomic_json(target/"gpu_diagnostics.json",{"time":core.now(),"dependencies":core.dependencies(),"models":results,"fp32_tf32":False})
    print(json.dumps({"legacy_gpu_diagnosis":"completed","models":len(results)}),flush=True)

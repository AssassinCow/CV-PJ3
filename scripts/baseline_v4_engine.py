import copy
import json
import math
import os
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional
from torch.utils.data import DataLoader

import baseline_v4 as core
from baseline_v4_data import CONDITIONS, BOUNDARY, BalancedBlocks, EvaluationDataset, TrainingDataset, collate_evaluation, collate_training, normalize, require, split_rows
from canonical95 import run_lock
from src import train as legacy
from src.data import file_sha256


ROOT,STATE=core.ROOT,core.STATE


def setup(seed):
    core.legacy_v3.setup(seed,8)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False


def choose_checkpoint(records):
    evaluated=[row for row in records if row.get("selection") is not None]
    require(evaluated,"No selected checkpoints")
    minimum=min(row["selection"]["bce"] for row in evaluated)
    eligible=[row for row in evaluated if row["selection"]["bce"]<=minimum+.02]
    return max(eligible,key=lambda row:(row["selection"]["accuracy"],-row["selection"]["bce"],-row["step"]))


def evaluate_model(model,rows,recipe,strategy="corners",conditions=("identity",),test=False,batch_images=8):
    dataset=EvaluationDataset(rows,recipe,strategy,conditions,test)
    generator=torch.Generator().manual_seed(20261123)
    loader=DataLoader(dataset,batch_size=batch_images,shuffle=False,num_workers=0,collate_fn=collate_evaluation,generator=generator)
    model.eval()
    before=legacy.state_hash(model)
    output=[]
    with torch.inference_mode():
        for batch in loader:
            images=normalize(batch["images"].to("cuda"))
            logits=torch.cat([model(chunk).float().reshape(-1) for chunk in images.split(32)])
            require(torch.isfinite(logits).all().item(),"Nonfinite v4 evaluation")
            offset=0
            for item in batch["items"]:
                count=len(item["images"])
                values=logits[offset:offset+item["valid"]].cpu().tolist()
                offset+=count
                mean=float(np.mean(values))
                output.append({"image_id":item["image_id"],"group_id":item["group_id"],"label":item["label"],
                               "condition":item["condition"],"logit":mean,"prediction":int(mean>=0),"view_count":item["valid"],
                               "view_logits":json.dumps(values,separators=(",",":")),"view_coordinates":json.dumps(item["coordinates"],separators=(",",":"))})
    require(legacy.state_hash(model)==before,"Evaluation updated model state")
    metrics={}
    for condition in conditions:
        selected=[row for row in output if row["condition"]==condition]
        require(len(selected)==len(rows) and len({row["image_id"] for row in selected})==len(rows),"Evaluation coverage differs")
        if not test:
            labels=[row["label"] for row in selected]
            values=[row["logit"] for row in selected]
            metrics[condition]=legacy.metric_values(labels,values)
            metrics[condition]["balanced_accuracy"]=(metrics[condition]["real_recall"]+metrics[condition]["fake_recall"])/2
    return metrics,output


def saved_state(config,model,optimizer,block,step,records,generator,wall,initial):
    return {"config":config,"config_sha256":core.digest(config),"model":model.state_dict(),"optimizer":optimizer.state_dict(),
            "block":block,"step":step,"records":records,"rng":legacy.rng_state(),"loader_rng":generator.get_state(),
            "wall_seconds":wall,"initial_weights_sha256":initial}


def train(config,resume=False,pause_step=None):
    core.validate_config(config)
    require(pause_step is None or config["diagnostic"],"Deliberate pause is diagnostic-only")
    directory=ROOT/"runs"/config["run_id"]
    core.legacy_v3.reject_other_gpu_jobs()
    with run_lock(ROOT/"research/gpu_operation"),run_lock(directory):
        require(not (directory/"result.json").exists(),"Completed run cannot change")
        try:
            return train_locked(config,directory,resume,pause_step)
        except BaseException as error:
            core.atomic_json(directory/"error.json",{"time":core.now(),"error":repr(error),"traceback":traceback.format_exc()})
            core.atomic_json(directory/"status.json",{"state":"failed","error":repr(error),"time":core.now()})
            raise


def train_locked(config,directory,resume,pause_step):
    setup(config["seed"])
    training=split_rows(config["scope"],"fit")
    selecting=split_rows(config["scope"],"select")
    if config["diagnostic"]:
        training=[row for label in (0,1) for row in [item for item in training if int(item["label"])==label][:16]]
        selecting=[row for label in (0,1) for row in [item for item in selecting if int(item["label"])==label][:4]]
    model=core.legacy_v3.build(config).to("cuda")
    initial=legacy.state_hash(model)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config["learning_rate"],weight_decay=config["weight_decay"])
    generator=torch.Generator().manual_seed(config["seed"]+10000)
    block_start,step,wall_offset,records=0,0,0.0,[]
    if resume:
        saved=torch.load(directory/"last.pt",map_location="cpu",weights_only=False)
        require(saved["config"]==config and saved["initial_weights_sha256"]==initial,"Recovery identity differs")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        legacy.restore_rng(saved["rng"])
        generator.set_state(saved["loader_rng"])
        block_start,step,wall_offset,records=saved["block"],saved["step"],saved["wall_seconds"],saved["records"]
        core.atomic_bytes(directory/"metrics.jsonl",("".join(json.dumps(row)+"\n" for row in records)).encode())
    else:
        require(not (directory/"config.json").exists(),"Existing run needs explicit resume")
        core.immutable_json(directory/"config.json",config)
        core.immutable_json(directory/"environment.json",{"time":core.now(),"parameters":sum(parameter.numel() for parameter in model.parameters()),
                            "initial_weights_sha256":initial,"fit_images":len(training),"select_images":len(selecting),"pretrained_weights":None,
                            "device":torch.cuda.get_device_name(0),"runtime":config["runtime"]})
        for name,checksum in config["dependencies"].items():
            require(file_sha256(ROOT/name)==checksum,"Source changed before snapshot")
            core.atomic_bytes(directory/"source_snapshot"/name,(ROOT/name).read_bytes())
    sampler=BalancedBlocks(training,config["seed"],config["recipe"],0,config["block_steps"])
    loader=DataLoader(TrainingDataset(training,config),batch_sampler=sampler,num_workers=config["workers"],
                      persistent_workers=config["workers"]>0,pin_memory=True,collate_fn=collate_training,generator=generator)
    start=time.monotonic()
    last_status=0
    blocks=config["steps"]//config["block_steps"]
    print(json.dumps({"event":"start","run_id":config["run_id"],"resume_step":step}),flush=True)
    for block in range(block_start,blocks):
        sampler.block=block
        model.train()
        totals={"bce":0.0,"js":0.0,"loss":0.0,"correct":0,"images":0}
        block_started=time.monotonic()
        seen=set()
        js_weight=0 if config["recipe"]=="S0" else .5*min(1,max(0,(block+1-5)/10))
        for batch in loader:
            if step<config["warmup_steps"]:
                rate=config["learning_rate"]*(step+1)/config["warmup_steps"]
            else:
                progress=(step-config["warmup_steps"])/max(1,config["steps"]-config["warmup_steps"])
                rate=.000001+.5*(config["learning_rate"]-.000001)*(1+math.cos(math.pi*progress))
            for group in optimizer.param_groups:
                group["lr"]=rate
            images=batch["images"].to("cuda",non_blocking=True)
            labels=batch["labels"].to("cuda",non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                logits=model(normalize(images.flatten(0,1))).reshape(len(labels),2).float()
            bce=functional.binary_cross_entropy_with_logits(logits,labels[:,None].expand_as(logits))
            js=core.legacy_v3.js_divergence(logits) if config["recipe"]!="S0" else torch.zeros((),device="cuda")
            loss=bce+js_weight*js
            require(torch.isfinite(loss).item(),"Nonfinite training loss")
            loss.backward()
            gradient=torch.nn.utils.clip_grad_norm_(model.parameters(),10,error_if_nonfinite=True)
            optimizer.step()
            step+=1
            count=len(labels)
            for name,value in (("bce",bce),("js",js),("loss",loss)):
                totals[name]+=float(value.detach())*count
            totals["images"]+=count
            totals["correct"]+=int(((logits.detach().mean(1)>=0)==labels.bool()).sum())
            seen.update(batch["image_ids"])
            if time.monotonic()-last_status>60:
                core.atomic_json(directory/"status.json",{"state":"running","phase":"train","run_id":config["run_id"],"step":step,
                                 "total_steps":config["steps"],"loss":float(loss.detach()),"gradient_norm":float(gradient),"pid":os.getpid(),"time":core.now()})
                last_status=time.monotonic()
        selection=None
        if step%config["eval_steps"]==0 or step==config["steps"]:
            core.atomic_json(directory/"status.json",{"state":"running","phase":"validation","step":step,"pid":os.getpid(),"time":core.now()})
            metrics,predictions=evaluate_model(model,selecting,config["recipe"])
            selection=metrics["identity"]
            checkpoint=directory/"checkpoints"/f"step_{step:06d}.pt"
            checkpoint.parent.mkdir(parents=True,exist_ok=True)
            legacy.atomic_checkpoint(checkpoint,{"config":config,"config_sha256":core.digest(config),"model":model.state_dict(),"step":step,"selection":selection})
            core.write_csv(checkpoint.with_suffix(".csv"),predictions)
        wall=wall_offset+time.monotonic()-start
        record={"block":block+1,"step":step,"time":core.now(),"train_bce":totals["bce"]/totals["images"],
                "train_js":totals["js"]/totals["images"],"train_loss":totals["loss"]/totals["images"],"train_accuracy":totals["correct"]/totals["images"],
                "train_images":totals["images"],"train_views":2*totals["images"],"unique_images":len(seen),"learning_rate":rate,
                "js_weight":js_weight,"selection":selection,"block_seconds":time.monotonic()-block_started,"wall_seconds":wall,**sampler.fingerprints()}
        records.append(record)
        legacy.atomic_checkpoint(directory/"last.pt",saved_state(config,model,optimizer,block+1,step,records,generator,wall,initial))
        core.atomic_bytes(directory/"metrics.jsonl",("".join(json.dumps(row)+"\n" for row in records)).encode())
        core.atomic_json(directory/"status.json",{"state":"running","phase":"block_complete","step":step,"block":block+1,"selection":selection,"time":core.now(),"pid":os.getpid()})
        print(json.dumps(record),flush=True)
        if pause_step==step:
            core.atomic_json(directory/"status.json",{"state":"diagnostic_paused","step":step})
            return 75
    selected=choose_checkpoint(records)
    candidates=[row for row in records if row["selection"] is not None]
    accuracy_best=max(candidates,key=lambda row:(row["selection"]["accuracy"],-row["selection"]["bce"],-row["step"]))
    nll_best=min(candidates,key=lambda row:(row["selection"]["bce"],row["step"]))
    selected_path=directory/"checkpoints"/f"step_{selected['step']:06d}.pt"
    result={"state":"completed","time":core.now(),"run_id":config["run_id"],"config_sha256":core.digest(config),"dependencies":core.dependencies(),
            "step":step,"selected_step":selected["step"],"selected_metrics":selected["selection"],"checkpoint_sha256":file_sha256(selected_path),
            "accuracy_best_step":accuracy_best["step"],"minimum_bce_step":nll_best["step"],"wall_seconds":wall_offset+time.monotonic()-start,
            "fit_images":len(training),"select_images":len(selecting),"calibration_or_confirmation_used_for_training":False}
    core.validate_config(config)
    core.immutable_json(directory/"result.json",result)
    core.atomic_json(directory/"status.json",result)
    print(json.dumps({"event":"completed",**result}),flush=True)
    return 0


def selected_model(run_id):
    directory=ROOT/"runs"/run_id
    config=core.validate_config(core.load_json(directory/"config.json"))
    result=core.load_json(directory/"result.json")
    path=directory/"checkpoints"/f"step_{result['selected_step']:06d}.pt"
    require(file_sha256(path)==result["checkpoint_sha256"],"Selected checkpoint changed")
    checkpoint=torch.load(path,map_location="cpu",weights_only=False)
    require(checkpoint["config"]==config and checkpoint["step"]==result["selected_step"],"Checkpoint identity differs")
    model=core.legacy_v3.build(config).to("cuda")
    model.load_state_dict(checkpoint["model"])
    return model,config,result


def evaluate_run(run_id,role="select",strategy="corners"):
    directory=ROOT/"runs"/run_id
    config=core.validate_config(core.load_json(directory/"config.json"))
    rows=split_rows(config["scope"],role,role=="confirm")
    if role=="confirm":
        frozen=core.load_json(STATE/"candidate_freeze.json")
        require(run_id in frozen["evaluation_run_ids"],"Confirmation run not frozen")
    target=STATE/"evaluations"/run_id/role/strategy
    if (target/"receipt.json").exists():
        receipt=core.load_json(target/"receipt.json")
        require(receipt["dependencies"]==core.dependencies(),"Evaluation implementation changed")
        require(all(file_sha256(target/name)==value for name,value in receipt["files"].items()),"Evaluation files changed")
        return
    core.legacy_v3.reject_other_gpu_jobs()
    with run_lock(ROOT/"research/gpu_operation"):
        setup(config["seed"])
        model,config,result=selected_model(run_id)
        conditions=("identity",) if role=="calibrate" else (*CONDITIONS,*BOUNDARY) if role=="confirm" else CONDITIONS
        metrics,predictions=evaluate_model(model,rows,config["recipe"],strategy,conditions)
        core.write_csv(target/"predictions.csv",predictions)
        core.atomic_json(target/"summary.json",{"metrics":metrics,"checkpoint_sha256":result["checkpoint_sha256"],"role":role,
                         "strategy":strategy,"FP32":True,"model_state_unchanged":True,"time":core.now()})
        core.immutable_json(target/"receipt.json",{"dependencies":core.dependencies(),"files":{name:file_sha256(target/name) for name in ("predictions.csv","summary.json")}})

import gzip
import json
import math
import os
import time
import traceback

import numpy as np
import torch
from torch.nn import functional
from torch.utils.data import DataLoader

import debias_v5 as core
from debias_v5_data import CachedEvaluation,TreatmentBlocks,TrainingDataset,collate_training,evaluation_items,normalize,prepare_cache,require,split_rows
from baseline_v4_engine import setup
from canonical95 import run_lock
from src import train as legacy
from src.data import file_sha256


ROOT,STATE=core.ROOT,core.STATE


def evaluate(model,cache_directory):
    dataset=CachedEvaluation(cache_directory)
    generator=torch.Generator().manual_seed(20261123)
    loader=DataLoader(dataset,batch_size=8,num_workers=0,shuffle=False,generator=generator)
    model.eval()
    initial=legacy.state_hash(model)
    output=[]
    with torch.inference_mode():
        for images,indices in loader:
            batch,slots=images.shape[:2]
            images=normalize(images.flatten(0,1).cuda())
            values=torch.cat([model(chunk).float().reshape(-1) for chunk in images.split(32)]).reshape(batch,slots).cpu().numpy()
            require(np.isfinite(values).all(),"Nonfinite evaluation")
            for index,logits in zip(indices.tolist(),values):
                item=dataset.items[index]
                valid=logits[:item["valid"]].astype(float)
                mean=float(valid.mean())
                output.append({"image_id":item["image_id"],"group_id":item["group_id"],"label":item["label"],"condition":item["condition"],
                               "logit":mean,"prediction":int(mean>=0),"view_count":item["valid"],"view_logits":json.dumps(valid.tolist()),
                               "coordinates":json.dumps(item["coordinates"]),"entry_trace":json.dumps(item["trace"]),"source_width":item["source_width"],"source_height":item["source_height"]})
    require(legacy.state_hash(model)==initial,"Evaluation modified weights")
    metrics={}
    for condition in sorted({row["condition"] for row in output}):
        rows=[row for row in output if row["condition"]==condition]
        require(len(rows)==len({row["image_id"] for row in rows}),"Duplicate evaluation IDs")
        metrics[condition]=legacy.metric_values([row["label"] for row in rows],[row["logit"] for row in rows])
        metrics[condition]["balanced_accuracy"]=(metrics[condition]["real_recall"]+metrics[condition]["fake_recall"])/2
    return metrics,output


def frozen_state(config,model,optimizer,block,step,records,generator,wall,initial):
    return {"config":config,"config_sha256":core.digest(config),"model":model.state_dict(),"optimizer":optimizer.state_dict(),"block":block,"step":step,
            "records":records,"rng":legacy.rng_state(),"loader_rng":generator.get_state(),"wall_seconds":wall,"initial_weights_sha256":initial}


def diagnostic_rows(rows,count):
    return [row for label in (0,1) for row in [item for item in rows if int(item["label"])==label][:count]]


def train(config,resume=False,pause_step=None):
    core.validate(config)
    require(pause_step is None or config["diagnostic"],"Pause is diagnostic only")
    directory=ROOT/"runs"/config["run_id"]
    require(not (directory/"result.json").exists(),"Completed model is immutable")
    core.old.legacy_v3.reject_other_gpu_jobs()
    with run_lock(ROOT/"research/gpu_operation"),run_lock(directory):
        try:
            return train_locked(config,directory,resume,pause_step)
        except BaseException as error:
            core.atomic_json(directory/"status.json",{"state":"failed","time":core.now(),"error":repr(error),"traceback":traceback.format_exc()})
            raise


def train_locked(config,directory,resume,pause_step):
    setup(config["seed"])
    training=split_rows(config["scope"],"fit")
    items=evaluation_items(config["scope"])
    if config["diagnostic"]:
        training=diagnostic_rows(training,16)
        chosen={row["image_id"] for row in diagnostic_rows(split_rows(config["scope"],"select"),4)}
        items=[item for item in items if item[0]["image_id"] in chosen and item[1]=="identity"]
        items.extend((row,condition) for row,ignored in list(items) for condition in core.HISTORY+core.GENERAL)
    cache=prepare_cache(config["scope"],config["entry"],items)
    model=core.build(config).cuda()
    initial=legacy.state_hash(model)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config["learning_rate"],weight_decay=config["weight_decay"])
    generator=torch.Generator().manual_seed(config["seed"]+10000)
    first_block,step,wall_offset,records=0,0,0.,[]
    if resume:
        checkpoint=torch.load(directory/"last.pt",map_location="cpu",weights_only=False)
        require(checkpoint["config"]==config and checkpoint["initial_weights_sha256"]==initial,"Resume identity differs")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        legacy.restore_rng(checkpoint["rng"])
        generator.set_state(checkpoint["loader_rng"])
        first_block,step,wall_offset,records=checkpoint["block"],checkpoint["step"],checkpoint["wall_seconds"],checkpoint["records"]
        core.atomic_bytes(directory/"metrics.jsonl",("".join(json.dumps(row)+"\n" for row in records)).encode())
        del checkpoint
    else:
        require(not (directory/"config.json").exists(),"Existing run requires resume")
        core.immutable_json(directory/"config.json",config)
        core.immutable_json(directory/"environment.json",{"time":core.now(),"parameters":sum(value.numel() for value in model.parameters()),"initial_weights_sha256":initial,
                            "fit_images":len(training),"select_images":len({row["image_id"] for row,condition in items if condition=="identity"}),
                            "device":torch.cuda.get_device_name(0),"runtime":config["runtime"],"pretrained_weights":False,"evaluation_cache":str(cache.relative_to(ROOT))})
        for name,checksum in config["dependencies"].items():
            require(file_sha256(ROOT/name)==checksum,"Source changed before snapshot")
            core.atomic_bytes(directory/"source_snapshot"/name,(ROOT/name).read_bytes())
    sampler=TreatmentBlocks(training,config["seed"],0,config["block_steps"],config["history"])
    loader=DataLoader(TrainingDataset(training,config),batch_sampler=sampler,num_workers=config["workers"],persistent_workers=config["workers"]>0,
                      pin_memory=True,collate_fn=collate_training,generator=generator)
    start=time.monotonic()
    last_status=0.
    print(json.dumps({"event":"start","run_id":config["run_id"],"resume_step":step,"cache":str(cache.relative_to(ROOT))}),flush=True)
    for block in range(first_block,config["steps"]//config["block_steps"]):
        sampler.block=block
        model.train()
        totals={name:0. for name in ("bce","js","loss","correct","images","history_originals","entry_MAE_real","entry_MAE_fake","entry_MAE_real_count","entry_MAE_fake_count")}
        seen=set()
        trace=[]
        js_weight=.5*min(1,max(0,(block+1-5)/10))
        block_start=time.monotonic()
        for batch in loader:
            if step<config["warmup_steps"]:
                rate=config["learning_rate"]*(step+1)/config["warmup_steps"]
            else:
                progress=(step-config["warmup_steps"])/max(1,config["steps"]-config["warmup_steps"])
                rate=.000001+.5*(config["learning_rate"]-.000001)*(1+math.cos(math.pi*progress))
            for group in optimizer.param_groups:
                group["lr"]=rate
            images=batch["images"].cuda(non_blocking=True)
            labels=batch["labels"].cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                logits=model(normalize(images.flatten(0,1))).reshape(len(labels),2).float()
            bce=functional.binary_cross_entropy_with_logits(logits,labels[:,None].expand_as(logits))
            js=core.old.legacy_v3.js_divergence(logits)
            loss=bce+js_weight*js
            require(torch.isfinite(loss).item(),"Nonfinite loss")
            loss.backward()
            gradient=torch.nn.utils.clip_grad_norm_(model.parameters(),10,error_if_nonfinite=True)
            optimizer.step()
            step+=1
            count=len(labels)
            for name,value in (("bce",bce),("js",js),("loss",loss)):
                totals[name]+=float(value.detach())*count
            totals["correct"]+=int(((logits.detach().mean(1)>=0)==labels.bool()).sum())
            totals["images"]+=count
            seen.update(batch["image_ids"])
            trace.extend(batch["trace"])
            for item in batch["trace"]:
                name="real" if item["label"]==0 else "fake"
                totals[f"entry_MAE_{name}"]+=sum(item["MAE"])
                totals[f"entry_MAE_{name}_count"]+=len(item["MAE"])
                totals["history_originals"]+=int(item["history_J75"] and item["view"]=="anchor")
            if time.monotonic()-last_status>60:
                core.atomic_json(directory/"status.json",{"state":"running","phase":"train","step":step,"total_steps":config["steps"],"loss":float(loss.detach()),"gradient_norm":float(gradient),"pid":os.getpid(),"time":core.now()})
                last_status=time.monotonic()
        selected=None
        metrics=None
        if step%config["eval_steps"]==0 or step==config["steps"]:
            core.atomic_json(directory/"status.json",{"state":"running","phase":"validation","step":step,"pid":os.getpid(),"time":core.now()})
            metrics,predictions=evaluate(model,cache)
            selected=core.selection_summary(metrics)
            path=directory/"checkpoints"/f"step_{step:06d}.pt"
            path.parent.mkdir(parents=True,exist_ok=True)
            legacy.atomic_checkpoint(path,{"config":config,"model":model.state_dict(),"step":step,"metrics":metrics,"selection":selected})
            core.write_csv(path.with_suffix(".csv"),predictions)
        trace_path=directory/"processing_traces"/f"block_{block+1:03d}.jsonl.gz"
        core.atomic_bytes(trace_path,gzip.compress(("".join(json.dumps(row,separators=(",",":"))+"\n" for row in trace)).encode(),mtime=0))
        wall=wall_offset+time.monotonic()-start
        record={"block":block+1,"step":step,"time":core.now(),"train_bce":totals["bce"]/totals["images"],"train_js":totals["js"]/totals["images"],
                "train_loss":totals["loss"]/totals["images"],"train_accuracy":totals["correct"]/totals["images"],"train_images":int(totals["images"]),"train_views":int(totals["images"])*2,
                "unique_images":len(seen),"history_originals":int(totals["history_originals"]),"entry_MAE_real":totals["entry_MAE_real"]/totals["entry_MAE_real_count"],
                "entry_MAE_fake":totals["entry_MAE_fake"]/totals["entry_MAE_fake_count"],"learning_rate":rate,"js_weight":js_weight,"selection":selected,"metrics":metrics,
                "processing_trace_sha256":file_sha256(trace_path),"block_seconds":time.monotonic()-block_start,"wall_seconds":wall,"peak_allocated_MB":torch.cuda.max_memory_allocated()/2**20,**sampler.fingerprints()}
        records.append(record)
        legacy.atomic_checkpoint(directory/"last.pt",frozen_state(config,model,optimizer,block+1,step,records,generator,wall,initial))
        core.atomic_bytes(directory/"metrics.jsonl",("".join(json.dumps(row)+"\n" for row in records)).encode())
        core.atomic_json(directory/"status.json",{"state":"running","phase":"block_complete","step":step,"block":block+1,"selection":selected,"time":core.now(),"pid":os.getpid()})
        print(json.dumps(record),flush=True)
        if pause_step==step:
            core.atomic_json(directory/"status.json",{"state":"diagnostic_paused","step":step})
            return 75
    evaluated=[row for row in records if row["selection"] is not None]
    selected=max(evaluated,key=lambda row:core.rank(row["selection"],row["step"]))
    path=directory/"checkpoints"/f"step_{selected['step']:06d}.pt"
    result={"state":"completed","time":core.now(),"run_id":config["run_id"],"step":step,"selected_step":selected["step"],"selection":selected["selection"],"metrics":selected["metrics"],
            "checkpoint_sha256":file_sha256(path),"initial_weights_sha256":initial,"dependencies":core.dependencies(),"config_sha256":core.digest(config),"wall_seconds":wall,
            "fit_images":len(training),"new_test_fitting":False,"calibration_or_confirmation_for_selection":False}
    core.validate(config)
    core.immutable_json(directory/"result.json",result)
    core.atomic_json(directory/"status.json",result)
    print(json.dumps({"event":"completed","run_id":config["run_id"],"selected_step":result["selected_step"],"selection":result["selection"]}),flush=True)
    return 0


def load_run(run_id,step=None):
    directory=ROOT/"runs"/run_id
    config=core.load_json(directory/"config.json")
    core.validate(config)
    result=core.load_json(directory/"result.json")
    step=result["selected_step"] if step is None else step
    path=directory/"checkpoints"/f"step_{step:06d}.pt"
    if step==result["selected_step"]:
        require(file_sha256(path)==result["checkpoint_sha256"],"Selected weights changed")
    checkpoint=torch.load(path,map_location="cpu",weights_only=False)
    require(checkpoint["config"]==config and checkpoint["step"]==step,"Checkpoint identity differs")
    model=core.build(config).cuda()
    model.load_state_dict(checkpoint["model"])
    return model,config,result

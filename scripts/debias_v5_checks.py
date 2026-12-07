import collections
import io
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image,ImageDraw
import torch

import debias_v5 as core
from debias_v5_data import TreatmentBlocks,TrainingDataset,external_transform,input_views,read_rows,require,split_rows
from baseline_v4_data import BalancedBlocks,TrainingDataset as OldTraining
from canonical95 import run_lock
from src import train as legacy


ROOT,STATE=core.ROOT,core.STATE


def prepare_content():
    rows=read_rows(STATE/"splits/main.csv")
    selected=[row for row in rows if row["role"]=="select"]
    for label in (0,1):
        fitting=sorted([row for row in rows if row["role"]=="fit" and int(row["label"])==label],key=lambda row:core.digest([20261124,row["image_id"]]))
        selected.extend(fitting[:200])
    selected=sorted(selected,key=lambda row:core.digest([20261124,"blind",row["image_id"]]))
    require(len(selected)==1200 and len({row["image_id"] for row in selected})==1200,"Content sample mismatch")
    mapping=[]
    for start in range(0,len(selected),40):
        canvas=Image.new("RGB",(1100,1480),"white")
        draw=ImageDraw.Draw(canvas)
        for offset,row in enumerate(selected[start:start+40]):
            alias=f"K{start+offset+1:04d}"
            with Image.open(ROOT/"data"/row["image_path"]) as source:
                image=source.convert("RGB")
            image.thumbnail((214,158))
            horizontal=offset%5*220
            vertical=offset//5*185
            canvas.paste(image,(horizontal+(214-image.width)//2,vertical))
            draw.text((horizontal+4,vertical+163),alias,fill="black")
            mapping.append({"alias":alias,"sheet":start//40+1,"slot":offset+1,"image_id":row["image_id"],"role":row["role"],"label":row["label"],"image_path":row["image_path"]})
        stream=io.BytesIO()
        canvas.save(stream,format="PNG")
        core.atomic_bytes(STATE/"content/sheets"/f"sheet_{start//40+1:02d}.png",stream.getvalue())
    path=STATE/"content/mapping.csv"
    if path.exists():
        require(read_rows(path)==[{key:str(value) for key,value in row.items()} for row in mapping],"Existing content sample changed")
    else:
        core.write_csv(path,mapping)
    print(json.dumps({"content_sheets":30,"images":1200,"labels_and_predictions_hidden":True}),flush=True)


def reject(action):
    try:
        action()
    except (RuntimeError,ValueError):
        return True
    raise RuntimeError("Negative control failed")


def selfcheck():
    checks={}
    checks["test_scope_rejected"]=reject(lambda:split_rows("test","fit"))
    checks["confirmation_locked"]=reject(lambda:split_rows("main","confirm"))
    checks["nonfit_training_rejected"]=reject(lambda:TrainingDataset(split_rows("main","select"),{"recipe":"B0"}))
    rows=split_rows("main","fit")
    for scope in ("main","proxy0","proxy2"):
        values=read_rows(STATE/"splits"/f"{scope}.csv")
        require(len(values)==8000 and len({row["image_id"] for row in values})==8000,"Split coverage mismatch")
        groups=collections.defaultdict(set)
        for row in values:
            groups[row["group_id"]].add(row["role"])
        require(all(len(roles)==1 for roles in groups.values()),"Group leakage")
        stress=read_rows(STATE/"splits"/f"{scope}_stress.csv")
        require(len(stress)==256 and collections.Counter(row["label"] for row in stress)=={"0":128,"1":128},"Stress balance mismatch")
    old=list(BalancedBlocks(rows,17,"N0",3,batches=4))
    new=list(TreatmentBlocks(rows,17,3,batches=4,history=False))
    require([[key[:6] for key in batch] for batch in new]==old,"Matched old treatment order")
    first=next(row for row in rows if row["label"]=="0" and min(int(row["width"]),int(row["height"]))>=128)
    small=next(row for row in rows if min(int(row["width"]),int(row["height"]))<128)
    data=OldTraining([first,small],{"recipe":"N0","seed":17})
    new_data=TrainingDataset([first,small],{"entry":"A","seed":17})
    for index in (0,1):
        for block in (0,1,7):
            for scale in (1.,.75,.5):
                key=(index,block,0,None,scale,(0,1.,1.))
                require(torch.equal(data[key]["images"],new_data[(*key,False)]["images"]),"Legacy tensor mismatch")
    for batch in TreatmentBlocks(rows,17,4,batches=5,history=True):
        quotas=[]
        for label in (0,1):
            part=batch[label*16:(label+1)*16]
            require(all(int(rows[key[0]]["label"])==label for key in part),"Class quota differs")
            require(sum(key[-1] for key in part)==8,"History quota differs")
            quotas.append(collections.Counter((key[4],key[-1]) for key in part))
        require(quotas[0]==quotas[1],"Joint class history/scale quotas differ")
    checks["matched_legacy_tensors_orders_and_joint_quotas"]=True
    image=Image.fromarray(np.random.default_rng(17).integers(0,256,(331,487,3),dtype=np.uint8))
    for training in (False,True):
        first,coordinates,trace=input_views(image,"A",17,3,5,training)
        second,other_coordinates,other_trace=input_views(image,"B",17,3,5,training)
        require(coordinates==other_coordinates and trace["flipped"]==other_trace["flipped"],"Raw content coordinates differ")
        require(not torch.equal(first,second),"Ordering control has no effect")
    small_image=image.resize((83,94))
    for training in (False,True):
        first,coordinates,trace=input_views(small_image,"A",training=training)
        second,other_coordinates,other_trace=input_views(small_image,"B",training=training)
        require(torch.equal(first,second) and other_trace["exception"],"Small exception differs")
    changed=external_transform(image,"H75_shift")
    require(changed.size==(image.width-3,image.height-5),"History shift resizes content")
    metrics={key:{"accuracy":.8,"balanced_accuracy":.8,"real_recall":.8,"fake_recall":.8,"bce":.4} for key in core.SELECTION}
    require(core.selection_summary(metrics)["eligible"],"Eligibility control failed")
    metrics["H75_shift"]["fake_recall"]=.59
    require(not core.selection_summary(metrics)["eligible"],"Failure condition hidden in mean")
    checks["raw_regions_lowres_exception_history_shift_selector"]=True
    from baseline_v4_engine import setup
    setup(17)
    first_model=core.build({"recipe":"B0"})
    first_hash=legacy.state_hash(first_model)
    setup(17)
    second_model=core.build({"recipe":"R0"})
    require(legacy.state_hash(second_model)==first_hash,"RGB control initial weights differ")
    checks["NPR_RGB_same_parameters_and_initialization"]=True
    core.atomic_json(STATE/"checks/selfcheck.json",{"time":core.now(),"dependencies":core.dependencies(),"passed":True,"checks":checks})
    print(json.dumps({"selfcheck":"passed","checks":checks}),flush=True)


def health_child(recipe,name,resume=False,pause=False):
    command=[sys.executable,str(ROOT/"scripts/debias_v5.py"),"train","--recipe",recipe,"--health-name",name]
    if resume:
        command.append("--resume")
    if pause:
        command.extend(("--pause-step","2"))
    path=STATE/"checks"/f"{name}_{'resume' if resume else 'start'}.log"
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf-8") as stream:
        result=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=900)
    require(result.returncode==(75 if pause else 0),f"Health failed: {path}")


def health():
    from debias_v5_engine import evaluate,load_run,setup
    from debias_v5_data import prepare_cache
    build=core.digest(core.dependencies())[:8]
    records=[]
    for recipe in ("B0","G1"):
        names=[f"health_v5_{build}_{recipe}_{part}" for part in ("continuous","recovery")]
        require(all(not (ROOT/"runs"/name).exists() for name in names),"Health identity exists; inspect previous result")
        health_child(recipe,names[0])
        health_child(recipe,names[1],pause=True)
        health_child(recipe,names[1],resume=True)
        first=torch.load(ROOT/"runs"/names[0]/"last.pt",map_location="cpu",weights_only=False)
        second=torch.load(ROOT/"runs"/names[1]/"last.pt",map_location="cpu",weights_only=False)
        require(all(torch.equal(value,second["model"][key]) for key,value in first["model"].items()),"Resume model is not bitwise equal")
        for left,right in zip(first["records"],second["records"]):
            for key in ("train_bce","train_js","train_loss","selection","metrics","sample_order_sha256","legacy_treatment_sha256","history_treatment_sha256"):
                require(left[key]==right[key],f"Resume {key} differs")
        with run_lock(ROOT/"research/gpu_operation"):
            setup(17)
            model,config,result=load_run(names[0])
            environment=core.load_json(ROOT/"runs"/names[0]/"environment.json")
            metrics,predictions=evaluate(model,ROOT/environment["evaluation_cache"])
            require(metrics==result["metrics"],"Saved selected checkpoint replay differs")
            del model
            torch.cuda.empty_cache()
        records.append({"recipe":recipe,"continuous":names[0],"recovery":names[1],"bitwise_equal":True,"saved_selected_replayed":True})
        del first,second
    with run_lock(ROOT/"research/gpu_operation"):
        import time
        from torch.nn import functional
        from debias_v5_data import normalize
        for recipe in ("B0","R0","R1","G1"):
            setup(17)
            model=core.build({"recipe":recipe}).cuda().train()
            size=256 if recipe=="G1" else 128
            images=torch.rand(4,3,size,size,device="cuda")
            labels=torch.tensor([0.,0.,1.,1.],device="cuda")
            optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0001)
            losses=[]
            start=time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            for step in range(100 if recipe in ("R1","G1") else 32):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    logits=model(normalize(images)).reshape(-1).float()
                loss=functional.binary_cross_entropy_with_logits(logits,labels)
                require(torch.isfinite(loss).item(),"Health nonfinite")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),10,error_if_nonfinite=True)
                optimizer.step()
                losses.append(float(loss.detach()))
            require(np.mean(losses[-4:])<np.mean(losses[:4]),"Fixed tiny batch not learned")
            records.append({"recipe":recipe,"tiny_fit_steps":len(losses),"first_loss_mean4":float(np.mean(losses[:4])),"last_loss_mean4":float(np.mean(losses[-4:])),"seconds":time.monotonic()-start,"peak_allocated_MB":torch.cuda.max_memory_allocated()/2**20,"batch_originals":4,"full_batch_throughput_estimate":False})
            del model,optimizer
            torch.cuda.empty_cache()
    core.atomic_json(STATE/"checks/health.json",{"time":core.now(),"dependencies":core.dependencies(),"passed":True,"checks":records})
    print(json.dumps({"health":"passed","checks":records}),flush=True)

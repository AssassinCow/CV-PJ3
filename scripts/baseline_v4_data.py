import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, Sampler

from robust_v3_data import fixed_entry, geometry, jpeg, normalize, resize_restore
from src.data import sample_rng, to_tensor


ROOT=Path(__file__).resolve().parents[1]
STATE=ROOT/"research/baseline_v4"
GEOMETRY=("down05","up15","crop43","crop34")
COMPRESSION=("jpeg65","jpeg85","jpeg95","down05_jpeg85","jpeg85_down05")
BOUNDARY=("lanczos0625_webp80","jpeg90_crop169_jpeg70")
CONDITIONS=("identity",*GEOMETRY,*COMPRESSION)
STRATEGIES=("corners","interior","multiscale")


def require(condition,message):
    if not condition:
        raise RuntimeError(message)


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as handle:
        return list(csv.DictReader(handle))


def split_rows(scope,role,allow_confirm=False):
    require(scope in ("main","proxy0","proxy1","proxy2","proxy3"),"Invalid v4 scope")
    require(role in ("fit","select","calibrate","confirm"),"Invalid v4 role")
    if role=="confirm":
        require(allow_confirm and (STATE/"candidate_freeze.json").exists(),"Confirmation requires frozen candidate")
    rows=[row for row in read_rows(STATE/"splits"/f"{scope}.csv") if row["role"]==role]
    require(rows and {int(row["label"]) for row in rows}=={0,1},"Empty or one-class role")
    return rows


def crop_ratio(image,ratio,area=1.0,random=None):
    if image.width/image.height>ratio:
        width,height=image.height*ratio,image.height
    else:
        width,height=image.width,image.width/ratio
    width=max(1,min(image.width,round(width*math.sqrt(area))))
    height=max(1,min(image.height,round(height*math.sqrt(area))))
    left=(image.width-width)//2 if random is None else int(random.integers(image.width-width+1))
    top=(image.height-height)//2 if random is None else int(random.integers(image.height-height+1))
    return image.crop((left,top,left+width,top+height))


def actual_resize(image,factor,resampling=Image.Resampling.BILINEAR):
    return image.resize(tuple(max(1,round(value*factor)) for value in image.size),resampling)


def canvas_transform(image,seed,block,index,treatment):
    ratio_index,area,factor=treatment
    random=sample_rng(seed,block,index,541)
    ratios=(image.width/image.height,4/3,3/4,16/9,9/16)
    image=crop_ratio(image,ratios[ratio_index],area,random)
    return actual_resize(image,factor)


def external(image,condition):
    if condition=="identity":
        return image
    if condition=="down05":
        return actual_resize(image,.5)
    if condition=="up15":
        return actual_resize(image,1.5,Image.Resampling.BICUBIC)
    if condition in ("crop43","crop34"):
        return crop_ratio(image,4/3 if condition=="crop43" else 3/4)
    if condition.startswith("jpeg") and condition[4:].isdigit():
        return jpeg(image,int(condition[4:]))
    if condition=="down05_jpeg85":
        return jpeg(actual_resize(image,.5),85)
    if condition=="jpeg85_down05":
        return actual_resize(jpeg(image,85),.5)
    if condition=="lanczos0625_webp80":
        import io
        with io.BytesIO() as buffer:
            actual_resize(image,.625,Image.Resampling.LANCZOS).save(buffer,format="WEBP",quality=80,method=4)
            buffer.seek(0)
            with Image.open(buffer) as source:
                return source.convert("RGB")
    if condition=="jpeg90_crop169_jpeg70":
        return jpeg(crop_ratio(jpeg(image,90),16/9),70)
    raise ValueError(condition)


def padded_image(image,size=128):
    if min(image.size)<size:
        factor=size/min(image.size)
        return image.resize((max(size,math.ceil(image.width*factor)),max(size,math.ceil(image.height*factor))),Image.Resampling.BILINEAR)
    return image


def views(image,recipe,strategy="corners"):
    if recipe=="S0":
        return to_tensor(image.resize((256,256),Image.Resampling.BILINEAR))[None],[[0,0,image.width,image.height,"global"]]
    require(strategy in STRATEGIES,"Unknown v4 sampling")
    native=padded_image(image)
    specifications=[]
    if strategy=="multiscale":
        specifications.append((native,.5,.5,"native"))
        factor=256/min(image.size)
        scaled=image.resize((max(256,round(image.width*factor)),max(256,round(image.height*factor))),Image.Resampling.BILINEAR)
        specifications.extend((scaled,horizontal,vertical,"short256") for horizontal,vertical in ((.25,.25),(.75,.25),(.25,.75),(.75,.75)))
    else:
        positions=((.5,.5),(0,0),(1,0),(0,1),(1,1)) if strategy=="corners" else ((.5,.5),(.25,.25),(.75,.25),(.25,.75),(.75,.75))
        specifications=[(native,horizontal,vertical,"native") for horizontal,vertical in positions]
    tensors,coordinates=[],[]
    seen=set()
    for source,horizontal,vertical,scale_name in specifications:
        left=(source.width-128)//2 if horizontal==.5 else round((source.width-128)*horizontal)
        top=(source.height-128)//2 if vertical==.5 else round((source.height-128)*vertical)
        identity=(source.size,left,top)
        if identity in seen:
            continue
        seen.add(identity)
        tensors.append(to_tensor(source.crop((left,top,left+128,top+128))))
        coordinates.append([left,top,source.width,source.height,scale_name])
    return torch.stack(tensors),coordinates


class BalancedBlocks(Sampler):
    def __init__(self,rows,seed,recipe,block,batches=175):
        self.rows,self.seed,self.recipe,self.block,self.batches=rows,seed,recipe,block,batches
        self.indices=[np.asarray([index for index,row in enumerate(rows) if int(row["label"])==label]) for label in (0,1)]
        require(all(len(indices)>0 for indices in self.indices),"Both fitting classes required")

    def __len__(self):
        return self.batches

    def __iter__(self):
        needed=self.batches*16
        random=sample_rng(self.seed,self.block,0,101)
        orders=[]
        for indices in self.indices:
            pieces=[]
            count=0
            while count<needed:
                piece=random.permutation(indices)
                pieces.append(piece)
                count+=len(piece)
            orders.append(np.concatenate(pieces)[:needed])
        qualities=(None,75,85,95) if self.recipe=="S0" else (None,)*4
        treatments=[(quality,scale) for quality in qualities for scale in (1.0,1.0,.75,.5)]
        for batch_index in range(self.batches):
            canvas_random=sample_rng(self.seed,self.block,batch_index,540)
            canvas=[(int(canvas_random.integers(5)),float(canvas_random.choice((.6,.8,1.0))),float(canvas_random.choice((.5,.75,1.0,1.5)))) for position in range(16)]
            output=[]
            for label in (0,1):
                treatment_order=sample_rng(self.seed,self.block,batch_index,4300+label).permutation(16)
                canvas_order=sample_rng(self.seed,self.block,batch_index,550+label).permutation(16)
                for position,index in enumerate(orders[label][batch_index*16:(batch_index+1)*16]):
                    quality,scale=treatments[int(treatment_order[position])]
                    output.append((int(index),self.block,batch_index,quality,scale,canvas[int(canvas_order[position])]))
            yield output

    def fingerprints(self):
        batches=list(self)
        return {"sample_order_sha256":hashlib.sha256(json.dumps([[key[0] for key in batch] for batch in batches]).encode()).hexdigest(),
                "treatment_sha256":hashlib.sha256(json.dumps(batches).encode()).hexdigest(),
                "unique_images":len({key[0] for batch in batches for key in batch})}


class TrainingDataset(Dataset):
    def __init__(self,rows,config):
        require(rows and all(row["role"]=="fit" for row in rows),"Non-fitting training rows")
        self.rows,self.config=rows,config

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,key):
        index,block,batch_index,quality,scale,canvas=key
        row=self.rows[index]
        path=(ROOT/"data"/row["image_path"]).resolve()
        require(path.is_relative_to((ROOT/"data/dataset/train").resolve()),"Non-training image path")
        with Image.open(path) as source:
            image=source.convert("RGB")
        if self.config["recipe"]=="N1":
            image=canvas_transform(image,self.config["seed"],block,index,canvas)
        geometry_config={"seed":self.config["seed"],"input_size":256 if self.config["recipe"]=="S0" else 128,
                         "input_mode":"global" if self.config["recipe"]=="S0" else "native"}
        anchor=geometry(fixed_entry(image,"q75"),geometry_config,True,block,index)[0]
        if quality is None and scale==1:
            strong=anchor.clone()
        else:
            changed=resize_restore(image,scale)
            if quality is not None:
                changed=jpeg(changed,quality)
            strong=geometry(fixed_entry(changed,"q75"),geometry_config,True,block,index)[0]
        return {"images":torch.stack((anchor,strong)),"label":int(row["label"]),"image_id":row["image_id"]}


def collate_training(items):
    return {"images":torch.stack([item["images"] for item in items]),"labels":torch.tensor([item["label"] for item in items],dtype=torch.float32),
            "image_ids":[item["image_id"] for item in items]}


class EvaluationDataset(Dataset):
    def __init__(self,rows,recipe,strategy,conditions=("identity",),test=False):
        self.rows,self.recipe,self.strategy,self.conditions,self.test=rows,recipe,strategy,conditions,test
        require(rows and all(condition in (*CONDITIONS,*BOUNDARY,"legacy_restore075") for condition in conditions),"Invalid evaluation conditions")

    def __len__(self):
        return len(self.rows)*len(self.conditions)

    def __getitem__(self,key):
        condition_index,index=divmod(key,len(self.rows))
        row,condition=self.rows[index],self.conditions[condition_index]
        path=(ROOT/"data"/row["image_path"]).resolve()
        allowed=(ROOT/"data/dataset"/("test" if self.test else "train")).resolve()
        require(path.is_relative_to(allowed),"Evaluation image outside declared root")
        with Image.open(path) as source:
            image=source.convert("RGB")
        image=resize_restore(image,.75) if condition=="legacy_restore075" else external(image,condition)
        tensors,coordinates=views(fixed_entry(image,"q75"),self.recipe,self.strategy)
        valid=len(tensors)
        if self.recipe!="S0" and valid<5:
            tensors=torch.cat((tensors,tensors[:1].repeat(5-valid,1,1,1)))
        return {"images":tensors,"valid":valid,"coordinates":coordinates,"image_id":row["image_id"],
                "label":int(row.get("label",-1)),"group_id":row.get("group_id",row["image_id"]),"condition":condition}


def collate_evaluation(items):
    images=torch.cat([item["images"] for item in items])
    owners=[]
    valid=[]
    for index,item in enumerate(items):
        owners.extend([index]*len(item["images"]))
        valid.extend([1]*item["valid"]+[0]*(len(item["images"])-item["valid"]))
    return {"images":images,"owners":torch.tensor(owners),"valid":torch.tensor(valid,dtype=torch.bool),"items":items}

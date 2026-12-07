import csv
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from baseline_v4_data import BalancedBlocks,external,read_rows,require,views
from robust_v3_data import fixed_entry,geometry,jpeg,normalize,resize_restore
from src.data import sample_rng,to_tensor


ROOT=Path(__file__).resolve().parents[1]
STATE=ROOT/"research/debias_v5"
HISTORY=("H75","H75_shift")
GENERAL=("jpeg85","down05","down05_jpeg85","jpeg85_down05")
SELECTION=("identity",*HISTORY,*GENERAL)
BOUNDARY=("jpeg60","jpeg90","bicubic0625","webp82","resize0625_jpeg90","jpeg90_resize0625","jpeg90_crop169_jpeg70","H70","H80")


def split_rows(scope,role,allow_confirm=False):
    require(role in ("fit","select","calibrate","confirm"),"Invalid role")
    require(scope in ("main","proxy0","proxy2","source0","source1","source2","source3","source4"),"Invalid v5 scope")
    if role=="confirm":
        require(allow_confirm and (STATE/"final_freeze.json").exists(),"Confirmation needs final candidate freeze")
    path=STATE/"splits"/f"{scope}.csv"
    rows=[row for row in read_rows(path) if row["role"]==role]
    require(rows and {int(row["label"]) for row in rows}=={0,1},"Both classes required")
    return rows


def image_path(row):
    path=(ROOT/"data"/row["image_path"]).resolve()
    require(path.is_relative_to((ROOT/"data/dataset/train").resolve()),"Only labelled training images permitted")
    return path


def external_transform(image,condition):
    if condition in SELECTION:
        if condition.startswith("H75"):
            changed=jpeg(image,75)
            return changed.crop((3,5,changed.width,changed.height)) if condition=="H75_shift" else changed
        return external(image,condition)
    if condition in ("H70","H80"):
        return jpeg(image,int(condition[1:]))
    if condition=="jpeg90_crop169_jpeg70":
        return external(image,condition)
    if condition in ("jpeg60","jpeg90"):
        return jpeg(image,int(condition[4:]))
    if condition.startswith("bicubic0625") or condition.startswith("resize0625"):
        changed=image.resize((max(1,round(image.width*.625)),max(1,round(image.height*.625))),Image.Resampling.BICUBIC)
        return jpeg(changed,90) if condition=="resize0625_jpeg90" else changed
    if condition=="jpeg90_resize0625":
        return external_transform(jpeg(image,90),"bicubic0625")
    if condition=="webp82":
        stream=io.BytesIO()
        image.save(stream,format="WEBP",quality=82,method=4)
        stream.seek(0)
        with Image.open(stream) as source:
            return source.convert("RGB")
    raise ValueError(condition)


def trace_geometry(image,seed,block,index,training):
    random=sample_rng(seed,block,index,11)
    flipped=bool(training and random.random()<.5)
    working=image.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flipped else image
    upsampled=min(working.size)<128
    if upsampled:
        factor=128/min(working.size)
        working=working.resize((max(128,math.ceil(working.width*factor)),max(128,math.ceil(working.height*factor))),Image.Resampling.BILINEAR)
    if training:
        left=int(random.integers(working.width-128+1))
        top=int(random.integers(working.height-128+1))
        coordinates=[[left,top,working.width,working.height,"native"]]
        tensors=torch.stack([to_tensor(working.crop((left,top,left+128,top+128)))])
    else:
        tensors,coordinates=views(working,"N0","corners")
    return working,tensors,coordinates,flipped,upsampled


def input_views(image,entry,seed=17,block=0,index=0,training=False):
    require(entry in ("A","B","G"),"Unknown entry")
    if entry=="G":
        random=sample_rng(seed,block,index,11)
        flipped=bool(training and random.random()<.5)
        working=image.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flipped else image
        raw=to_tensor(working.resize((256,256),Image.Resampling.BILINEAR))
        encoded=to_tensor(fixed_entry(working.resize((256,256),Image.Resampling.BILINEAR),"q75"))
        return encoded[None],[[0,0,image.width,image.height,"global256"]],{"flipped":flipped,"upsampled":min(image.size)<256,"source_width":image.width,"source_height":image.height,"MAE":[float((raw-encoded).abs().mean())],"exception":False,"entry":"G"}
    working,raw,coordinates,flipped,upsampled=trace_geometry(image,seed,block,index,training)
    exception=upsampled
    if entry=="A" or exception:
        tensors=geometry(fixed_entry(image,"q75"),{"seed":seed,"input_size":128,"input_mode":"native"},training,block,index)
    else:
        tensors=torch.stack([to_tensor(fixed_entry(working.crop((left,top,left+128,top+128)),"q75")) for left,top,width,height,name in coordinates])
    changes=(raw-tensors).abs().flatten(1).mean(1).tolist()
    return tensors,coordinates,{"flipped":flipped,"upsampled":upsampled,"source_width":image.width,"source_height":image.height,"MAE":changes,"exception":exception,"entry":"A" if exception else entry}


class TreatmentBlocks(BalancedBlocks):
    def __init__(self,rows,seed,block,batches=175,history=False):
        super().__init__(rows,seed,"N0",block,batches)
        self.history=history

    def __iter__(self):
        for batch_index,batch in enumerate(super().__iter__()):
            histories={}
            for label in (0,1):
                grouped={scale:[position for position,key in enumerate(batch[label*16:(label+1)*16]) if key[4]==scale] for scale in (1.,.75,.5)}
                random=sample_rng(self.seed,self.block,batch_index,601+label)
                for scale,positions in grouped.items():
                    ordered=random.permutation(positions)
                    for offset,position in enumerate(ordered):
                        histories[label*16+int(position)]=bool(self.history and offset<len(positions)//2)
            yield [(*key,histories[position]) for position,key in enumerate(batch)]

    def fingerprints(self):
        batches=list(self)
        legacy=[list(key[:6]) for batch in batches for key in batch]
        return {"sample_order_sha256":hashlib.sha256(json.dumps([[key[0] for key in batch] for batch in batches]).encode()).hexdigest(),
                "legacy_treatment_sha256":hashlib.sha256(json.dumps([legacy[start:start+32] for start in range(0,len(legacy),32)]).encode()).hexdigest(),
                "history_treatment_sha256":hashlib.sha256(json.dumps(batches).encode()).hexdigest(),"unique_images":len({key[0] for batch in batches for key in batch})}


class TrainingDataset(Dataset):
    def __init__(self,rows,config):
        require(rows and all(row["role"]=="fit" for row in rows),"Training requires fit only")
        self.rows,self.config=rows,config

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,key):
        index,block,batch_index,quality,scale,canvas,history=key
        row=self.rows[index]
        with Image.open(image_path(row)) as source:
            image=source.convert("RGB")
        if history:
            image=jpeg(image,75)
        tensors,coordinates,trace=input_views(image,self.config["entry"],self.config["seed"],block,index,True)
        anchor=tensors[0]
        trace_rows=[{"image_id":row["image_id"],"label":int(row["label"]),"block":block,"batch":batch_index,"view":"anchor","history_J75":history,"restore_scale":1.,"coordinates":coordinates,**trace}]
        if scale==1.:
            strong=anchor.clone()
            trace_rows.append({**trace_rows[0],"view":"strong"})
        else:
            tensors,strong_coordinates,strong_trace=input_views(resize_restore(image,scale),self.config["entry"],self.config["seed"],block,index,True)
            strong=tensors[0]
            trace_rows.append({"image_id":row["image_id"],"label":int(row["label"]),"block":block,"batch":batch_index,"view":"strong","history_J75":history,"restore_scale":scale,"coordinates":strong_coordinates,**strong_trace})
        return {"images":torch.stack((anchor,strong)),"label":int(row["label"]),"image_id":row["image_id"],"trace":trace_rows}


def collate_training(items):
    return {"images":torch.stack([item["images"] for item in items]),"labels":torch.tensor([item["label"] for item in items],dtype=torch.float32),
            "image_ids":[item["image_id"] for item in items],"trace":[row for item in items for row in item["trace"]]}


def evaluation_items(scope,role="select",matrix=True,allow_confirm=False):
    rows=split_rows(scope,role,allow_confirm)
    if not matrix:
        return [(row,"identity") for row in rows]
    chosen=set(row["image_id"] for row in read_rows(STATE/"splits"/f"{scope}_stress.csv"))
    return [(row,condition) for condition in SELECTION for row in rows if condition=="identity" or row["image_id"] in chosen]


class CachedEvaluation(Dataset):
    def __init__(self,directory):
        self.directory=Path(directory)
        self.items=json.loads((self.directory/"items.json").read_text(encoding="utf-8"))
        self._pixels=None

    def __len__(self):
        return len(self.items)

    def __getitem__(self,index):
        if self._pixels is None:
            self._pixels=np.load(self.directory/"pixels.npy",mmap_mode="r")
        return torch.from_numpy(self._pixels[index].copy()).float().div_(255),index


def prepare_cache(scope,entry,items):
    import baseline_v4 as core
    from src.data import file_sha256
    identity={"scope":scope,"entry":entry,"items":[[row["image_id"],condition] for row,condition in items],"data_source_sha256":file_sha256(Path(__file__))}
    directory=STATE/"evaluation_cache"/core.digest(identity)[:16]
    receipt=directory/"receipt.json"
    if receipt.exists():
        require(core.load_json(receipt)["identity"]==identity,"Evaluation cache identity mismatch")
        return directory
    directory.mkdir(parents=True,exist_ok=True)
    slots,size=(1,256) if entry=="G" else (5,128)
    pixels=np.lib.format.open_memmap(directory/"pixels.npy",mode="w+",dtype=np.uint8,shape=(len(items),slots,3,size,size))
    metadata=[]
    for index,(row,condition) in enumerate(items):
        with Image.open(image_path(row)) as source:
            image=source.convert("RGB")
        changed=external_transform(image,condition)
        tensors,coordinates,trace=input_views(changed,entry)
        valid=len(tensors)
        if valid<slots:
            tensors=torch.cat((tensors,tensors[:1].repeat(slots-valid,1,1,1)))
        pixels[index]=tensors.mul(255).round().to(torch.uint8).numpy()
        metadata.append({"image_id":row["image_id"],"group_id":row["group_id"],"label":int(row["label"]),"condition":condition,
                         "valid":valid,"coordinates":coordinates,"source_width":image.width,"source_height":image.height,"trace":trace})
    pixels.flush()
    del pixels
    core.atomic_json(directory/"items.json",metadata)
    core.immutable_json(receipt,{"identity":identity,"pixels_sha256":file_sha256(directory/"pixels.npy"),"items_sha256":file_sha256(directory/"items.json")})
    return directory

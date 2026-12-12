import gc
import hashlib
import platform
import time

import numpy as np
import PIL
import psutil
import torch
from torch import nn
from torch.nn import functional as F

from local_bag_v26 import common as c
from local_bag_v26.data import TrainingBags, Sampler, loader, collate, native_indices, panel_path, ticket, transform
from local_bag_v26.models import make, optimizer_for, grid_patches
from local_bag_v26.training import train_step


def identity():
    roles = {name: c.role(name) for name in ('fit6800','select600','cal600')}
    for name, n in (('fit6800',6800),('select600',600),('cal600',600)):
        rr = roles[name]
        c.require(len(rr) == len({r['image_id'] for r in rr}) == n, 'role identity '+name)
        c.require(sum(int(r['label']) for r in rr) == n//2, 'role balance')
    for a,b in (('fit6800','select600'),('fit6800','cal600'),('select600','cal600')):
        for key in ('image_id','group_id'):
            c.require({r[key] for r in roles[a]}.isdisjoint(r[key] for r in roles[b]), 'role overlap '+key)
    official = c.read_rows(c.ROOT/'data/versions/ai_detection_20261125/train_labels.csv')
    labels = {r['image_id']:int(r['label']) for r in official}
    for rr in roles.values():
        c.require(all(labels[r['image_id']]==int(r['label']) for r in rr), 'official labels mismatch')
    array = np.load(c.NATIVE, mmap_mode='r')
    c.require(array.shape == (8000,512,512,3) and array.dtype == np.uint8, 'native shape')
    mapping = native_indices()
    for row in roles['fit6800'][:8]+roles['fit6800'][-8:]:
        c.require(hashlib.sha256(b'RGB:512x512:'+array[mapping[row['image_id']]].tobytes()).hexdigest()==row['pixel_sha256'], 'native mapping mismatch')
    cache_checks=[]
    for condition in c.CONDITIONS:
        path=panel_path('select600',condition)
        receipt=c.load(path.with_suffix('.json'))
        pixels=np.load(path,mmap_mode='r')
        digest=hashlib.sha256()
        for start in range(0,600,32):
            digest.update(np.ascontiguousarray(pixels[start:start+32]).tobytes())
        c.require(digest.hexdigest()==receipt['pixel_sha256'],'panel pixel hash')
        cache_checks.append({'condition':condition,'pixel_sha256':digest.hexdigest(),'path':str(path)})
        del pixels
    dataset=TrainingBags(roles['fit6800'])
    keys=next(iter(Sampler(roles['fit6800'])))
    items=[dataset[key] for key in keys]
    batch=collate(items)
    for pair in range(16):
        a,b=batch['metadata'][pair*2:pair*2+2]
        c.require(a['label']==0 and b['label']==1 and a['ticket']==b['ticket'], 'asymmetric ticket')
    c.require(torch.equal(items[0]['images'],dataset[keys[0]]['images']),'nondeterministic patches')
    index,step,pair=keys[0]
    full=transform(array[mapping[roles['fit6800'][index]['image_id']]],ticket(step,pair))
    for j,(y,x) in enumerate(ticket(step,pair)['coordinates_yx']):
        c.require(np.array_equal(items[0]['images'][j].permute(1,2,0).numpy(),full[y:y+128,x:x+128]),'crop pixels altered')
    encoded=torch.arange(512*512).reshape(1,1,512,512).expand(1,3,512,512)
    patches=grid_patches(encoded)
    for j in range(16):
        y,x=divmod(j,4)
        c.require(torch.equal(patches[0,j],encoded[0,:,y*128:(y+1)*128,x*128:(x+1)*128]),'grid ordering')
    # Pure objective check: average logits before BCE; never average per-patch losses.
    values=torch.tensor([[-2.,2.,4.,0.]],requires_grad=True)
    target=torch.tensor([.975])
    loss=F.binary_cross_entropy_with_logits(values.mean(1),target)
    loss.backward()
    expected=(torch.sigmoid(values.detach().mean())-.975)/4
    c.require(torch.allclose(values.grad,torch.full_like(values,expected)),'bag gradient not distributed correctly')
    native_hash=c.sha(c.NATIVE)
    c.require(native_hash==c.load(c.ROOT/'research/competition_update_20261125/rgb_cache.json')['cache_sha256'],'native cache hash mismatch')
    c.save(c.STATE/'checks/identity.json',{'passed':True,'role_counts':{k:len(v) for k,v in roles.items()},
        'role_hashes':{k:c.sha(c.ROLE_SOURCE/(k+'.csv')) for k in roles},'cache_checks':cache_checks,
        'native_cache_sha256':native_hash,'official_training_labels_verified':8000,
        'deterministic_augmentation':True,'paired_class_tickets':True,'crop_is_exact_no_resize':True,
        'grid_order_verified':True,'bag_loss_gradient_verified':True,'no_test_pixels_read':True})
    return batch


def gpu_trial(batch,micro):
    model=optimizer=None
    try:
        c.setup()
        model=make().cuda()
        optimizer=optimizer_for(model)
        torch.cuda.reset_peak_memory_stats()
        # First update is warm-up; timing is subsequent two updates.
        first=train_step(model,optimizer,batch,0,micro)
        torch.cuda.synchronize()
        start=time.perf_counter()
        train_step(model,optimizer,batch,1,micro)
        train_step(model,optimizer,batch,2,micro)
        torch.cuda.synchronize()
        elapsed=(time.perf_counter()-start)/2
        free,total=torch.cuda.mem_get_info()
        return {'passed':free>=512*1024**2,'microbatch':micro,'seconds_per_update':elapsed,
            'parameters':sum(p.numel() for p in model.parameters()),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
            'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'free_bytes':free,'engineering_updates':3,
            'first_objective':first['objective'],'first_stem_gradient':first['stem_gradient']}
    except torch.cuda.OutOfMemoryError as exc:
        return {'passed':False,'microbatch':micro,'reason':'CUDA_OOM','error':str(exc)[:400],'engineering_updates_at_most':3}
    finally:
        del model,optimizer
        gc.collect()
        torch.cuda.empty_cache()


def runtime(batch,micro):
    c.setup()
    model=make().cuda()
    opt=optimizer_for(model)
    train_step(model,opt,batch,399,micro)
    path=c.STATE/'engineering/runtime_resume.pt'
    c.checkpoint(path,{'model':c.cpu_state(model),'optimizer':opt.state_dict(),'rng':c.rng_state()})
    train_step(model,opt,batch,400,micro)
    expected=c.cpu_state(model)
    saved=torch.load(path,map_location='cpu',weights_only=False)
    model.load_state_dict(saved['model'])
    opt.load_state_dict(saved['optimizer'])
    c.restore_rng(saved['rng'])
    train_step(model,opt,batch,400,micro)
    replay=c.cpu_state(model)
    c.require(all(torch.equal(expected[k],replay[k]) for k in expected),'next optimizer update differs after resume')
    model.eval()
    images=batch['images'][:4].cuda().float()/255
    with torch.inference_mode():
        a=model(images)
        b=model(images)
        patch=model.patch_logits(images.flatten(0,1)).reshape(4,4)
        c.require(torch.equal(a,b),'fixed eval not deterministic')
        c.require(torch.equal(a,patch.mean(1)),'bag mean differs from explicit patch mean')
    c.save(c.STATE/'checks/runtime.json',{'passed':True,'resume_all_state_tensors_exact':len(expected),
        'fixed_evaluation_repeat_exact':True,'patch_logit_mean_exact':True,'engineering_updates':3,
        'not_formal_training':True,'resume_checkpoint_sha256':c.sha(path)})
    del model,opt,saved,expected,replay
    gc.collect()
    torch.cuda.empty_cache()


def throughput(workers):
    dataset=TrainingBags(c.role('fit6800'))
    batches=loader(dataset,sampler=Sampler(dataset.rows,steps=16),workers=workers)
    started=time.perf_counter()
    warm=None
    for i,batch in enumerate(batches):
        if i==3:
            warm=time.perf_counter()
    elapsed=time.perf_counter()-warm
    result={'workers':workers,'steady_images_per_second':12*32/elapsed,'seconds_per_batch':elapsed/12,
            'total_seconds':time.perf_counter()-started,'available_RAM_bytes':psutil.virtual_memory().available}
    del batches,dataset
    gc.collect()
    return result


def run():
    if (c.STATE/'checks/preflight.json').exists():
        c.require(c.load(c.STATE/'checks/preflight.json')['passed'],'cached preflight failed')
        return
    c.setup()
    c.status('preflight_identity')
    batch=identity()
    trials=[]
    chosen=None
    for micro in (32,16,8):
        c.status('preflight_GPU_trial',microbatch=micro)
        trial=gpu_trial(batch,micro)
        trials.append(trial)
        c.save(c.STATE/'checks/GPU_trials.json',trials)
        c.status('preflight_GPU_result',**trial)
        if trial['passed']:
            chosen=trial
            break
    c.require(chosen is not None,'no viable configuration')
    timings=[]
    for workers in (2,4):
        c.status('preflight_loader',workers=workers)
        measured=throughput(workers)
        timings.append(measured)
        c.save(c.STATE/'checks/loader_trials.json',timings)
        c.status('preflight_loader_result',**measured)
    adequate=[t for t in timings if t['seconds_per_batch']<=chosen['seconds_per_update']*.8]
    selected=min(adequate,key=lambda t:t['workers']) if adequate else max(timings,key=lambda t:t['steady_images_per_second'])
    c.status('preflight_runtime')
    runtime(batch,chosen['microbatch'])
    c.save(c.STATE/'checks/preflight.json',{'passed':True,'microbatch':chosen['microbatch'],'workers':selected['workers'],
        'GPU_trial':chosen,'loader_trial':selected,'estimated_training_seconds':chosen['seconds_per_update']*c.UPDATES,
        'formal_updates':0,'time':c.now(),'environment':{'python':__import__('sys').executable,'torch':torch.__version__,
        'numpy':np.__version__,'Pillow':PIL.__version__,'GPU':torch.cuda.get_device_name(0),'platform':platform.platform()}})
    c.save(c.STATE/'checks/engineering_ledger.json',{'GPU_trials':trials,'runtime_updates':3,
        'formal_initialization_will_be_reset':True,'formal_updates':0})
    c.status('preflight_complete',microbatch=chosen['microbatch'],workers=selected['workers'],
             estimated_training_seconds=chosen['seconds_per_update']*c.UPDATES)

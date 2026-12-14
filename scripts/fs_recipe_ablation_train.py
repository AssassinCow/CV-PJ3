"""Run three fixed-checkpoint, single-factor F_S recipe ablations."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import psutil
import time
import traceback

import torch
from torch.nn import functional as F
from torch.utils.data import RandomSampler

from scripts import v34_train as parent
from scripts.cross_scale_v28.data import loader, role, training_loader as historical_loader

c, ROOT = parent.c, parent.ROOT
STUDY = ROOT / 'research/fs_recipe_ablation'
CONTRACT = STUDY / 'training_contract.json'
VARIANTS = ('A4_JPEG_ONLY','A5_RANDOM_MICRO','A6_CENTER224')
BLOCKS, STEPS, MICRO = parent.BLOCKS, parent.STEPS, 8
SEED, SIZE, PARAMETERS = 17, 224, 126289
old, original_step, _, io = c.legacy()
from hypotheses_v16.runner import microbatch_order
from src.data import sample_rng


def folder(variant):
    c.require(variant in VARIANTS, 'Unknown ablation')
    return ROOT/'runs'/f'FS_ABL_{variant}_s17'


def checkpoint(variant, block):
    return folder(variant)/'checkpoints'/'raw'/f'block{block:03d}.pt'


def event(stage, **fields):
    record = {'stage':stage,'time':io.now(),'pid':os.getpid(),**fields}
    c.save(STUDY/'status.json',record)
    with (STUDY/'events.jsonl').open('a',encoding='utf8') as out:
        out.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
    print(json.dumps(record,ensure_ascii=False,allow_nan=False),flush=True)


def jpeg_ticket(ticket):
    return (*ticket[:5], 'direct', 512, ticket[7]) if ticket[5] in ('pre','mid') else ticket


def crop_origin(ticket):
    index,cycle,position = ticket[:3]
    rng = sample_rng(SEED,cycle,index,36224+position)
    return tuple(int(v) for v in rng.integers(0,513-SIZE,size=2))


class TrainingImages(old.TrainingImages):
    def __init__(self,members,variant):
        super().__init__(members,'F_S')
        self.variant = variant

    def __getitem__(self,ticket):
        used = jpeg_ticket(ticket) if self.variant == VARIANTS[0] else ticket
        row = super().__getitem__(used)
        if self.variant == VARIANTS[2]:
            y,x = crop_origin(ticket)
            row['images'] = row['images'][:,y:y+SIZE,x:x+SIZE].contiguous()
        return {**row,'source_chain':ticket[5],'source_scale':ticket[6]}


def training_loader(variant, workers):
    members = role('fit6800')
    sampling = old.Sampler(members,'F_S')
    return sampling,loader(TrainingImages(members,variant),sampler=sampling,workers=workers)


def randomized_order(step):
    generator = torch.Generator().manual_seed(170036000+step)
    return list(RandomSampler(range(32),generator=generator))


def train_step(model, optimizer, batch, step, variant):
    if variant != VARIANTS[1]:
        stats = original_step(model,optimizer,batch,step,microbatch=MICRO)
        return stats,microbatch_order(batch['labels'])
    # Keep the legacy forward, reduction, AMP, schedule and update cadence.
    model.train()
    for group in optimizer.param_groups:
        group['lr'] = old.rate_for(step)
    optimizer.zero_grad(set_to_none=True)
    order = randomized_order(step)
    targets = batch['labels']
    outputs = torch.empty_like(targets)
    loss_total = 0.
    for offset in range(0,len(order),MICRO):
        indices = order[offset:offset+MICRO]
        inputs = torch.stack([batch['images'][i] for i in indices]).cuda(non_blocking=True)
        labels = targets[indices].cuda(non_blocking=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits = old.forward(model,inputs).float()
            loss = F.binary_cross_entropy_with_logits(logits,labels,reduction='sum') / len(targets)
        c.require(bool(torch.isfinite(loss)),'Nonfinite ablation loss')
        loss.backward()
        loss_total += float(loss.detach())
        outputs[indices] = logits.detach().cpu()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(),10,error_if_nonfinite=True)
    optimizer.step()
    return {'hard_BCE':loss_total,'logits':outputs,'gradient':float(grad)},order


def source_snapshot():
    paths = [Path(__file__),ROOT/'scripts/v34_train.py',ROOT/'scripts/cross_scale_v28/common.py',
             ROOT/'scripts/cross_scale_v28/data.py',ROOT/'scripts/hypotheses_v16/runner.py',
             ROOT/'scripts/hypotheses_v16/common.py',ROOT/'scripts/domain_v15/common.py',
             ROOT/'scripts/architecture_methods_models_v1.py',ROOT/'src/data.py',
             parent.CONTRACT,ROOT/'AGENTS.md',*(c.ROLES/f'{name}.csv' for name in ('fit6800','select600','cal600'))]
    return {str(path.relative_to(ROOT)):c.sha(path) for path in paths}


def verify():
    contract = c.load(CONTRACT)
    c.require(contract['sources'] == source_snapshot(),'Frozen training sources differ')
    return contract


def preflight():
    if CONTRACT.exists():
        return verify()
    c.require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'CUDA/BF16 unavailable')
    event('preflight')
    _,native_loader = historical_loader({'workers':0})
    native = next(iter(native_loader))
    source_hash = hashlib.sha256(torch.stack(native['images']).numpy().tobytes()).hexdigest()
    c.require(source_hash == c.load(parent.STUDY/'preflight.json')['first_batch_pixel_sha256'],
              'Historical source pixels differ')
    records = []
    for variant in VARIANTS:
        sample,batches = training_loader(variant,0)
        tickets = next(iter(sample))
        batch = next(iter(batches))
        c.require(native['image_ids'] == batch['image_ids'] and torch.equal(native['labels'],batch['labels'])
                  and native['condition'] == batch['condition'],'Matched sample or JPEG quality differs')
        c.require(native['chain'] == batch['source_chain'] and native['scale'] == batch['source_scale'],
                  'Matched source processing differs')
        if variant == VARIANTS[0]:
            for i,ticket in enumerate(tickets):
                expected = native['images'][i] if ticket[5] in ('raw','direct') else batches.dataset.__getitem__(jpeg_ticket(ticket))['images']
                torch.testing.assert_close(batch['images'][i],expected,rtol=0,atol=0)
            c.require(Counter(batch['chain']) == {'raw':12,'direct':20},'JPEG-only quota differs')
        elif variant == VARIANTS[1]:
            c.require(all(torch.equal(x,y) for x,y in zip(native['images'],batch['images'],strict=True)),
                      'Random BN changed input pixels')
        else:
            for i,ticket in enumerate(tickets):
                y,x = crop_origin(ticket)
                torch.testing.assert_close(batch['images'][i],native['images'][i][:,y:y+SIZE,x:x+SIZE],rtol=0,atol=0)
        old.setup()
        model = parent.model_for('FS32').cuda()
        optimizer = parent.optimizer_for(model)
        c.require(sum(p.numel() for p in model.parameters()) == PARAMETERS,'Model parameter count differs')
        stats,order = train_step(model,optimizer,batch,0,variant)
        c.require(sorted(order) == list(range(32)) and torch.isfinite(stats['logits']).all(),'Invalid preflight update')
        counts = [int(batch['labels'][order[i:i+MICRO]].sum()) for i in range(0,32,MICRO)]
        if variant == VARIANTS[1]:
            c.require(any(len(set(order[i:i+MICRO])) == MICRO for i in range(0,32,MICRO))
                      and randomized_order(0) == order and randomized_order(1) != order,'Random microbatch preflight')
        else:
            c.require(counts == [4]*4,'Balanced microbatch preflight')
        records.append({'variant':variant,'input_shape':list(batch['images'][0].shape),
                        'microbatch_AI':counts,'discarded_preflight_updates':1})
        del optimizer,model
        torch.cuda.empty_cache()
    reference = parent.checkpoint('FS32',40)
    registry = c.rows(ROOT/'research/history_control_v22_20261206/historical_feedback_registry.csv')
    fs = next(x for x in registry if x['name']=='FS40')
    submitted, = [r for r in c.rows(ROOT/'results/main_results.csv') if r['model_id']=='FS']

    original_path = ROOT/fs['checkpoint']
    c.require(c.sha(original_path) == fs['checkpoint_sha256'],'Archived original anchor differs')
    found = torch.load(reference,map_location='cpu',weights_only=True)['model']
    target = torch.load(original_path,map_location='cpu',weights_only=True)['model']
    c.require(found.keys()==target.keys() and all(torch.equal(found[k],target[k]) for k in found),
              'Matched control weights differ')
    c.save(STUDY/'preflight.json',{'baseline_pixel_sha256':source_hash,'checks':records})
    result = {'sources':source_snapshot(),'seed':SEED,'variants':list(VARIANTS),'updates_each':7000,
              'effective_batch':32,'microbatch':MICRO,'state':'raw','comparison_block':40,
              'threshold':.5,'fit':'fit6800','geometry_A6':'post-M random train / center evaluate',
              'shuffle_A5':'RandomSampler within unchanged effective batch',
              'baseline':{'matched_checkpoint':reference.relative_to(ROOT).as_posix(),
                          'matched_checkpoint_sha256':c.sha(reference),
                          'historical_external_accuracy':None,
                          'manual_reported_reference':float(submitted['reported_external_accuracy']),
                          'manual_checkpoint_available':False},
              'preflight_sha256':c.sha(STUDY/'preflight.json')}
    c.save(CONTRACT,result)
    event('preflight_passed')
    return result


def train(variant, contract):
    path = folder(variant)
    receipt = path/'training_complete.json'
    identity = c.sha(CONTRACT)
    if receipt.exists():
        saved = c.load(receipt)
        c.require(saved['updates']==BLOCKS*STEPS and saved['contract_sha256']==identity,'Completed run differs')
        return True
    old.setup()
    model = parent.model_for('FS32').cuda()
    optimizer = parent.optimizer_for(model)
    sampler,batches = training_loader(variant,4)
    history,start,last = [],0,path/'last.pt'
    if last.exists():
        state = torch.load(last,map_location='cpu',weights_only=False)
        c.require(state['contract_sha256']==identity and state['variant']==variant,'Resume identity differs')
        model.load_state_dict(state['model'],strict=True)
        optimizer.load_state_dict(state['optimizer'])
        io.restore_rng(state['rng'])
        batches.generator.set_state(state['loader_rng'])
        start,history = state['block'],state['history']
        c.require(len(history)==start and state['global_step']==start*STEPS,'Resume position differs')
        del state
    event('training_started',variant=variant,block=start,update=start*STEPS,total_updates=BLOCKS*STEPS)
    for block in range(start+1,BLOCKS+1):
        if (STUDY/'PAUSE').exists():
            event('paused',variant=variant,block=block-1)
            return False
        verify()
        sampler.epoch = block - 1
        started = time.perf_counter()
        totals,micro_hist,exposures = Counter(),Counter(),[]
        for offset,batch in enumerate(batches):
            step = (block-1)*STEPS+offset
            labels = batch['labels']
            c.require(Counter(labels.tolist())=={0.:16,1.:16},'Effective batch class balance differs')
            result,order = train_step(model,optimizer,batch,step,variant)
            totals['loss'] += result['hard_BCE']
            totals['correct'] += int(((result['logits']>=0)==(labels==1)).sum())
            micro_hist.update(int(labels[order[i:i+MICRO]].sum()) for i in range(0,32,MICRO))
            for i,key in enumerate(batch['image_ids']):
                exposures.append({'image_id':key,'label':int(labels[i]),'global_step':step+1,
                                  'condition':batch['condition'][i],'chain':batch['source_chain'][i],
                                  'scale':batch['source_scale'][i],'kernel':batch['kernel'][i]})
            if offset % 50 == 0:
                event('training',variant=variant,block=block,update=step+1,BCE=result['hard_BCE'])
        exemplar = parent.folder('FS32')/'exposure'/f'block{block:03d}.csv'
        c.require([{k:str(v) for k,v in row.items()} for row in exposures]==c.rows(exemplar),
                  'Source tickets differ from F_S')
        if variant != VARIANTS[1]:
            c.require(micro_hist == {4:STEPS*4},'Balanced per-microbatch exposure differs')
        cp = checkpoint(variant,block)
        model_state = io.cpu_state(model)
        io.checkpoint(cp,{'variant':variant,'block':block,'state':'raw','model':model_state,
                          'contract_sha256':identity})
        log = {'block':block,'global_step':block*STEPS,'checkpoint_sha256':c.sha(cp),
               'train_BCE':totals['loss']/STEPS,'train_accuracy':totals['correct']/(STEPS*32),
               'source_exposure_sha256':c.sha(exemplar),'microbatch_AI_count_histogram':dict(micro_hist),
               'training_seconds':time.perf_counter()-started}
        history.append(log)
        io.checkpoint(last,{'variant':variant,'block':block,'global_step':block*STEPS,'model':model_state,
                            'optimizer':optimizer.state_dict(),'rng':io.rng_state(),'loader_rng':batches.generator.get_state(),
                            'contract_sha256':identity,'history':history})
        c.save(path/'history.json',history)
        event('block_complete',variant=variant,**log)
    c.save(receipt,{'variant':variant,'updates':BLOCKS*STEPS,'contract_sha256':identity,
                    'checkpoint_sha256':history[-1]['checkpoint_sha256']})
    event('training_complete',variant=variant,update=BLOCKS*STEPS)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase',choices=('preflight','train'))
    args = parser.parse_args()
    STUDY.mkdir(parents=True,exist_ok=True)
    lock = STUDY/'training.lock'
    if lock.exists():
        c.require(not psutil.pid_exists(c.load(lock)['pid']),'Ablation training already active')
        lock.unlink()
    with lock.open('x',encoding='utf8') as out:
        json.dump({'pid':os.getpid()},out)
    try:
        contract = preflight()
        if args.phase=='train':
            for variant in VARIANTS:
                if not train(variant,contract):
                    return
            event('all_training_complete')
    except Exception:
        event('failed',traceback=traceback.format_exc())
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()


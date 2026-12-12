"""Select and audit V35 models before viewing unlabeled competition outputs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import traceback

import numpy as np
from PIL import Image
from scipy.special import expit
import torch
from torch import nn
from torch.utils.data import Dataset

from scripts import v34_review as legacy, v35_train as t
from scripts.cross_scale_v28.data import loader, role

c, ROOT, STUDY = t.c, t.ROOT, t.STUDY
old, _, old_process, io = c.legacy()
from v33_review import paired_window, changes, match
from v33_run import measure
from robust_single_v19.data import process as stress_process

CLEAN, PRIMARY, PANELS, EXTRA = legacy.CLEAN, legacy.PRIMARY, legacy.PANELS, legacy.EXTRA
ALL = PANELS + EXTRA
MAIN = ('P0_RAW', PRIMARY)
SPARSE = (32, 34, 36, 38, 40)
TARGETS = (PRIMARY, 'U6')
DECISIONS = STUDY / 'decisions'
BASE = 'R'
freeze = legacy.freeze


def prespecify_review():
    path = STUDY / 'review_contract.json'
    freeze(path, {'training_contract_sha256':c.sha(t.CONTRACT),
                  'review_source_sha256':c.sha(Path(__file__)),
                  'archived_baseline_contract_sha256':c.sha(t.v34.CONTRACT),
                  'review_inputs':{str(f.relative_to(ROOT)):c.sha(f) for f in (
                      ROOT/'scripts/v34_review.py',ROOT/'scripts/v33_review.py',ROOT/'scripts/v33_run.py',
                      ROOT/'scripts/robust_single_v19/data.py',ROOT/'scripts/history_control_v22/data.py',
                      c.ROLES/'test1000.csv',
                      ROOT/'data/versions/ai_detection_20261125/sample_submission.csv')},
                  'controls':{'A':'R','B':'A'},'threshold':.5,'window':list(range(31,41)),
                  'all_block_conditions':list(MAIN),'other_blocks':list(SPARSE),
                  'select_conditions':list(PANELS),'cal_conditions':list(ALL),
                  'development_policy':{'window_TPR_gain':.02,'AUC_floor':-.002,'P0_BA_floor':-.01,
                                        'clean_real_recall_floor':-.02,'FPR':.1,'bootstrap_draws':5000},
                  'created':c.load(path)['created'] if path.exists() else io.now()})


def check_pause():
    if (STUDY/'PAUSE').exists():
        raise InterruptedError('Review paused by request')


def panel_path(name, condition):
    members = role(name)
    key = hashlib.sha256(json.dumps([(r['image_id'], int(r['label'])) for r in members]).encode()).hexdigest()
    archived = io.ARCHIVE / key[:12] / f'{condition}.npy'
    process = old_process if condition not in EXTRA else stress_process
    source = ROOT / ('scripts/robust_single_v19/data.py' if condition in EXTRA else
                     'scripts/history_control_v22/data.py')
    if archived.is_file() and archived.with_suffix('.json').is_file():
        candidate = c.load(archived.with_suffix('.json'))
        if (candidate['role'] == name and candidate['condition'] == condition and
                candidate['images'] == len(members) and candidate['bytes'] == archived.stat().st_size and
                candidate['source_sha256'] == c.sha(source)):
            return archived
    existing = legacy.STUDY / 'panels' / name / f'{condition}.npy'
    if existing.is_file() and existing.with_suffix('.json').is_file():
        previous = c.load(existing.with_suffix('.json'))
        if (previous['role_hash'] == key and previous['source'] == c.sha(source)
                and previous['bytes'] == existing.stat().st_size):
            return existing
    path = STUDY / 'panels' / name / f'{condition}.npy'
    receipt = path.with_suffix('.json')
    if receipt.exists():
        previous = c.load(receipt)
        c.require(previous['role_hash'] == key and previous['source'] == c.sha(source) and
                  previous['bytes'] == path.stat().st_size, 'Panel receipt changed')
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    source_pixels = np.load(c.NATIVE, mmap_mode='r')
    records = c.load(io.METADATA)['records']
    index = {row['image_id']:i for i, row in enumerate(records)}
    temporary = path.with_suffix('.tmp')
    matrix = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.uint8, shape=(len(members),512,512,3))
    for i, row in enumerate(members):
        pixels = np.array(source_pixels[index[row['image_id']]], copy=True)
        matrix[i] = np.asarray(process(Image.fromarray(pixels), condition, row['image_id']))
    matrix.flush()
    del matrix
    c.replace(temporary,path)
    c.save(receipt, {'role_hash':key, 'source':c.sha(source), 'bytes':path.stat().st_size})
    return path


class Images(Dataset):
    def __init__(self, name, condition):
        self.test = name == 'test1000'
        if self.test:
            c.require((DECISIONS / 'final_before_test.json').exists(), 'Test before candidate freeze')
            self.rows = c.rows(ROOT / 'research/competition_update_20261125/test_manifest.csv')
            c.require([r['image_id'] for r in role(name)] == [r['image_id'] for r in self.rows], 'Test role order differs')
        else:
            if name == 'cal600':
                c.require((DECISIONS / 'before_cal.json').exists(), 'cal600 before candidate freeze')
            self.rows = role(name)
            self.pixels = np.load(panel_path(name,condition), mmap_mode='r')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        if self.test:
            base = ROOT / 'data/versions/ai_detection_20261125'
            path = (base / row['image_path']).resolve()
            c.require(path.is_relative_to((base / 'dataset/test').resolve()), 'Test path escaped')
            with Image.open(path) as image:
                pixels = np.array(image.convert('RGB'), copy=True)
        else:
            pixels = np.array(self.pixels[i], copy=True)
        c.require(pixels.shape == (512,512,3), 'Unexpected image geometry')
        return {'image_id':row['image_id'], 'label':-1 if self.test else int(row['label']),
                'images':torch.from_numpy(pixels).permute(2,0,1).float().div_(255)}



def cp_for(variant, block, state):
    if variant == BASE:
        c.require(state == 'raw','R uses the archived raw BN state')
        return t.v34.checkpoint('FS32',block)
    return t.checkpoint(variant,block,state)


def read_model(variant, block, state):
    cp = cp_for(variant,block,state)
    payload = torch.load(cp,map_location='cpu', weights_only=True)
    expected = 'FS32' if variant == BASE else variant
    origin = t.v34.CONTRACT if variant == BASE else t.CONTRACT
    c.require(payload['variant'] == expected and payload['block'] == block and payload['state'] == state and
              payload['contract_sha256'] == c.sha(origin),'Checkpoint identity differs')
    model = t.model_for('A' if variant == BASE else variant).cuda().eval()
    model.load_state_dict(payload['model'],strict=True)
    return model


def pred(variant, block, name='select600', state='raw', mode='normal'):
    return STUDY/'predictions'/variant/name/f'{state}_b{block:03}_{mode}.csv'


def archived(variant, block, name):
    if variant != BASE or name == 'test1000':
        return None
    path = legacy.pred('FS32',block,name)
    if not path.is_file() or not path.with_suffix('.json').is_file():
        return None
    receipt = c.load(path.with_suffix('.json'))
    c.require(receipt['prediction_sha256'] == c.sha(path) and
              receipt['checkpoint_sha256'] == c.sha(cp_for(variant, block, 'raw')),
              'Archived prediction receipt differs')
    return path, receipt['summary']


def d4_logits(model, input_tensor):
    probabilities = []
    for turns in range(4):
        rotated = torch.rot90(input_tensor,turns,(-2,-1))
        probabilities.extend(torch.sigmoid(model(x).flatten().float())
                             for x in (rotated,rotated.flip(-1)))
    p = torch.stack(probabilities).mean(dim=0)
    return torch.logit(p,eps=1e-7)


def evaluate(variant, block, name, conditions, state='raw', mode='normal'):
    check_pause()
    target = pred(variant,block,name,state,mode)
    receipt = target.with_suffix('.json')
    digest = c.sha(cp_for(variant,block,state))
    if name == 'test1000':
        frozen = c.load(DECISIONS/'final_before_test.json')['candidates']
        c.require(any(r['variant'] == variant and r['block'] == block and r['state'] == state and
                      r['mode'] == mode and r['checkpoint_sha256'] == digest for r in frozen),
                  'Unfrozen competition candidate')
    reuse = archived(variant,block,name)
    if reuse is not None:
        path, stats = reuse
        c.require(set(conditions) <= set(stats),'Missing archived baseline condition')
        return path,{key:stats[key] for key in conditions}
    if receipt.exists():
        prior = c.load(receipt)
        c.require(prior['checkpoint_sha256'] == digest and prior['prediction_sha256'] == c.sha(target)
                  and prior['conditions'] == list(conditions),'Prediction identity differs')
        return target,prior['summary']
    model = read_model(variant,block,state)
    if mode in ('off','swap'):
        c.require(variant == 'B','Intervention requires the front dual-resolution model')
        model.intervention = mode
    combined,summary = [],{}
    with torch.inference_mode():
        for condition in conditions:
            check_pause()
            data = Images(name,condition)
            records = []
            for batch in loader(data,batch_size=8,workers=0):
                inputs = old.base.normalized(torch.stack(batch['images']).cuda(non_blocking=True))
                output = d4_logits(model,inputs) if mode == 'D4' else model(inputs).flatten().float()
                for key,label,logit in zip(batch['image_ids'],batch['labels'].tolist(),output.tolist(),strict=True):
                    row = data.rows[len(records)]
                    c.require(key == row['image_id'] and math.isfinite(logit),'Invalid prediction or image order')
                    records.append({'image_id':key,'label':int(label),'historical_size':row.get('historical_size',''),
                                    'condition':condition,'logit':logit,'prediction':int(logit >= 0)})
            c.require(len(records) == len(data),'Short prediction file')
            if name != 'test1000':
                summary[condition] = measure(records)
                logits = np.asarray([row['logit'] for row in records])
                summary[condition]['logit_std'] = float(logits.std())
                summary[condition]['logit_p05_p95'] = np.quantile(logits,[.05,.95]).tolist()
            combined.extend(records)
    c.table(target,combined)
    c.save(receipt,{'checkpoint_sha256':digest,'prediction_sha256':c.sha(target),
                    'conditions':list(conditions),'summary':summary})
    return target,summary


def select_conditions(block):
    return PANELS if block in SPARSE else MAIN


def review_development(variants):
    outputs = {}
    for variant in (BASE,*variants):
        states = {}
        for block in range(1,41):
            if variant != BASE:
                t.event('development_evaluation',variant=variant,block=block,blocks=40)
            states[block] = evaluate(variant,block,'select600',select_conditions(block))
        outputs[variant] = states
    return outputs


def matched_windows(outputs, variants):
    comparisons = {'A_vs_R':(BASE,'A')}
    if 'B' in variants:
        comparisons.update({'B_vs_A':('A','B'),'B_vs_R':(BASE,'B')})
    return {name:{condition:paired_window([outputs[control][b][0] for b in blocks],
                                         [outputs[variant][b][0] for b in blocks],condition)
                  for condition,blocks in ((k,range(31,41) if k in MAIN else SPARSE) for k in PANELS)}
            for name,(control,variant) in comparisons.items()}


def candidate_pool(variant, all_states):
    states = {b: pair[1] for b,pair in all_states[variant].items()}
    def near(block, condition, metric):
        return float(np.mean([states[b][condition][metric] for b in range(max(1,block-1),min(40,block+1)+1)]))
    def best(blocks, condition, metric, direction):
        tie = metric if condition in MAIN else 'AI_at_FPR10'
        neighbor_condition = condition if condition in MAIN else PRIMARY
        return max(blocks, key=lambda b:(direction*states[b][condition][metric],
                                        direction*near(b,neighbor_condition,tie),-b))
    roles = {'raw_BCE':best(states,'P0_RAW','BCE',-1),
             'P3_TPR10':best(states,PRIMARY,'AI_at_FPR10',1),
             'U6_TPR10':best(SPARSE,'U6','AI_at_FPR10',1),
             'fixed_b40':40}
    control = BASE if variant == 'A' else 'A'
    targets = {roles['P3_TPR10']:PRIMARY,roles['U6_TPR10']:'U6'}
    if roles['P3_TPR10'] == roles['U6_TPR10']:
        targets[roles['P3_TPR10']] = PRIMARY
    def transfer_rank(block):
        key = targets[block]
        candidate = states[block]
        reference = all_states[control][block][1]
        clean = legacy.cost_ok({k:{'BA':candidate[k]['BA']-reference[k]['BA'],
                                   'real_recall':candidate[k]['real_recall']-reference[k]['real_recall']}
                                for k in CLEAN}) if block in SPARSE else (
                                    candidate['P0_RAW']['BA']-reference['P0_RAW']['BA'] >= -.01-1e-9)
        return (clean,candidate[key]['AI_at_FPR10']-reference[key]['AI_at_FPR10'],
                candidate[key]['AUC']-reference[key]['AUC'])
    transfer = max(targets,key=transfer_rank)
    roles['target_pick'] = transfer
    picked = list(dict.fromkeys((roles['raw_BCE'],transfer)))
    if len(picked) < 2:
        picked.extend(b for b in dict.fromkeys((*targets,40)) if b not in picked and len(picked) < 2)
    rows = [{'variant':variant,'block':b,'roles':[k for k,v in roles.items() if v == b],
             'raw_checkpoint_sha256':c.sha(cp_for(variant,b,'raw')),
             'neighbors':{str(i):{k:states[i][k] for k in MAIN}
                          for i in range(max(1,b-1),min(40,b+1)+1)}} for b in picked]
    return {'roles':roles,'shortlist':rows,
            'b40_checkpoint_sha256':c.sha(cp_for(variant,40,'raw'))}


def cma(variant, block):
    from hypotheses_v16.runner import microbatch_order
    raw = cp_for(variant,block,'raw')
    path = cp_for(variant,block,'CMA')
    if path.exists():
        payload = torch.load(path,map_location='cpu',weights_only=True)
        c.require(payload['raw_sha256'] == c.sha(raw),'CMA origin changed')
        return
    model = read_model(variant,block,'raw')
    before = io.cpu_state(model)
    norms = [module for module in model.modules() if isinstance(module,nn.BatchNorm2d)]
    for module in norms:
        module.reset_running_stats()
        module.momentum = None
        module.train()
    _,batches = t.training_loader(4)
    with torch.no_grad():
        for idx,batch in enumerate(batches):
            order = microbatch_order(batch['labels'])
            for i in range(0,32,8):
                group = order[i:i+8]
                c.require(int(batch['labels'][group].sum()) == 4,'CMA balance differs')
                model(old.base.normalized(torch.stack([batch['images'][j] for j in group]).cuda()))
            if idx == 79:
                break
    c.require(all(int(module.num_batches_tracked) == 320 for module in norms),'CMA budget differs')
    state = io.cpu_state(model)
    for name,value in state.items():
        if name.rsplit('.',1)[-1] not in ('running_mean','running_var','num_batches_tracked'):
            c.require(torch.equal(value,before[name]),f'CMA changed {name}')
    io.checkpoint(path,{'variant':variant,'state':'CMA','block':block,'model':state,
                        'contract_sha256':c.sha(t.CONTRACT),'raw_sha256':c.sha(raw)})


def window_targets(window):
    return [key for key in TARGETS if window[key]['AI_at_FPR10_diff'] >= .02-1e-9 and
            window[key]['AUC_diff'] >= -.002-1e-9]


def confirm_one(item, control, baseline40, window, variant_anchor):
    variant,block = item['variant'],item['block']
    t.event('confirming',variant=variant,block=block)
    control_path,reference = evaluate(control,block,'cal600',ALL)
    root_path,matched_root = evaluate(BASE,block,'cal600',ALL)
    path,raw = evaluate(variant,block,'cal600',ALL)
    state,metrics,cma_delta = 'raw',raw,None
    gap = abs(raw[PRIMARY]['AI_recall'] - raw[PRIMARY]['real_recall'])
    if gap > .08 or not legacy.cost_ok(legacy.differences(reference,raw)):
        t.event('CMA_diagnostic',variant=variant,block=block)
        cma(variant,block)
        cma_path,calibrated = evaluate(variant,block,'cal600',ALL,'CMA')
        cma_delta = legacy.differences(raw,calibrated)
        if (cma_delta[PRIMARY]['BA'] > .03 and cma_delta[PRIMARY]['AUC'] >= -.002 and
                cma_delta['P0_RAW']['BA'] >= -.005 and
                all(cma_delta[k]['real_recall'] >= -.02-1e-9 for k in CLEAN)):
            state,metrics,path = 'CMA',calibrated,cma_path
    local = legacy.differences(reference,metrics)
    root_matched = legacy.differences(matched_root,metrics)
    anchor = legacy.differences(baseline40,metrics)
    raw_b40 = legacy.differences(variant_anchor,metrics)
    safe = all(legacy.cost_ok(delta) for delta in (local,anchor))
    target_list = window_targets(window)
    confirmed = [key for key in target_list
                 if local[key]['AI_at_FPR10'] > 0 and local[key]['AUC'] >= -.002]
    def broader(primary):
        return [key for key in (PRIMARY,'U4','U6',*EXTRA) if key != primary and
                local[key]['AI_at_FPR10'] > 0 and local[key]['AUC'] >= -.002]
    supporting = {k:broader(k) for k in confirmed}
    proven = [k for k in confirmed if supporting[k]]
    gain_target = max(proven or confirmed or list(TARGETS),key=lambda k:local[k]['AI_at_FPR10'])
    root_gain = anchor[gain_target]['AI_at_FPR10']
    return {**item,'state':state,'control':control,'mode':'normal','cal':metrics,'raw_cal':raw,
            'checkpoint_sha256':c.sha(cp_for(variant,block,state)),
            'local_delta':local,'same_block_FS_delta':root_matched,'FS_b40_delta':anchor,
            'own_b40_delta':raw_b40,'CMA_delta':cma_delta,
            'safe':bool(safe),'advance':bool(safe and proven and root_gain > 0),
            'confirmed_targets':confirmed,'supporting':supporting,'ranking_target':gain_target,
            'target_local_gain':local[gain_target]['AI_at_FPR10'],'target_FS_b40_gain':root_gain,
            'paired_by_label':{key:changes((control_path,path),key) for key in ALL},
            'paired_vs_FS_b40':{key:changes((archived(BASE,40,'cal600')[0],path),key) for key in TARGETS},
            'historical_AI':{key:historical_corrections(control_path,path,key) for key in ('P0_RAW',*TARGETS)}}


def historical_corrections(before,after,condition):
    a,b = match((before,after),condition)
    result = {}
    sizes = sorted({left['historical_size'] for left in a if int(left['label']) == 1})
    for size in sizes:
        pairs = [(left,right) for left,right in zip(a,b,strict=True)
                 if int(left['label']) == 1 and left['historical_size'] == size]
        c.require(all(left['historical_size'] == right['historical_size'] for left,right in pairs),
                  'Inconsistent historical-size ID')
        result[size] = {'N':len(pairs),
                        'before_AI_hits':sum(int(left['prediction']) for left,_ in pairs),
                        'after_AI_hits':sum(int(right['prediction']) for _,right in pairs),
                        'corrected':sum(int(left['prediction']) < int(right['prediction']) for left,right in pairs),
                        'new_errors':sum(int(left['prediction']) > int(right['prediction']) for left,right in pairs)}
    return result


def confirm(variants,pools,windows):
    _,baseline40 = evaluate(BASE,40,'cal600',ALL)
    reviewed = {}
    for variant in variants:
        control = BASE if variant == 'A' else 'A'
        _,anchor = evaluate(variant,40,'cal600',ALL)
        reviewed[variant] = {'b40':anchor,'candidates':[
            confirm_one(item,control,baseline40,windows[f'{variant}_vs_{control}'],anchor)
            for item in pools[variant]['shortlist']]}
    return reviewed


def ranking(result):
    return (result['advance'],result['safe'],result['target_FS_b40_gain'],
            result['target_local_gain'],-result['cal']['P0_RAW']['BCE'])


def catalog_item(result):
    fields = ('variant','block','state','mode','roles','checkpoint_sha256','advance','safe',
              'ranking_target','target_FS_b40_gain','target_local_gain','confirmed_targets','supporting')
    return {key:result[key] for key in fields}


def export_pool(reviewed):
    picked = []
    for package in reviewed.values():
        eligible = [r for r in package['candidates'] if r['safe']]
        if eligible:
            picked.append(max(eligible,key=ranking))
    return sorted(picked,key=ranking,reverse=True)


def intervention(reviewed):
    if 'B' not in reviewed:
        return {}
    selected = max(reviewed['B']['candidates'],key=ranking)
    block,state = selected['block'],selected['state']
    t.event('coarse_intervention',variant='B',block=block,state=state)
    original,_ = evaluate('B',block,'cal600',ALL,state)
    return {'block':block,'state':state,
            'interventions':{mode:{k:changes((path,original),k) for k in ALL}
                             for mode in ('off','swap')
                             for path,_ in [evaluate('B',block,'cal600',ALL,state,mode)]}}


def maybe_d4(pick):
    first = next(row for row in (json.loads(s) for s in (STUDY/'events.jsonl').read_text(encoding='utf8').splitlines())
                 if row['stage'] == 'training_started')
    from datetime import datetime
    elapsed = (datetime.fromisoformat(io.now()) - datetime.fromisoformat(first['time'])).total_seconds()
    if not pick['advance'] or elapsed > 100*60:
        return {'performed':False,'reason':'requires a qualified candidate and review time'}
    v,b,s = (pick[key] for key in ('variant','block','state'))
    target = pick['ranking_target']
    t.event('D4_diagnostic',variant=v,block=b)
    conditions = tuple(dict.fromkeys((*CLEAN,target)))
    _,alternate = evaluate(v,b,'cal600',conditions,s,'D4')
    delta = legacy.differences(pick['cal'],alternate)
    accepted = (legacy.cost_ok(delta) and delta[target]['AI_at_FPR10'] > 0 and
                delta[target]['real_recall'] > 0 and delta[target]['AUC'] >= -.002)
    if accepted:
        pick['mode'] = 'D4'
    return {'performed':True,'accepted':bool(accepted),'variant':v,'block':b,'delta':delta}


def export(frozen):
    base = ROOT / 'data/versions/ai_detection_20261125'
    template = [r['image_id'] for r in c.rows(base / 'sample_submission.csv')]
    old_csv = ROOT / 'research/hypotheses_v16_20261202/delivery/F_S/raw_block040/submission_V16_F_S_raw_block040_single_s17.csv'
    reference = {r['image_id']:int(r['label']) for r in c.rows(old_csv)}
    c.require(len(template) == len(set(template)) == 1000 and set(template) == set(reference),'Template identity differs')
    out = []
    for i,item in enumerate(frozen,1):
        variant,block,state,mode = (item[k] for k in ('variant','block','state','mode'))
        t.event('test_audit',variant=variant,block=block,state=state)
        prediction_path,_ = evaluate(variant,block,'test1000',('official',),state,mode)
        predictions = c.rows(prediction_path)
        logits = np.asarray([float(r['logit']) for r in predictions])
        c.require([r['image_id'] for r in predictions] == template and np.isfinite(logits).all(),'Prediction template or logits invalid')
        ai = (logits >= 0).astype(int)
        prob = expit(logits)
        suffix = '_D4' if mode == 'D4' else ''
        name = f'submission_V35_{variant}_s17_b{block:03}_{state}BN{suffix}.csv'
        path = STUDY/'delivery'/name
        c.table(path,[{'image_id':k,'label':int(y)} for k,y in zip(template,ai,strict=True)])
        check = c.rows(path)
        c.require(list(check[0]) == ['image_id','label'] and [r['image_id'] for r in check] == template and
                  [int(r['label']) for r in check] == ai.tolist(), 'Submission roundtrip failed')
        ref = np.asarray([reference[k] for k in template])
        out.append({**item,'priority':i,'file':name,'path':str(path),'sha256':c.sha(path),
                    'prediction_sha256':c.sha(prediction_path),'checkpoint_path':str(cp_for(variant,block,state)),
                    'predicted_real':int((ai == 0).sum()),'predicted_AI':int(ai.sum()),
                    'FS_real_to_AI':int(((ref == 0)&(ai == 1)).sum()),
                    'FS_AI_to_real':int(((ref == 1)&(ai == 0)).sum()),
                    'near_threshold':int(((prob >= .45)&(prob <= .55)).sum())})
    return out,{'path':str(old_csv),'score':.773,'sha256':c.sha(old_csv)}



def write_report(variants, windows, reviewed, extra, catalog, recommendation):
    lines = ['# V35 实验结果与候选','',
             'R 为历史原版 F_S，A 改用部分交叉插值核，B 在 A 上增加前置粗尺度残差。','',
             '## 匹配窗口','',
             '| 对照 | 条件 | 区块数 | 检出@10%误报率差 | AUC差及95%图像区间 |',
             '|---|---|---:|---:|---|']
    for name,conditions in windows.items():
        for key in ('P0_RAW',*TARGETS):
            result = conditions[key]
            lo,hi = result['AUC_CI95']
            lines.append(f"| {name} | {key} | {result['snapshots']} | {100*result['AI_at_FPR10_diff']:+.2f} pp | "
                         f"{result['AUC_diff']:+.4f} [{lo:+.4f}, {hi:+.4f}] |")
    lines += ['','图像区间使用同一 seed 的配对原图重采样。','',
              '## cal600 冻结候选','',
              '| 模型 | 点 | BN | 原图BA | P3检出 | U6检出 | 干净条件护栏 | 通过泛化门槛 |',
              '|---|---|---|---:|---:|---:|---|---|']
    for variant in variants:
        for item in reviewed[variant]['candidates']:
            score = item['cal']
            lines.append(f"| {variant} | b{item['block']} | {item['state']} | {score['P0_RAW']['BA']:.2%} | "
                         f"{score[PRIMARY]['AI_at_FPR10']:.2%} | {score['U6']['AI_at_FPR10']:.2%} | "
                         f"{'通过' if item['safe'] else '未通过'} | {'通过' if item['advance'] else '未通过'} |")
    if extra:
        lines += ['','## B 粗分支干预','',
                  f"同一 b{extra['block']} {extra['state']} 模型，原权重固定。",'',
                  '| 条件 | 关闭分支检出 | 交换算子检出 | 完整分支检出 |','|---|---:|---:|---:|']
        for key in ('P0_RAW',*TARGETS):
            off,swap = (extra['interventions'][mode][key] for mode in ('off','swap'))
            lines.append(f"| {key} | {off['metrics_before']['AI_at_FPR10']:.2%} | "
                         f"{swap['metrics_before']['AI_at_FPR10']:.2%} | {off['metrics_after']['AI_at_FPR10']:.2%} |")
    lines += ['','## 提交文件','',
              '| 顺序 | 文件 | 真实 / AI | 相对 F_S 双向改判 | 证据级别 |','|---|---|---:|---:|---|']
    for f in catalog:
        lines.append(f"| {f['priority']} | [{f['file']}](delivery/{f['file']}) | {f['predicted_real']} / {f['predicted_AI']} | "
                     f"{f['FS_real_to_AI']} / {f['FS_AI_to_real']} | {'通过泛化门槛' if f['advance'] else '探索性'} |")
    if 'score' in recommendation:
        lines += ['','性能主结论保留已测 F_S 0.773。']
    lines += ['','预测阈值固定为 0.5。预测分布用于冻结后的风险审计。','']
    path = STUDY/'实验结果与候选.md'
    temporary = path.with_suffix('.tmp')
    temporary.write_text('\n'.join(lines), encoding='utf8')
    c.replace(temporary,path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--precheck',action='store_true')
    args = parser.parse_args()
    contract = t.verify()
    if args.precheck:
        print(json.dumps({'reuse_R_blocks':sum(archived(BASE,b,'select600') is not None for b in range(1,41)),
                          'select_panel_shapes':{key:list(np.load(panel_path('select600',key),mmap_mode='r').shape)
                                                 for key in PANELS}},ensure_ascii=False))
        return
    variants = contract['variants']
    for variant in variants:
        receipt = c.load(t.folder(variant)/'training_complete.json')
        c.require(receipt['updates'] == 7000 and receipt['contract_sha256'] == c.sha(t.CONTRACT),
                  'Training receipt differs')
    prespecify_review()
    old.setup()
    all_states = review_development(variants)
    pools = {variant:candidate_pool(variant,all_states) for variant in variants}
    freeze(DECISIONS/'before_cal.json',pools)
    path = STUDY/'matched_window.json'
    windows = c.load(path) if path.exists() else matched_windows(all_states,variants)
    c.save(path,windows)
    reviewed = confirm(variants,pools,windows)
    extra = intervention(reviewed)
    picks = export_pool(reviewed)
    d4 = maybe_d4(picks[0]) if picks else {'performed':False,'reason':'no eligible candidate'}
    c.save(STUDY/'generalization_review.json',{'comparison':reviewed,'coarse_intervention':extra,'D4':d4})
    frozen = [catalog_item(item) for item in picks]
    freeze(DECISIONS/'final_before_test.json',{'candidates':frozen,'threshold':.5})
    catalog,reference = export(frozen)
    recommendation = next((item for item in catalog if item['advance']),reference)
    write_report(variants,windows,reviewed,extra,catalog,recommendation)
    c.save(STUDY/'completion.json',{'time':io.now(),'catalog':catalog,'historical_FS':reference,
                                   'recommendation':recommendation,'trajectories':variants,
                                   'updates':7000*len(variants),'uploaded':False})
    t.event('complete',candidates=len(catalog))


if __name__ == '__main__':
    try:
        main()
    except InterruptedError:
        t.event('paused')
    except Exception:
        t.event('review_failed',traceback=traceback.format_exc())
        raise


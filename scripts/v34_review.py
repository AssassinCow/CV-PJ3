"""Review the frozen V34 trajectories and export audited single-model candidates."""
import argparse
from datetime import datetime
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

from scripts import v34_train as t
from scripts.cross_scale_v28.data import loader, role, training_loader

c, ROOT, STUDY = t.c, t.ROOT, t.STUDY
old, _, old_process, io = c.legacy()
from v33_review import paired_window, changes, match
from v33_run import measure
from robust_single_v19.data import process as stress_process

BASE = 'FS32'
NEW = ('DUAL32', 'FS48')
CLEAN = ('P0_RAW', 'P1_J75', 'P2_PRE384')
PRIMARY = 'P3_MID384'
PANELS = CLEAN + (PRIMARY, 'U4', 'U6')
EXTRA = ('G2', 'Dscale_320_resize', 'Dscale_320_mid')
ALL = PANELS + EXTRA
DECISIONS = STUDY / 'decisions'


def freeze(path, value):
    if path.exists():
        c.require(c.load(path) == value, f'Frozen review input changed: {path.name}')
    else:
        c.save(path, value)


def prespecify_review():
    freeze(STUDY / 'review_contract.json', {
        'training_contract_sha256': c.sha(t.CONTRACT),
        'review_source_sha256': c.sha(Path(__file__)),
        'main_conditions': list(PANELS), 'extra_conditions': list(EXTRA), 'threshold': .5,
        'metric': 'P3 AI at true FPR=10%', 'window': list(range(31,41)),
        'pass_conditions': {'window_TPR_gain': .03, 'raw_BA_floor': -.01,
                            'clean_real_recall_floor': -.02, 'CMA_P3_AUC_floor': -.002},
        'timing': io.now() if not (STUDY / 'review_contract.json').exists()
                  else c.load(STUDY / 'review_contract.json')['timing'],
    })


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


def read_model(variant, block, state):
    cp = t.checkpoint(variant, block, state)
    payload = torch.load(cp, map_location='cpu', weights_only=True)
    c.require(payload['variant'] == variant and payload['state'] == state and payload['block'] == block and
              payload['contract_sha256'] == c.sha(t.CONTRACT), 'Checkpoint identity differs')
    model = t.model_for(variant).cuda().eval()
    model.load_state_dict(payload['model'], strict=True)
    return model, cp


def pred(variant, block, name='select600', state='raw', intervention=False):
    return t.folder(variant) / 'predictions' / name / (
        f'{state}_b{block:03}' + ('_coarse_off' if intervention else '') + '.csv')


def evaluate(variant, block, name='select600', state='raw', intervention=False):
    target = pred(variant,block,name,state,intervention)
    receipt = target.with_suffix('.json')
    conditions = PANELS if name == 'select600' else (ALL if name == 'cal600' else ('official',))
    cp = t.checkpoint(variant, block, state)
    digest = c.sha(cp)
    if name == 'test1000':
        frozen = c.load(DECISIONS / 'final_before_test.json')['candidates']
        c.require(any(f['variant'] == variant and f['block'] == block and f['state'] == state and
                      f['checkpoint_sha256'] == digest for f in frozen), 'Unfrozen test candidate')
    if receipt.exists():
        prior = c.load(receipt)
        c.require(prior['checkpoint_sha256'] == digest and prior['prediction_sha256'] == c.sha(target) and
                  list(conditions) == prior['conditions'], 'Prediction receipt differs')
        return prior['summary']
    rng = io.rng_state()
    try:
        model,_ = read_model(variant,block,state)
        if intervention:
            c.require(variant == 'DUAL32', 'No coarse branch to disable')
            model.use_coarse = False
        combined,summary = [], {}
        with torch.inference_mode():
            for condition in conditions:
                data = Images(name,condition)
                records,position = [],0
                for batch in loader(data, batch_size=8, workers=0):
                    pixels = old.base.normalized(torch.stack(batch['images']).cuda(non_blocking=True))
                    logits = model(pixels).flatten().float().tolist()
                    for key, label, logit in zip(batch['image_ids'],batch['labels'].tolist(),logits,strict=True):
                        row = data.rows[position]
                        c.require(key == row['image_id'] and math.isfinite(logit), 'Invalid prediction or image order')
                        records.append({'image_id':key, 'label':int(label), 'historical_size':row.get('historical_size',''),
                                        'condition':condition, 'logit':logit, 'prediction':int(logit >= 0)})
                        position += 1
                c.require(position == len(data), 'Short prediction file')
                combined.extend(records)
                if name != 'test1000':
                    summary[condition] = measure(records)
                    logits = np.array([row['logit'] for row in records])
                    summary[condition]['logit_std'] = float(np.std(logits))
                    summary[condition]['logit_p05_p95'] = np.quantile(logits, [.05,.95]).tolist()
        c.table(target,combined)
        c.save(receipt,{'checkpoint_sha256':digest, 'conditions':list(conditions),
                        'prediction_sha256':c.sha(target), 'summary':summary})
        return summary
    finally:
        io.restore_rng(rng)


def cma(variant, block, micro):
    path = t.checkpoint(variant,block,'CMA')
    raw = t.checkpoint(variant,block)
    if path.exists():
        payload = torch.load(path, map_location='cpu',weights_only=True)
        c.require(payload['raw_sha256'] == c.sha(raw), 'CMA origin changed')
        return
    from hypotheses_v16.runner import microbatch_order
    model,_ = read_model(variant,block,'raw')
    before = io.cpu_state(model)
    rng = io.rng_state()
    try:
        norms = [module for module in model.modules() if isinstance(module,nn.BatchNorm2d)]
        for module in norms:
            module.reset_running_stats()
            module.momentum = None
            module.train()
        sampler, batches = training_loader({'workers':4})
        sampler.epoch = 0
        with torch.no_grad():
            for idx,batch in enumerate(batches):
                order = microbatch_order(batch['labels'])
                for i in range(0,32,micro):
                    group = order[i:i+micro]
                    c.require(int(batch['labels'][group].sum()) * 2 == micro,'CMA class balance differs')
                    images = torch.stack([batch['images'][i] for i in group]).cuda()
                    model(old.base.normalized(images))
                if idx == 79:
                    break
        c.require(all(int(module.num_batches_tracked) == 2560 // micro for module in norms),'CMA budget differs')
        state = io.cpu_state(model)
        for name,val in state.items():
            if name.rsplit('.',1)[-1] not in ('running_mean','running_var','num_batches_tracked'):
                c.require(torch.equal(val,before[name]),f'CMA changed {name}')
        io.checkpoint(path,{'variant':variant,'state':'CMA','block':block,'model':state,
                            'contract_sha256':c.sha(t.CONTRACT),'raw_sha256':c.sha(raw)})
    finally:
        io.restore_rng(rng)


def differences(baseline, candidate):
    return {cond:{k:float(candidate[cond][k]-baseline[cond][k])
                  for k in ('AUC','AI_at_FPR10','BA','BCE','real_recall','AI_recall')}
            for cond in baseline if cond in candidate}


def cost_ok(delta):
    return delta['P0_RAW']['BA'] >= -.01 - 1e-9 and all(delta[k]['real_recall'] >= -.02 - 1e-9 for k in CLEAN)


def read_review_panels(variant):
    states = {}
    for b in range(1,t.BLOCKS+1):
        if (STUDY / 'PAUSE').exists():
            raise InterruptedError('Review paused by request')
        states[b] = evaluate(variant,b)
        t.event('development_evaluation', variant=variant, block=b, blocks=t.BLOCKS)
    return states


def selection_roles(states):
    def best(condition, metric, sign):
        def priority(block):
            peers = list(range(max(1,block-1),min(t.BLOCKS,block+1)+1))
            return (sign * states[block][condition][metric],
                    sign * np.mean([states[b][condition][metric] for b in peers]), -block)
        return max(states, key=priority)
    return {'raw_BCE':best('P0_RAW','BCE',-1), 'raw_BA':best('P0_RAW','BA',1),
            'P3_TPR10':best(PRIMARY,'AI_at_FPR10',1), 'P3_AUC':best(PRIMARY,'AUC',1),
            'early':min(range(12,30),key=lambda b:np.mean([states[k]['P0_RAW']['BCE'] for k in (b-1,b,b+1)])),
            'fixed_b40':40}


def select_candidates(variant, states, baseline, micro):
    roles = selection_roles(states)
    # The old b40 deployment point is a guard against picking a conveniently weak same-block baseline.
    guard = baseline[40]
    def screen(block):
        return cost_ok(differences(guard,states[block]))
    raw_block = roles['raw_BCE']
    target_blocks = list(dict.fromkeys(roles[k] for k in ('P3_TPR10','P3_AUC')))
    stable = max(target_blocks,key=lambda b:(screen(b),states[b][PRIMARY]['AI_at_FPR10'],
                                             states[b][PRIMARY]['AUC']))
    keep = list(dict.fromkeys([raw_block,stable,40]))
    if len(keep) < 3 and roles['early'] not in keep and screen(roles['early']):
        keep.append(roles['early'])
    candidates = []
    for b in keep:
        raw = states[b]
        state = 'raw'
        info = None
        gap = abs(raw[PRIMARY]['AI_recall'] - raw[PRIMARY]['real_recall'])
        if variant != BASE and (gap > .08 or not screen(b)):
            t.event('CMA_diagnostic',variant=variant,block=b)
            cma(variant,b,micro)
            calibrated = evaluate(variant,b,state='CMA')
            movement = differences(raw,calibrated)
            if (movement[PRIMARY]['BA'] > .03 and movement['P0_RAW']['BA'] >= -.005 and
                all(movement[k]['real_recall'] >= -.02-1e-9 for k in CLEAN) and movement[PRIMARY]['AUC'] >= -.002):
                state = 'CMA'
            info = movement
        neighbors = list(range(max(1,b-1),min(40,b+1)+1))
        candidates.append({'variant':variant,'block':b,'state':state,
                           'roles':[name for name,n in roles.items() if n == b],
                           'CMA_delta':info,'neighbors':{str(i):states[i] for i in neighbors},
                           'raw_checkpoint_sha256':c.sha(t.checkpoint(variant,b)),
                           'checkpoint_sha256':c.sha(t.checkpoint(variant,b,state))})
    return {'roles':roles,'candidates':candidates}


def saved_summary(variant,block,name,state='raw'):
    return c.load(pred(variant,block,name,state).with_suffix('.json'))['summary']


def historical_corrections(left,right):
    before,after = match((left,right),PRIMARY)
    results = {}
    for size in ('512x512','1024x1024'):
        pairs = [(a,b) for a,b in zip(before,after,strict=True)
                 if int(a['label']) == 1 and a['historical_size'] == size]
        c.require(all(a['historical_size'] == b['historical_size'] for a,b in pairs),
                  'Historical sizes do not match')
        results[size] = {'N':len(pairs),
                         'corrected':sum(int(a['prediction']) < int(b['prediction']) for a,b in pairs),
                         'new_errors':sum(int(a['prediction']) > int(b['prediction']) for a,b in pairs)}
    return results


def confirm(frozen):
    baseline40 = evaluate(BASE,40,'cal600')
    results = {}
    for variant in t.VARIANTS:
        anchor = evaluate(variant,40,'cal600')
        rows = []
        for item in frozen[variant]['candidates']:
            block,state = item['block'],item['state']
            t.event('confirming',variant=variant,block=block,state=state)
            base = evaluate(BASE,block,'cal600')
            measurement = evaluate(variant,block,'cal600',state=state)
            matched, anchored = differences(base,measurement), differences(baseline40,measurement)
            pass_cma = True
            if state == 'CMA':
                raw = evaluate(variant,block,'cal600')
                shift = differences(raw,measurement)
                pass_cma = (shift[PRIMARY]['BA'] >= -1e-9 and shift['P0_RAW']['BA'] >= -.005 and
                            all(shift[k]['real_recall'] >= -.02-1e-9 for k in CLEAN))
                if not pass_cma or not (cost_ok(matched) and cost_ok(anchored)):
                    c.require(c.sha(t.checkpoint(variant,block,'raw')) == item['raw_checkpoint_sha256'],
                              'Frozen raw counterpart differs')
                    item = {**item,'state':'raw','checkpoint_sha256':item['raw_checkpoint_sha256'],
                            'CMA_confirmation':'reverted_to_frozen_raw','CMA_cal_delta':shift}
                    measurement,state,pass_cma = raw,'raw',True
                    matched,anchored = differences(base,raw), differences(baseline40,raw)
            transfer = any(matched[k]['AUC'] >= 0 and matched[k]['AI_at_FPR10'] > 0
                           for k in ('U6','G2','Dscale_320_mid'))
            improved = bool(matched[PRIMARY]['AI_at_FPR10'] > 0 and matched[PRIMARY]['AUC'] >= 0)
            safe = bool(pass_cma and cost_ok(matched) and cost_ok(anchored))
            compared = (pred(BASE,block,'cal600'),pred(variant,block,'cal600',state))
            row = {**item,'cal':measurement,'matched_delta':matched,'anchor_delta':anchored,
                   'safe':safe,'target_improved':improved,'transfer':bool(transfer),
                   'paired_P3_corrections':changes(compared,PRIMARY),
                   'paired_P3_historical_AI':historical_corrections(*compared)}
            rows.append(row)
        results[variant] = {'anchor':anchor,'candidates':rows}
    return results


def make_window():
    results = {}
    window = range(31,41)
    for new in NEW:
        results[new] = {}
        for condition in PANELS:
            results[new][condition] = paired_window([pred(BASE,b) for b in window],
                                                     [pred(new,b) for b in window],condition)
    return results


def choose(results,window):
    selected = []
    for variant in NEW:
        candidates = [r for r in results[variant]['candidates'] if r['safe']]
        if not candidates:
            continue
        def rank(item):
            p3 = item['matched_delta'][PRIMARY]
            return (item['target_improved'] and item['transfer'], item['target_improved'],
                    p3['AI_at_FPR10'], p3['AUC'], -item['cal']['P0_RAW']['BCE'])
        picked = max(candidates,key=rank)
        p3 = window[variant][PRIMARY]
        advance = (p3['AI_at_FPR10_diff'] >= .03 and p3['AUC_diff'] > 0 and p3['AUC_CI95'][0] > 0
                   and picked['target_improved'] and picked['transfer'])
        selected.append({**{k:picked[k] for k in ('variant','block','state','roles','checkpoint_sha256')},
                         'advance':bool(advance),'calibration_guard_passed':True,
                         'cal_P3_TPR_gain':picked['matched_delta'][PRIMARY]['AI_at_FPR10'],
                         'cal_P0_BCE':picked['cal']['P0_RAW']['BCE']})
    return sorted(selected,key=lambda x:(not x['advance'],-x['cal_P3_TPR_gain'],x['cal_P0_BCE']))


def intervention(results,selected):
    dual = next((x for x in selected if x['variant'] == 'DUAL32'),None)
    block,state = (dual['block'],dual['state']) if dual else (40,'raw')
    evaluate('DUAL32',block,'cal600',state)
    evaluate('DUAL32',block,'cal600',state,intervention=True)
    return {'block':block,'state':state,'conditions':{
        condition:changes((pred('DUAL32',block,'cal600',state,True),pred('DUAL32',block,'cal600',state)),condition)
        for condition in ALL}}


def export(frozen):
    base = ROOT / 'data/versions/ai_detection_20261125'
    template = [r['image_id'] for r in c.rows(base / 'sample_submission.csv')]
    old_csv = ROOT / 'research/hypotheses_v16_20261202/delivery/F_S/raw_block040/submission_V16_F_S_raw_block040_single_s17.csv'
    reference = {r['image_id']:int(r['label']) for r in c.rows(old_csv)}
    c.require(len(template) == len(set(template)) == 1000 and set(template) == set(reference),'Template identity differs')
    out = []
    for i,item in enumerate(frozen,1):
        variant,block,state = item['variant'],item['block'],item['state']
        t.event('test_audit',variant=variant,block=block,state=state)
        evaluate(variant,block,'test1000',state)
        predictions = c.rows(pred(variant,block,'test1000',state))
        logits = np.asarray([float(r['logit']) for r in predictions])
        c.require([r['image_id'] for r in predictions] == template and np.isfinite(logits).all(),'Prediction template or logits invalid')
        ai = (logits >= 0).astype(int)
        prob = expit(logits)
        name = f'submission_V34_{variant}_s17_b{block:03}_{state}BN.csv'
        path = STUDY/'delivery'/name
        c.table(path,[{'image_id':k,'label':int(y)} for k,y in zip(template,ai,strict=True)])
        check = c.rows(path)
        c.require(list(check[0]) == ['image_id','label'] and [r['image_id'] for r in check] == template and
                  [int(r['label']) for r in check] == ai.tolist(), 'Submission roundtrip failed')
        ref = np.asarray([reference[k] for k in template])
        out.append({**item,'priority':i,'file':name,'path':str(path),'sha256':c.sha(path),
                    'predicted_real':int((ai == 0).sum()),'predicted_AI':int(ai.sum()),
                    'FS_real_to_AI':int(((ref == 0)&(ai == 1)).sum()),
                    'FS_AI_to_real':int(((ref == 1)&(ai == 0)).sum()),
                    'near_threshold':int(((prob >= .45)&(prob <= .55)).sum())})
    return out,{'path':str(old_csv),'score':.773,'sha256':c.sha(old_csv)}


def report(window, confirmed, mechanism, catalog):
    lines = ['# V34 实验结果与候选','',
             '| 对照 | P3 AUC 差与图像配对区间 | P3 AI 检出@10% FPR 差 | b40 P3 AUC | b40 P0 BA |',
             '|---|---|---:|---:|---:|']
    for variant in t.VARIANTS:
        term = window.get(variant,{}).get(PRIMARY)
        auc = '参照' if term is None else f"{term['AUC_diff']:+.4f} [{term['AUC_CI95'][0]:+.4f}, {term['AUC_CI95'][1]:+.4f}]"
        tpr = '参照' if term is None else f"{100*term['AI_at_FPR10_diff']:+.2f} pp"
        anchor = confirmed[variant]['anchor']
        lines.append(f"| {variant} | {auc} | {tpr} | {anchor[PRIMARY]['AUC']:.4f} | {anchor['P0_RAW']['BA']:.2%} |")
    lines.extend(['','## 双分辨率分支干预',''])
    m = mechanism['conditions'][PRIMARY]
    lines.append(f"b{mechanism['block']:02} 开启粗尺度分支后，P3 AUC 由 {m['metrics_before']['AUC']:.4f} 变为 "
                 f"{m['metrics_after']['AUC']:.4f}。")
    lines.extend(['','## 候选','',
                  '| 顺序 | 文件 | 真实 / AI | 相对 F_S 双向改判 | 本地推进线 |',
                  '|---|---|---:|---:|---|'])
    for f in catalog:
        lines.append(f"| {f['priority']} | [{f['file']}](delivery/{f['file']}) | "
                     f"{f['predicted_real']} / {f['predicted_AI']} | {f['FS_real_to_AI']} / "
                     f"{f['FS_AI_to_real']} | {'通过' if f['advance'] else '探索性'} |")
    if not any(f['advance'] for f in catalog):
        lines.extend(['','推荐保留已测 F_S 0.773。上表中如有新文件，供新增比较。'])
    lines.extend(['','当前为 seed17 的三组首轮结果。泛化复核包括 G2 与 320 像素处理条件。F1024 是后续条件性整组对照。',''])
    path = STUDY/'实验结果与候选.md'
    temporary = path.with_suffix('.tmp')
    temporary.write_text('\n'.join(lines),encoding='utf-8')
    c.replace(temporary,path)


def main():
    for variant in t.VARIANTS:
        receipt = c.load(t.folder(variant)/'training_complete.json')
        c.require(receipt['updates'] == 7000 and receipt['contract_sha256'] == c.sha(t.CONTRACT), 'Train receipt differs')
    contract = t.verify()
    prespecify_review()
    old.setup()
    all_states = {v:read_review_panels(v) for v in t.VARIANTS}
    frozen = {v:select_candidates(v,all_states[v],all_states[BASE],contract['microbatch']) for v in t.VARIANTS}
    freeze(DECISIONS/'before_cal.json',frozen)
    window_path = STUDY/'matched_window.json'
    window = c.load(window_path) if window_path.exists() else make_window()
    c.save(window_path,window)
    confirmed = confirm(frozen)
    selected = choose(confirmed,window)
    mechanism = intervention(confirmed,selected)
    c.save(STUDY/'generalization_review.json',{'comparison':confirmed,'coarse_intervention':mechanism})
    freeze(DECISIONS/'final_before_test.json',{'candidates':selected,'threshold':.5})
    catalog,reference = export(selected)
    report(window,confirmed,mechanism,catalog)
    recommendation = next((f for f in catalog if f['advance']),reference)
    c.save(STUDY/'completion.json', {'time':io.now(),'catalog':catalog,'historical_FS':reference,
           'recommendation':recommendation,'first_round_updates':21000,
           'F1024':'suggest_matched_followup' if any(f['advance'] for f in catalog) else 'no_followup_signal',
           'generalization_conditions':list(EXTRA),'uploaded':False})
    t.event('complete',candidates=len(catalog))


if __name__ == '__main__':
    try:
        main()
    except InterruptedError:
        t.event('paused')
    except Exception:
        t.event('review_failed',traceback=traceback.format_exc())
        raise

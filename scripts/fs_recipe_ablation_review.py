"""Evaluate and export only the predeclared b40 matches for the F_S ablations."""
from collections import Counter
import math
from pathlib import Path
import traceback

import numpy as np
import torch

from scripts import fs_recipe_ablation_train as t, v35_review as reference
from scripts.cross_scale_v28.data import loader, role

c, ROOT, STUDY = t.c, t.ROOT, t.STUDY
DECISIONS = STUDY/'decisions'
MAIN_BLOCK = 40
PANELS = ('P0_RAW','P1_J75','P2_PRE384','P3_MID384','U6')
SPLITS = ('select600','cal600')
NAMES = ('4 去缩放链','5 去微批交错','6 改为 224 裁切')


def predeclare():
    contract = t.verify()
    spec = {'training_contract_sha256':c.sha(t.CONTRACT),
            'review_sha256':c.sha(Path(__file__)),
            'review_dependencies':{x:c.sha(ROOT/x) for x in ('scripts/v35_review.py','scripts/v33_review.py',
                'scripts/v33_run.py','scripts/history_control_v22/data.py','scripts/robust_single_v19/data.py')},
            'baseline':contract['baseline'],'block':MAIN_BLOCK,'state':'raw','threshold':.5,
            'panels':list(PANELS),'splits':list(SPLITS),'ranking':'fixed checkpoint, no ranking',
            'test_template_sha256':c.sha(ROOT/'data/versions/ai_detection_20261125/sample_submission.csv')}
    reference.freeze(STUDY/'review_contract.json',spec)
    return spec


def candidates():
    identity = c.sha(t.CONTRACT)
    entries = {}
    for variant in t.VARIANTS:
        receipt = c.load(t.folder(variant)/'training_complete.json')
        cp = t.checkpoint(variant,MAIN_BLOCK)
        digest = c.sha(cp)
        c.require(receipt['updates']==7000 and receipt['contract_sha256']==identity and
                  receipt['checkpoint_sha256']==digest,'Missing matched checkpoint')
        entries[variant] = {'variant':variant,'block':MAIN_BLOCK,'state':'raw',
                            'checkpoint_sha256':digest,'center_crop':224 if variant==t.VARIANTS[2] else None}
    return entries


def evaluate(item,split,conditions):
    variant = item['variant']
    path = STUDY/'predictions'/variant/f'{split}.csv'
    receipt = path.with_suffix('.json')
    if split=='test1000':
        frozen = c.load(DECISIONS/'final_before_test.json')['candidates']
        c.require(frozen[variant]==item,'Unfrozen test checkpoint')
    if receipt.exists():
        before = c.load(receipt)
        c.require(before['candidate']==item and before['conditions']==list(conditions) and
                  before['prediction_sha256']==c.sha(path),'Prediction receipt differs')
        return path,before['metrics']
    cp = t.checkpoint(variant,MAIN_BLOCK)
    c.require(c.sha(cp)==item['checkpoint_sha256'],'Weights changed after selection')
    state = torch.load(cp,map_location='cpu',weights_only=True)
    c.require(state['variant']==variant and state['state']=='raw' and state['block']==MAIN_BLOCK and
              state['contract_sha256']==c.sha(t.CONTRACT),'Checkpoint identity differs')
    model = t.parent.model_for('FS32').cuda().eval()
    model.load_state_dict(state['model'],strict=True)
    all_rows,metrics = [],{}
    with torch.inference_mode():
        for panel in conditions:
            reference.check_pause()
            data = reference.Images(split,panel)
            rows = []
            for batch in loader(data,batch_size=8,workers=0):
                inputs = torch.stack(batch['images'])
                if item['center_crop'] is not None:
                    edge = item['center_crop']
                    start = (inputs.shape[-1]-edge)//2
                    inputs = inputs[:,:,start:start+edge,start:start+edge].contiguous()
                logits = t.old.base.normalized(inputs.cuda(non_blocking=True))
                logits = model(logits).flatten().float().tolist()
                for key,label,score in zip(batch['image_ids'],batch['labels'].tolist(),logits,strict=True):
                    row = data.rows[len(rows)]
                    c.require(key==row['image_id'] and math.isfinite(score),'Image order or value differs')
                    rows.append({'image_id':key,'label':int(label),'logit':score,'prediction':int(score>=0),
                                 'historical_size':row.get('historical_size',''),'condition':panel})
            c.require(len(rows)==len(data),'Incomplete predictions')
            if split!='test1000':
                metrics[panel] = reference.measure(rows)
            all_rows.extend(rows)
            t.event('evaluation',variant=variant,split=split,panel=panel)
    c.table(path,all_rows)
    c.save(receipt,{'candidate':item,'conditions':list(conditions),
                    'prediction_sha256':c.sha(path),'metrics':metrics})
    return path,metrics


def paired_comparison(before,after,panel):
    clean,variant = reference.match((before,after),panel)
    y = np.array([int(row['label']) for row in clean])
    p0 = np.array([int(row['prediction']) for row in clean])
    p1 = np.array([int(row['prediction']) for row in variant])
    wins = (p1==y) & (p0!=y)
    losses = (p0==y) & (p1!=y)
    delta = wins.astype(float)-losses.astype(float)
    random = np.random.default_rng(1736)
    sampled = delta[random.integers(0,len(y),size=(5000,len(y)))].mean(axis=1)
    return {'matched_images':len(y),'corrected':int(wins.sum()),'new_errors':int(losses.sum()),
            'accuracy_delta':float(delta.mean()),'paired_95_percentile_CI':np.quantile(sampled,[.025,.975]).tolist()}


def audit_export(entries):
    template = ROOT/'data/versions/ai_detection_20261125/sample_submission.csv'
    ids = [row['image_id'] for row in c.rows(template)]
    c.require(len(ids)==len(set(ids))==1000,'Incorrect official template')
    base_submission = ROOT/'research/hypotheses_v16_20261202/delivery/F_S/raw_block040/submission_V16_F_S_raw_block040_single_s17.csv'
    baseline = c.rows(base_submission)
    c.require([row['image_id'] for row in baseline]==ids,'Reference submission order differs')
    result = []
    for variant,item in entries.items():
        path,_ = evaluate(item,'test1000',('official',))
        rows = c.rows(path)
        c.require([row['image_id'] for row in rows]==ids,'Submission image order differs')
        values = [int(float(row['logit'])>=0) for row in rows]
        target = STUDY/'delivery'/f'submission_{variant}_s17_b040_rawBN.csv'
        c.table(target,[{'image_id':key,'label':value} for key,value in zip(ids,values,strict=True)])
        reread = c.rows(target)
        c.require(list(reread[0])==['image_id','label'] and [row['image_id'] for row in reread]==ids and
                  [int(row['label']) for row in reread]==values,'Export audit failed')
        flips = Counter((int(row['label']),p) for row,p in zip(baseline,values,strict=True))
        result.append({**item,'file':target.relative_to(ROOT).as_posix(),'sha256':c.sha(target),
                       'prediction_sha256':c.sha(path),'predicted_real':len(values)-sum(values),
                       'predicted_ai':sum(values),'vs_FS_real_to_ai':flips[0,1],'vs_FS_ai_to_real':flips[1,0],
                       'official_test_accuracy':None,'official_test_status':'unlabeled_not_submitted'})
    return result


def known_intervention():
    path = ROOT/'research/v35_20261212/generalization_review.json'
    source = c.load(path)
    comparison = source['coarse_intervention']
    modes = comparison['interventions']
    return {'source':path.relative_to(ROOT).as_posix(),'source_sha256':c.sha(path),'model':'V35-B pre-existing',
            'block':comparison['block'],'BN':comparison['state'],
            'TPR_at_10_percent_FPR':{panel:{'R_after_AREA':modes['swap'][panel]['metrics_after']['AI_at_FPR10'],
                                            'AREA_after_R':modes['swap'][panel]['metrics_before']['AI_at_FPR10']}
                                      for panel in ('P3_MID384','U6')}}


def write_report(result):
    control = result['control_metrics']
    lines = ['# PPT 第 8 页配方消融 4–6','',
             '统一采用 seed 17、fit6800、原版 Ferret-S、Raw BN、b40（7,000 步）和固定 0.5 阈值。'
             '原版权重逐张量核验为仓库 V16/V34 同一 b40 对照，历史自报比赛成绩 0.773。'
             '另一次手动重训自报 0.768，材料已不可用，未作为本轮配对分母。','',
             '| 组别 | select600 原图 Accuracy | cal600 原图 Accuracy | 相对实物对照 | cal600 P3 Accuracy | cal600 U6 Accuracy | 官方比赛 Accuracy |',
             '|---|---:|---:|---:|---:|---:|---|']
    s0 = control['select600']['P0_RAW']['accuracy']
    c0 = control['cal600']['P0_RAW']['accuracy']
    p0 = control['cal600']['P3_MID384']['accuracy']
    u0 = control['cal600']['U6']['accuracy']
    lines.append(f'| F_S 可复现对照 | {s0:.2%} | {c0:.2%} | 基准 | {p0:.2%} | {u0:.2%} | 历史自报 0.773 |')
    for name,item in zip(NAMES,result['candidates'],strict=True):
        by_split = result['experiments'][item['variant']]
        select = by_split['select600']['metrics']['P0_RAW']['accuracy']
        cal = by_split['cal600']['metrics']
        delta = by_split['cal600']['paired_to_baseline']['P0_RAW']['accuracy_delta']
        lines.append(f"| {name} | {select:.2%} | {cal['P0_RAW']['accuracy']:.2%} | {100*delta:+.2f} pp | "
                     f"{cal['P3_MID384']['accuracy']:.2%} | {cal['U6']['accuracy']:.2%} | 待官方评分 |")
    lines.extend(['','官方测试集只有图像和提交模板。本表的本地留出成绩不能填进官方 Accuracy 栏。','',
                  '第 5 组保持同一有效批 16 真 16 AI，只随机划分四个 8 张微批。第 6 组是在 M 处理后训练随机裁、推理中心裁，不拉伸；此比较的效应包含训练和推理视野同时改变。','',
                  '## 提交 CSV',''])
    for item in result['candidates']:
        lines.append(f"- [{Path(item['file']).name}](delivery/{Path(item['file']).name})，"
                     f"{item['predicted_real']} 真 / {item['predicted_ai']} AI。")
    intervention = result['optional_existing_intervention']
    lines.extend(['','## 已有的顺序干预','',
                  f"旧 V35-B b{intervention['block']} 的同权重诊断，"
                  "不等同于组合架构重训或跨种子结果。",''])
    for name,score in intervention['TPR_at_10_percent_FPR'].items():
        lines.append(f"- {name}，先 AREA 后提残差 {score['R_after_AREA']:.2%}，"
                     f"先提残差后 AREA {score['AREA_after_R']:.2%}。")
    (STUDY/'消融4至6_结果与提交.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


def main():
    if (STUDY/'completion.json').exists():
        return
    t.old.setup()
    reference.STUDY,reference.DECISIONS = STUDY,DECISIONS
    spec = predeclare()
    entries = candidates()
    reference.freeze(DECISIONS/'before_cal.json',{'candidates':entries,'rule':'fixed b40'})
    reference.freeze(DECISIONS/'final_before_test.json',{'candidates':entries,'threshold':.5})
    results,base = {},{}
    for split in SPLITS:
        saved = reference.archived('R',MAIN_BLOCK,split)
        c.require(saved is not None,'Matched baseline predictions unavailable')
        base_path,base[split] = saved
        c.require(set(PANELS)<=set(base[split]),'Matched baseline conditions missing')
        for variant,item in entries.items():
            new_path,metric = evaluate(item,split,PANELS)
            results.setdefault(variant,{})[split] = {'metrics':metric,'paired_to_baseline':{
                p:paired_comparison(base_path,new_path,p) for p in PANELS}}
    delivered = audit_export(entries)
    hist = Counter()
    for block in c.load(t.folder(t.VARIANTS[1])/'history.json'):
        hist.update(block['microbatch_AI_count_histogram'])
    result = {'review_contract':spec,'control_metrics':base,'experiments':results,'candidates':delivered,
              'random_microbatch_ai_histogram':dict(hist),'optional_existing_intervention':known_intervention(),
              'uploaded':False,'training_updates_total':21000}
    write_report(result)
    c.save(STUDY/'completion.json',result)
    t.event('complete',candidates=len(delivered),updates=21000)


if __name__=='__main__':
    try:
        main()
    except Exception:
        t.event('review_failed',traceback=traceback.format_exc())
        raise


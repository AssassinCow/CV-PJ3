"""Diagnose V35 checkpoint and running-BN sensitivity without changing delivery."""
import hashlib
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
import torch

from scripts import v35_review as review

t,c,ROOT = review.t,review.c,review.ROOT
SOURCE = t.STUDY
STUDY = SOURCE/'posthoc_checkpoint_diagnosis'
BLOCKS = {'A':(31,32,33,36,37,40),'B':(31,32,33,34,36,37,40)}
CMA = {'A':(32,40),'B':(32,34)}
PANELS = ('P0_RAW','P1_J75','P2_PRE384','P3_MID384','U6')
TARGETS = ('P3_MID384','U6')


def source_pred(variant,block,role,state='raw'):
    return SOURCE/'predictions'/variant/role/f'{state}_b{block:03}_normal.csv'


def record(variant,block,state):
    cp = review.cp_for(variant,block,state)
    return {'variant':variant,'block':block,'state':state,'mode':'normal','checkpoint_sha256':c.sha(cp)}


def reading(path,item,conditions):
    receipt = path.with_suffix('.json')
    if not path.is_file() or not receipt.is_file():
        return None
    saved = c.load(receipt)
    c.require(saved['prediction_sha256'] == c.sha(path) and
              saved['checkpoint_sha256'] == item['checkpoint_sha256'],'Existing diagnostic provenance differs')
    if set(conditions) <= set(saved['conditions']):
        return {key:saved['summary'][key] for key in conditions if key != 'official'}
    return None


def label_summary(item, split, conditions):
    variant,block,state = (item[k] for k in ('variant','block','state'))
    path = source_pred(variant,block,split,state)
    saved = reading(path,item,conditions)
    if saved is not None:
        return saved
    _,summary = review.evaluate(variant,block,split,conditions,state)
    return summary


def rows_for(role_stats):
    return {cond:{key:float(metrics[key]) for key in ('BA','AUC','BCE','real_recall','AI_recall','AI_at_FPR10')}
            for cond,metrics in role_stats.items()}


def summary(item,base):
    select_conditions=('P0_RAW','P3_MID384')
    select = rows_for(label_summary(item,'select600',select_conditions))
    cal = rows_for(label_summary(item,'cal600',PANELS))
    delta = review.legacy.differences(base,cal)
    anchors = {'clean_cost_ok':bool(review.legacy.cost_ok(delta)),
               'P3_FPR10_vs_FS40':delta['P3_MID384']['AI_at_FPR10'],
               'U6_FPR10_vs_FS40':delta['U6']['AI_at_FPR10'],
               'P3_AI_recall_vs_FS40':delta['P3_MID384']['AI_recall'],
               'U6_AI_recall_vs_FS40':delta['U6']['AI_recall']}
    return {**item,'select':select,'cal':cal,'against_FS40':anchors}


def local_rank(result):
    cal = result['cal']
    processed = tuple(cal[k] for k in TARGETS)
    return (result['against_FS40']['clean_cost_ok'],
            min(min(m['AI_recall'],m['real_recall']) for m in processed),
            sum(m['AI_at_FPR10'] for m in processed),
            -cal['P0_RAW']['BCE'])


def raw_scores(item,ids):
    variant,block,state = (item[key] for key in ('variant','block','state'))
    source = source_pred(variant,block,'test1000',state)
    if reading(source,item,('official',)) is None:
        source,_ = review.evaluate(variant,block,'test1000',('official',),state)
    rows = c.rows(source)
    logits = np.array([float(row['logit']) for row in rows])
    c.require([r['image_id'] for r in rows] == ids and len(logits) == 1000 and np.isfinite(logits).all(),
              'Diagnostic test IDs or values differ')
    return logits


def test_summary(reference_labels, anchor_logits, logits):
    predicts = logits >= 0
    raw_b32 = anchor_logits >= 0
    shift = logits-anchor_logits
    return {'AI':int(predicts.sum()),'real':int((~predicts).sum()),
            'vs_FS_real_to_AI':int((~reference_labels & predicts).sum()),
            'vs_FS_AI_to_real':int((reference_labels & ~predicts).sum()),
            'vs_own_b32_real_to_AI':int((~raw_b32 & predicts).sum()),
            'vs_own_b32_AI_to_real':int((raw_b32 & ~predicts).sum()),
            'vs_own_b32_mean_logit_delta':float(np.mean(shift)),
            'vs_own_b32_median_logit_delta':float(np.median(shift)),
            'vs_own_b32_logit_rank_spearman':float(spearmanr(anchor_logits,logits).statistic),
            'test_logit_sd':float(np.std(logits))}


def main():
    t.verify()
    study_preflight = c.load(SOURCE/'completion.json')
    c.require(study_preflight['updates'] == 14000,'V35 completion differs')
    review.old.setup()
    review.STUDY = STUDY
    review.DECISIONS = STUDY/'decisions'
    states = [record(v,b,s) for v in BLOCKS
              for s,bs in (('raw',BLOCKS[v]),('CMA',CMA[v])) for b in bs]
    spec = {'before_test_source_sha256':c.sha(SOURCE/'decisions/final_before_test.json'),
            'implementation_sha256':c.sha(Path(__file__)),'threshold':.5,
            'why':{'b31,b33':'adjacent controls around frozen b32','b36':'middle of late stable window',
                   'b37':'V34 late anchor','b40':'matched historical finish','B b34':'original RAW BCE role',
                   'CMA':'only states already calibrated by the frozen V35 review'},
            'candidates':states}
    review.freeze(STUDY/'registered_states.json',spec)
    review.freeze(review.DECISIONS/'before_cal.json',{'candidates':states,'use':'posthoc audit only'})
    _,ref = review.archived('R',40,'cal600')
    stats = []
    for item in states:
        stats.append(summary(item,ref))
        print('Done development',item['variant'],item['block'],item['state'],flush=True)
    picks = {}
    for v in BLOCKS:
        ranked = sorted((x for x in stats if x['variant']==v),key=local_rank,reverse=True)
        picks[v] = [{k:r[k] for k in ('variant','block','state','against_FS40')} for r in ranked]
    review.freeze(review.DECISIONS/'final_before_test.json',
                  {'candidates':states,'threshold':.5,'local_order_for_diagnosis':picks,
                   'policy':'all registered diagnostic states only; original V35 delivery unchanged'})
    source = Path(study_preflight['historical_FS']['path'])
    c.require(c.sha(source)==study_preflight['historical_FS']['sha256'],'Reference F_S submission differs')
    ids = [r['image_id'] for r in c.rows(ROOT/'data/versions/ai_detection_20261125/sample_submission.csv')]
    fs = c.rows(source)
    c.require([r['image_id'] for r in fs] == ids,'Reference test order differs')
    fs_labels = np.array([int(x['label'])==1 for x in fs])
    for v in BLOCKS:
        anchor = next(x for x in states if x['variant']==v and x['block']==32 and x['state']=='raw')
        raw_b32 = raw_scores(anchor,ids)
        for item in stats:
            if item['variant'] != v:
                continue
            logits = raw_scores(item,ids)
            item['unlabeled_test'] = test_summary(fs_labels,raw_b32,logits)
            print('Done fixed-threshold test inference',v,item['block'],item['state'],item['unlabeled_test']['AI'],flush=True)
    c.save(STUDY/'diagnosis.json',{'threshold':.5,'baseline_AI':int(fs_labels.sum()),
                                  'local_ranking':picks,'results':stats,
                                  'uploaded':False,'training_updates':0})
    c.table(STUDY/'checkpoint_summary.csv',[{'model':row['variant'],'block':row['block'],'BN':row['state'],
             **row['unlabeled_test'],
             **{f'{key}_{metric}':row['cal'][key][metric] for key in ('P0_RAW',*TARGETS)
                for metric in ('BA','AUC','real_recall','AI_recall','AI_at_FPR10')},
             **row['against_FS40']} for row in stats])


if __name__ == '__main__':
    main()


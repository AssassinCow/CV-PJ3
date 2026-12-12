"""Read-only saved-artifact verification; no training, images or leaderboard access."""
from collections import Counter
import json
import math
import numpy as np
import torch

from local_bag_v26 import common as c
from local_bag_v26.evaluation import summarize


def run():
    c.verify_contract()
    history=c.load(c.RUN/'history.json')
    c.require(len(history)==c.BLOCKS,'history length')
    fit={r['image_id']:int(r['label']) for r in c.role('fit6800')}
    expected_dev=c.role('select600')
    identities=[r['image_id'] for r in expected_dev]
    checked_exposures=checked_predictions=0
    for block,record in enumerate(history,1):
        c.require(record['block']==block and record['global_step']==block*c.BLOCK_STEPS,'step accounting')
        checkpoint=c.RUN/f'checkpoints/raw/block{block:03d}.pt'
        c.require(c.sha(checkpoint)==record['checkpoint_sha256'],'checkpoint digest')
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        c.require(saved['kind']=='raw' and saved['global_step']==block*c.BLOCK_STEPS,'checkpoint identity')
        c.require(saved['contract_sha256']==c.sha(c.STATE/'contract.json'),'checkpoint contract')
        c.require(all(torch.isfinite(t).all() for t in saved['model'].values()),'checkpoint nonfinite')
        exposures=c.read_rows(c.RUN/f'exposure/block{block:03d}.csv')
        c.require(len(exposures)==c.BLOCK_STEPS*32,'exposure count')
        for offset in range(c.BLOCK_STEPS):
            batch=exposures[offset*32:(offset+1)*32]
            c.require({int(r['step']) for r in batch}=={(block-1)*c.BLOCK_STEPS+offset},'exposure step')
            c.require(sum(int(r['label']) for r in batch)==16,'exposure class balance')
            for pair in range(16):
                a,b=batch[pair*2:pair*2+2]
                c.require(a['ticket']==b['ticket'] and a['label']=='0' and b['label']=='1','class ticket pairing')
            for row in batch:
                c.require(row['image_id'] in fit and int(row['label'])==fit[row['image_id']],'training role leakage')
                params=json.loads(row['ticket'])
                c.require(75<=params['quality']<=98 and 410<=params['edge']<=512,'augmentation bounds')
                c.require(len(params['coordinates_yx'])==4,'train patch count')
                for i,(y,x) in enumerate(params['coordinates_yx']):
                    qr,qc=divmod(i,2)
                    c.require(qr*256<=y<=qr*256+128 and qc*256<=x<=qc*256+128,'patch quadrant')
        checked_exposures+=len(exposures)
        path=c.RUN/f'predictions/select600/block{block:03d}_raw_grid16.csv'
        rr=c.read_rows(path)
        receipt=c.load(path.with_suffix('.json'))
        c.require(c.sha(path)==receipt['prediction_sha256'] and receipt['checkpoint_sha256']==record['checkpoint_sha256'],'development receipt')
        c.require(len(rr)==600*len(c.CONDITIONS),'development row count')
        normalized=[]
        for condition in c.CONDITIONS:
            rows=[r for r in rr if r['condition']==condition]
            c.require([r['image_id'] for r in rows]==identities,'development order')
            for row,reference in zip(rows,expected_dev):
                logit=float(row['logit'])
                c.require(int(row['label'])==int(reference['label']) and math.isfinite(logit),'development labels/logit')
                c.require(int(row['prediction'])==int(logit>=0),'development threshold')
                normalized.append({**row,'label':int(row['label']),'prediction':int(row['prediction']),'logit':logit})
        measured=summarize(normalized)
        for group in ('raw','pressure'):
            for key in ('BA','AUC','BCE','real_recall','AI_recall'):
                c.require(abs(measured[group][key]-record['summary'][group][key])<1e-12,'saved summary differs')
        checked_predictions+=len(rr)
        if block%10==0:
            c.status('audit_saved_trajectory',blocks_checked=block,total_blocks=c.BLOCKS)
    bn=c.load(c.STATE/'calibration/receipt.json')
    for block in bn['blocks']:
        raw=torch.load(c.RUN/f'checkpoints/raw/block{block:03d}.pt',map_location='cpu',weights_only=False)['model']
        derived=torch.load(c.RUN/f'checkpoints/derived/block{block:03d}_CMA.pt',map_location='cpu',weights_only=False)['model']
        for key in raw:
            if not key.endswith(('running_mean','running_var','num_batches_tracked')):
                c.require(torch.equal(raw[key],derived[key]),'BN changed learned state')
    frozen=c.load(c.STATE/'decisions/final_before_test.json')
    catalog=c.load(c.STATE/'delivery/submission_catalog.json')
    ids=[r['image_id'] for r in c.read_rows(c.ROOT/'data/versions/ai_detection_20261125/sample_submission.csv')]
    prediction_lookup={}
    for item in frozen['finalists']:
        path=c.STATE/'delivery'/(item['tag']+'_predictions.csv')
        rr=c.read_rows(path)
        receipt=c.load(path.with_suffix('.json'))
        c.require(c.sha(path)==receipt['prediction_sha256'] and receipt['checkpoint_sha256']==item['checkpoint_sha256'],'test receipt')
        lookup={r['image_id']:r for r in rr}
        c.require(set(lookup)==set(ids),'test ID set')
        for r in rr:
            p=float(r['probability'])
            c.require(math.isfinite(p) and 0<=p<=1 and int(r['prediction'])==int(p>=.5),'test probability')
        prediction_lookup[item['tag']]=lookup
    for row in catalog:
        path=c.ROOT/row['file']
        c.require(c.sha(path)==row['sha256'],'submission digest')
        rr=c.read_rows(path)
        c.require(len(rr)==1000 and [r['image_id'] for r in rr]==ids,'submission IDs/order')
        c.require(set(rr[0])=={'image_id','label'} and set(r['label'] for r in rr)<={'0','1'},'submission schema')
        if row['kind']=='single':
            c.require(all(int(r['label'])==int(float(prediction_lookup[row['tag']][r['image_id']]['probability'])>=.5) for r in rr),'single submission labels')
    spec=frozen['fusion']
    c.require(c.sha(c.ROOT/spec['FS_file'])==spec['FS_sha256'],'FS source digest')
    old={r['image_id']:r for r in c.read_rows(c.ROOT/spec['FS_file']) if r.get('condition','P0_RAW')=='P0_RAW'}
    system=next(r for r in catalog if r['kind']=='two_model_system')
    for row in c.read_rows(c.ROOT/system['file']):
        identity=row['image_id']
        p=(float(old[identity]['probability'])+float(prediction_lookup[spec['new_tag']][identity]['probability']))/2
        c.require(int(row['label'])==int(p>=.5),'fixed fusion differs')
    full=torch.load(c.RUN/'last.pt',map_location='cpu',weights_only=False)
    endpoint=torch.load(c.RUN/f'checkpoints/raw/block{c.BLOCKS:03d}.pt',map_location='cpu',weights_only=False)
    c.require(full['global_step']==c.UPDATES and all(torch.equal(full['model'][k],v) for k,v in endpoint['model'].items()),'full recovery endpoint')
    c.verify_contract()
    result={'passed':True,'time':c.now(),'ordinary_checkpoints_checked':c.BLOCKS,'formal_updates':c.UPDATES,
        'image_exposure_rows_checked':checked_exposures,'patch_exposures':checked_exposures*4,
        'development_prediction_rows_checked':checked_predictions,'candidate_BN_states_checked':len(bn['blocks']),
        'BN_learnable_parameters_bitwise_unchanged':True,'official_submissions_checked':len(catalog),
        'fixed_equal_probability_fusion_verified':True,'source_contract_verified':True,
        'test_statistics_used_for_selection':False,'external_scores_not_obtained':True,
        'no_new_images_or_model_inference_in_this_audit':True}
    c.save(c.STATE/'checks/final_audit.json',result)
    return result

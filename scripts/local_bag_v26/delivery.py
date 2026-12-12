from collections import Counter
import gc
import hashlib
import numpy as np
import torch
from torch import nn

from local_bag_v26 import common as c
from local_bag_v26.data import TrainingBags, Sampler, loader
from local_bag_v26.evaluation import evaluate, predict_test, metrics
from local_bag_v26.models import make


def load_model(path):
    saved=torch.load(path,map_location='cpu',weights_only=False)
    c.require(saved.get('kind') in ('raw','CMA_trainBN'),'ordinary weights required')
    model=make().cuda().eval()
    model.load_state_dict(saved['model'],strict=True)
    return model


def candidate_blocks():
    path=c.STATE/'decisions/candidate_roles.json'
    history=c.load(c.RUN/'history.json')
    c.require(len(history)==c.BLOCKS and history[-1]['global_step']==c.UPDATES,'training incomplete')
    roles={
        'RAW_BCE':min(history,key=lambda r:(r['summary']['raw']['BCE'],-r['summary']['raw']['BA'],r['block']))['block'],
        'RAW_ACC':min(history,key=lambda r:(-r['summary']['raw']['BA'],r['summary']['raw']['BCE'],r['block']))['block'],
        'PRESSURE':min(history,key=lambda r:(-r['summary']['pressure']['BA'],-r['summary']['pressure']['AUC'],r['summary']['pressure']['BCE'],r['block']))['block'],
        'ENDPOINT':c.BLOCKS}
    record={'roles':roles,'all_blocks_reviewed':c.BLOCKS,'early_pressure_candidate_warning':roles['PRESSURE']<=4,
        'test_used':False,'test_count_used':False,'time_frozen':c.load(path)['time_frozen'] if path.exists() else c.now()}
    c.freeze(path,record)
    c.table(c.STATE/'selection/all_blocks.csv',[{'block':r['block'],'global_step':r['global_step'],
        'roles':'|'.join(k for k,v in roles.items() if v==r['block']),
        **{'raw_'+k:r['summary']['raw'][k] for k in ('BA','AUC','BCE','real_recall','AI_recall')},
        **{'pressure_'+k:r['summary']['pressure'][k] for k in ('BA','AUC','BCE','real_recall','AI_recall')},
        'checkpoint_sha256':r['checkpoint_sha256']} for r in history])
    return sorted(set(roles.values()))


def derive_BN(blocks):
    receipt=c.STATE/'calibration/receipt.json'
    if receipt.exists():
        saved=c.load(receipt)
        c.require(saved['blocks']==blocks,'BN candidate blocks changed')
        for path,expected in saved['artifacts_sha256'].items():
            c.require(c.sha(c.ROOT/path)==expected,'BN artifact changed')
        return
    models,original={},{}
    for block in blocks:
        path=c.RUN/f'checkpoints/raw/block{block:03d}.pt'
        original[block]=torch.load(path,map_location='cpu',weights_only=False)['model']
        model=load_model(path).requires_grad_(False)
        for module in model.modules():
            if isinstance(module,nn.modules.batchnorm._BatchNorm):
                module.reset_running_stats()
                module.momentum=None
                module.train()
        models[block]=model
    dataset=TrainingBags(c.role('fit6800'))
    batches=loader(dataset,sampler=Sampler(dataset.rows,start_step=c.UPDATES,steps=80),
                   workers=c.load(c.STATE/'checks/preflight.json')['workers'])
    manifest=[]
    digest=hashlib.sha256()
    c.status('BN_calibration_started',blocks=blocks,image_exposures=2560,patch_exposures=10240,micro_images=8)
    with torch.inference_mode():
        for bi,batch in enumerate(batches):
            for start in range(0,32,8):
                c.require(int(batch['labels'][start:start+8].sum())==4,'BN class balance')
                bags=batch['images'][start:start+8].cuda(non_blocking=True).float().div_(255)
                for model in models.values():
                    c.require(bool(torch.isfinite(model(bags)).all()),'BN nonfinite')
                for image,meta in zip(batch['images'][start:start+8],batch['metadata'][start:start+8]):
                    pixels=image.permute(0,2,3,1).contiguous().numpy().tobytes()
                    c.require(hashlib.sha256(pixels).hexdigest()==meta['pixel_sha256'],'BN pixel digest')
                    digest.update(pixels)
                    manifest.append({'exposure':len(manifest),'microbatch':bi*4+start//8,**meta})
            if bi%20==0 or bi==79:
                c.status('BN_calibration',batches=bi+1,total_batches=80,blocks=blocks)
    c.require(len(manifest)==2560,'BN exposure count')
    manifest_path=c.STATE/'calibration/exposures.csv'
    c.table(manifest_path,manifest)
    artifacts=[manifest_path]
    checks={}
    for block,model in models.items():
        result=c.cpu_state(model)
        changed=[k for k in result if not torch.equal(result[k],original[block][k])]
        c.require(all(k.endswith(('running_mean','running_var','num_batches_tracked')) for k in changed),'BN changed parameter')
        counts=[int(v) for k,v in result.items() if k.endswith('num_batches_tracked')]
        c.require(set(counts)=={320},'BN update count')
        path=c.RUN/f'checkpoints/derived/block{block:03d}_CMA.pt'
        c.checkpoint(path,{'model':result,'kind':'CMA_trainBN','block':block,
            'source_checkpoint_sha256':c.sha(c.RUN/f'checkpoints/raw/block{block:03d}.pt'),
            'contract_sha256':c.sha(c.STATE/'contract.json'),'exposure_sha256':c.sha(manifest_path),
            'pixel_stream_sha256':digest.hexdigest()})
        reloaded=torch.load(path,map_location='cpu',weights_only=False)['model']
        c.require(all(torch.equal(result[k],reloaded[k]) for k in result),'BN serialization mismatch')
        artifacts.append(path)
        checks[str(block)]={'all_learnable_parameters_unchanged':True,'changed_buffer_keys':changed,
                           'BN_modules':len(counts),'BN_updates':320,'reload_exact':True}
    c.save(receipt,{'blocks':blocks,'image_exposures':2560,'patch_exposures':10240,
        'unique_IDs':len({m['image_id'] for m in manifest}),'classes':dict(Counter(m['label'] for m in manifest)),
        'method':'cumulative_batch_statistics_not_layerwise_Welford','checks':checks,
        'pixel_stream_sha256':digest.hexdigest(),'artifacts_sha256':{str(p.relative_to(c.ROOT)).replace('\\','/'):c.sha(p) for p in artifacts}})
    del models,original,model,batches,dataset,result,reloaded
    gc.collect()
    torch.cuda.empty_cache()


def descriptor(block,bn):
    path=c.RUN/(f'checkpoints/raw/block{block:03d}.pt' if bn=='raw' else f'checkpoints/derived/block{block:03d}_CMA.pt')
    return {'block':block,'BN':bn,'tag':f'block{block:03d}_{bn}_grid16','patches':16,'aggregation':'mean_logit',
        'checkpoint':str(path.relative_to(c.ROOT)).replace('\\','/'),'checkpoint_sha256':c.sha(path)}


def review_states(blocks):
    path=c.STATE/'selection/states.json'
    if path.exists():
        return c.load(path)
    states=[]
    for block in blocks:
        for bn in ('raw','CMA'):
            item=descriptor(block,bn)
            model=load_model(c.ROOT/item['checkpoint'])
            c.status('deployment_state_review',role='select600',**item)
            measured=evaluate(model,'select600',item['tag'],item['checkpoint_sha256'])
            states.append({**item,'summary':measured})
            del model
            gc.collect()
            torch.cuda.empty_cache()
    c.save(path,states)
    c.table(c.STATE/'selection/deployment_state_metrics.csv',[{'tag':s['tag'],'block':s['block'],'BN':s['BN'],
        **{'raw_'+k:s['summary']['raw'][k] for k in ('BA','AUC','BCE','real_recall','AI_recall')},
        **{'pressure_'+k:s['summary']['pressure'][k] for k in ('BA','AUC','BCE','real_recall','AI_recall')}} for s in states])
    return states


def state_labels(s):
    return tuple(int(r['prediction']) for r in c.read_rows(c.RUN/'predictions/select600'/(s['tag']+'.csv')))


def finalists(states):
    path=c.STATE/'decisions/finalists_before_cal.json'
    if path.exists():
        return c.load(path)['finalists']
    first=min(states,key=lambda s:(s['summary']['raw']['BCE'],-s['summary']['raw']['BA'],s['block'],s['tag']))
    selected=[{**first,'selection_path':'raw_BCE'}]
    def dominates(a,b):
        av=[a['summary'][g]['BA'] for g in ('raw','pressure')]
        bv=[b['summary'][g]['BA'] for g in ('raw','pressure')]
        return all(x>=y for x,y in zip(av,bv)) and any(x>y for x,y in zip(av,bv))
    pareto=[s for s in states if not any(dominates(t,s) for t in states)]
    alternatives=sorted(pareto,key=lambda s:(-s['summary']['pressure']['BA'],-s['summary']['pressure']['AUC'],
                                            s['summary']['raw']['BCE'],s['block'],s['tag']))
    for item in alternatives:
        if item['tag']!=first['tag'] and state_labels(item)!=state_labels(first):
            selected.append({**item,'selection_path':'pressure_Pareto'})
            break
    c.freeze(path,{'finalists':selected,'Pareto_tags':[s['tag'] for s in pareto],
        'threshold':.5,'test_used':False,'cal_used':False,'time':c.now(),'no_test_count_penalty':True})
    return selected


def delayed_review(selected):
    path=c.STATE/'decisions/final_before_test.json'
    if path.exists():
        return c.load(path)
    reviewed=[]
    for item in selected:
        model=load_model(c.ROOT/item['checkpoint'])
        c.status('delayed_review',tag=item['tag'],role='cal600')
        measured=evaluate(model,'cal600',item['tag'],item['checkpoint_sha256'])
        reviewed.append({**item,'cal600':measured})
        del model
        gc.collect()
        torch.cuda.empty_cache()
    swapped=False
    if len(reviewed)==2:
        av=[reviewed[0]['cal600'][g]['BA'] for g in ('raw','pressure')]
        bv=[reviewed[1]['cal600'][g]['BA'] for g in ('raw','pressure')]
        if all(y>=x for x,y in zip(av,bv)) and any(y>x for x,y in zip(av,bv)):
            reviewed.reverse()
            swapped=True
    old=c.ROOT/'runs/V22_M_OLD_s17/predictions/test1000/block040.csv'
    c.require(old.exists(),'frozen FS probabilities missing')
    result={'finalists':reviewed,'cal_dominance_order_swap':swapped,
        'cal600_used_for_order_not_independent_test':True,'threshold':.5,'test_used':False,
        'time_frozen':c.now(),'contract_sha256':c.sha(c.STATE/'contract.json'),
        'fusion':{'new_tag':reviewed[0]['tag'],'FS_file':str(old.relative_to(c.ROOT)).replace('\\','/'),
                  'FS_sha256':c.sha(old),'probability_weights':[.5,.5],'search':False}}
    c.freeze(path,result)
    return result


def export_all(frozen):
    template=c.read_rows(c.ROOT/'data/versions/ai_detection_20261125/sample_submission.csv')
    ids=[r['image_id'] for r in template]
    c.require(len(ids)==len(set(ids))==1000,'official template identity')
    catalog=[]
    predictions={}
    def export(tag,lookup,kind,priority,extra):
        c.require(set(lookup)==set(ids),'test/template ID mismatch')
        rows=[{'image_id':identity,'label':int(float(lookup[identity]['probability'])>=.5)} for identity in ids]
        path=c.STATE/'delivery'/('submission_V26_LOCAL_RGB_BAG_s17_'+tag+'.csv')
        c.table(path,rows)
        replay=c.read_rows(path)
        c.require(len(replay)==1000 and [r['image_id'] for r in replay]==ids,'submission ID/order mismatch')
        c.require(set(replay[0])=={'image_id','label'} and set(r['label'] for r in replay)<={'0','1'},'submission format')
        catalog.append({'tag':tag,'kind':kind,'priority':priority,'file':str(path.relative_to(c.ROOT)).replace('\\','/'),
            'sha256':c.sha(path),'predicted_AI':sum(r['label'] for r in rows),'classification_threshold':.5,
            'external_score':None,**extra})
    for i,item in enumerate(frozen['finalists']):
        c.status('test_export',tag=item['tag'],patches=16)
        model=load_model(c.ROOT/item['checkpoint'])
        records=predict_test(model,item['tag'],item['checkpoint_sha256'])
        lookup={r['image_id']:r for r in records}
        predictions[item['tag']]=lookup
        export(item['tag'],lookup,'single',i+1,{'checkpoint_sha256':item['checkpoint_sha256'],'BN':item['BN']})
        del model
        gc.collect()
        torch.cuda.empty_cache()
    spec=frozen['fusion']
    c.require(c.sha(c.ROOT/spec['FS_file'])==spec['FS_sha256'],'FS prediction source changed')
    old={r['image_id']:r for r in c.read_rows(c.ROOT/spec['FS_file']) if r.get('condition','P0_RAW')=='P0_RAW'}
    c.require(set(old)==set(ids),'FS test identities differ')
    new=predictions[spec['new_tag']]
    combined={identity:{'image_id':identity,'probability':(float(old[identity]['probability'])+float(new[identity]['probability']))/2} for identity in ids}
    c.require(all(np.isfinite(float(r['probability'])) and 0<=float(r['probability'])<=1 for r in combined.values()),'fusion nonfinite')
    fusion_tag=spec['new_tag']+'_plus_FS_equal_probability'
    c.table(c.STATE/'delivery'/(fusion_tag+'_predictions.csv'),list(combined.values()))
    export(fusion_tag,combined,'two_model_system',3,{'FS_prediction_sha256':spec['FS_sha256'],'new_tag':spec['new_tag']})
    c.save(c.STATE/'delivery/submission_catalog.json',catalog)
    # CSV needs uniform fields across single-model and system records.
    keys=list(dict.fromkeys(k for row in catalog for k in row))
    c.table(c.STATE/'delivery/submission_catalog.csv',[{k:row.get(k) for k in keys} for row in catalog])
    c.save(c.STATE/'delivery/FS_agreement_descriptive_only.json',{'not_used_for_selection':True,
        'does_not_establish_complementarity':True,'states':[{'tag':tag,
        'agreement':sum(int(float(v['probability'])>=.5)==int(old[identity]['prediction']) for identity,v in lookup.items())/1000}
        for tag,lookup in predictions.items()]})
    return catalog


def baseline_reference():
    source=c.ROOT/'runs/V22_M_OLD_s17/predictions/select600/block040.csv'
    rr=c.read_rows(source)
    conditions={}
    for condition in c.CONDITIONS:
        rows=[r for r in rr if r['condition']==condition]
        c.require(len(rows)==600,'FS panel condition missing')
        conditions[condition]=metrics([int(r['label']) for r in rows],[float(r['logit']) for r in rows])
    record={'source':str(source.relative_to(c.ROOT)).replace('\\','/'),'source_sha256':c.sha(source),
            'conditions':conditions,'raw':conditions['P0_RAW'],
            'pressure':{k:float(np.mean([conditions[condition][k] for condition in c.PRESSURE])) for k in ('BA','AUC','BCE','real_recall','AI_recall')},
            'pressure_conditions':list(c.PRESSURE),'existing_predictions_only':True}
    c.save(c.STATE/'references/FS_same_panel.json',record)
    return record


def report(frozen,catalog):
    h=c.load(c.RUN/'history.json')
    ref=baseline_reference()
    lines=['# V26局部RGB图像级聚合：执行完成','',
        '一条fit6800从零训练，12000更新；未全量重训、未自动上传。外部成绩仍未知。',
        '训练4块/图平均logit后计算图像损失，推理16块网格平均logit；普通权重，无FFT/色度/EMA/SWA。',
        '主处理均值为P1/P2/P3/U4/U6，WebP单列；同600图多处理不等于独立4200图。','',
        '| 顺序 | 状态 | select原图BA | select处理BA | cal原图BA | cal处理BA |',
        '|---|---|---:|---:|---:|---:|']
    for i,s in enumerate(frozen['finalists']):
        lines.append(f"| {i+1} | {s['tag']} | {s['summary']['raw']['BA']*100:.2f}% | {s['summary']['pressure']['BA']*100:.2f}% | {s['cal600']['raw']['BA']*100:.2f}% | {s['cal600']['pressure']['BA']*100:.2f}% |")
    lines+=['',f"旧F_S同面板单视图：原图BA {ref['raw']['BA']*100:.2f}%，五项处理BA {ref['pressure']['BA']*100:.2f}%。",
        'cal600是历史开发数据中的延后复核角色，参与顺序选择，不能称独立外部测试。','',
        '## 提交文件','']
    for row in catalog:
        lines.append(f"- {row['kind']}：`{row['file']}`；SHA256 `{row['sha256']}`。")
    lines+=['','系统文件固定新主候选与F_S概率1:1平均，无融合权重搜索，单模与系统成绩必须分开。',
        '测试AI占比与一致率仅在候选冻结后描述，不用于重新选点或调整阈值。','',
        '## 预算与限制','',f"- {sum(p.numel() for p in make().parameters()):,}参数，{c.UPDATES*32:,}图像曝光、{c.UPDATES*32*4:,}块曝光，约{c.UPDATES*32/6800:.2f}次等效图像遍历。",
        f"- 纯训练累计{sum(v['training_seconds'] for v in h):.1f}秒；块间开发评价累计{sum(v['evaluation_seconds'] for v in h):.1f}秒，预检和交付另计。",
        '- 组合同时改变主干、上下文、监督、处理和预算，若提高暂不能单独归因。',
        '- 局部块不保证去除语义；训练4块与推理16块存在聚合分布差异；没有跨种子复现。',
        '- `selection/all_blocks.csv`、`selection/deployment_state_metrics.csv`保存全部选点证据；`checks/final_audit.json`保存验收。']
    (c.STATE/'完成报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def finish():
    c.verify_contract()
    c.require((c.RUN/'training_complete.json').exists(),'training incomplete')
    if (c.STATE/'completion.json').exists():
        c.require(c.load(c.STATE/'completion.json')['complete'],'invalid completion')
        return
    c.setup()
    blocks=candidate_blocks()
    derive_BN(blocks)
    states=review_states(blocks)
    selected=finalists(states)
    frozen=delayed_review(selected)
    catalog=export_all(frozen)
    c.verify_contract()
    report(frozen,catalog)
    from local_bag_v26.audit import run as audit
    result=audit()
    c.require(result['passed'],'final audit failed')
    c.save(c.STATE/'completion.json',{'complete':True,'time':c.now(),'formal_training_runs':1,
        'fit_images':6800,'full_refit':False,'updates':c.UPDATES,'blocks':c.BLOCKS,
        'candidate_blocks':blocks,'deployment_states_reviewed':len(states),
        'selected_states':[s['tag'] for s in frozen['finalists']],'submissions_exported':len(catalog),
        'submissions_uploaded':0,'ordinary_weights_only':True,'test_statistics_not_used_for_selection':True,
        'contract_sha256':c.sha(c.STATE/'contract.json'),'audit_passed':True})
    c.status('complete',selected=[s['tag'] for s in frozen['finalists']],exports=len(catalog))

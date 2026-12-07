from collections import Counter
import gc
import json
import math
from pathlib import Path
import shutil

import numpy as np
import torch

import transfer_v13_common as common
from transfer_v13_models import model_for
from evidence_v9_existing import location, fuse
from transfer_v12_review import paired_bootstrap


ROOT, STATE = common.ROOT, common.STATE
parent, shared, bridge = common.parent, common.shared, common.bridge


def predictions(variant, kind, block, role='dev'):
    folder = parent.RUNS['B0'] if variant == 'B0' else common.prior.RUNS['D0'] if variant == 'D0' else ROOT / 'runs/V11_P1_s17' if variant == 'V11_P1' else common.RUNS[variant]
    return common.numeric(common.read_rows(folder / f'{role}/{kind}/epoch{block:03d}.csv'))


def aligned(first, second):
    mapping = {row['image_id']: row for row in second}
    common.require(set(mapping) == {row['image_id'] for row in first}, 'Comparison image sets differ')
    result = [mapping[row['image_id']] for row in first]
    common.require(all(left['label'] == right['label'] for left, right in zip(first,result)), 'Comparison labels differ')
    return result


def initial_audit():
    receipt = STATE / 'initial_submissions/verification.json'
    if receipt.exists():
        return common.load(receipt)
    template = common.read_rows(parent.experiment.runtime.DATA / 'sample_submission.csv')
    files = {'H2_source400': 'research/evidence_v9_20261129/delivery/H2/raw_step400/submission_V9_H2_raw_step400_GJ34_FR18_source_s17.csv',
             'B0_raw040': 'research/training_pool_v7_20261128/primary_pairs/B0/submission_P68_B0_raw_block040_s17.csv',
             'B0_EMA040': 'research/training_pool_v7_20261128/primary_pairs/B0/submission_P68_B0_ema_block040_s17.csv',
             'B0_EMA040_FR18': 'research/evidence_v9_20261129/existing/P1/submission_V9_P1_s17.csv',
             'X0_raw032_FR18': 'research/exploration_v10_20261129/delivery/X0/raw_block032/submission_V10_X0_raw_block032_FR18_equal_s17.csv',
             'X1_raw037_FR18': 'research/exploration_v10_20261129/delivery/X1/raw_block037/submission_V10_X1_raw_block037_FR18_equal_s17.csv'}
    known = {row['submission_sha256']: float(row['competition_accuracy']) for row in common.read_rows(ROOT / 'research/exploration_v11_20261130/latest_reported_scores.csv')}
    output = []
    for name, relative in files.items():
        path = ROOT / relative
        common.require(path.exists(), 'Missing prior submission: ' + relative)
        rows = common.read_rows(path)
        common.require(list(rows[0]) == ['image_id','label'] and len(rows)==1000 and [row['image_id'] for row in rows]==[row['image_id'] for row in template]
                       and set(row['label'] for row in rows)<={'0','1'}, 'Invalid prior official CSV')
        destination = STATE / 'initial_submissions' / path.name
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,destination)
        digest = common.digest(path)
        output.append({'candidate': name, 'source':relative, 'submission':str(destination.relative_to(ROOT)), 'sha256':digest,
                       'predicted_AI':sum(int(row['label']) for row in rows), 'competition_accuracy':known.get(digest),
                       'status':'already_registered' if digest in known else 'no_registered_feedback_verify_before_upload'})
    common.table(STATE/'initial_submissions/catalog.csv',output)
    proof={'passed':True,'rows':output,'automatic_upload':False,'new_training_updates':0}
    common.save(receipt,proof)
    common.freeze(STATE/'review_protocol.json',{'registered_at':common.timestamp(),'script_sha256':common.digest(Path(__file__)),
                  'selection':'dev_BCE_raw_and_EMA;early5to20_raw;fixed35_or_A1fixed34;Lraw41and50',
                  'test_statistics_used_for_selection':False,'combination_rule':common.load(STATE/'contract.json')['combination_gate'],
                  'paired_bootstrap_iterations':2000,'F8_requires_manual_competition_feedback':True})
    common.event('initial_submission_audit_completed',files=len(output))
    return proof


def candidates(variant):
    history=bridge.read_metrics(common.RUNS[variant]/'metrics.jsonl')
    config=common.load(common.RUNS[variant]/'config.json')
    common.require(len(history)==config['end_block']-config['start_block'], 'Incomplete trajectory')
    roles=[('raw_dev_BCE_best','raw',min(history,key=lambda row:(row['weights']['raw']['dev']['bce'],row['block']))),
           ('EMA_dev_BCE_best','ema',min([row for row in history if row['block']>5],key=lambda row:(row['weights']['ema']['dev']['bce'],row['block'])))]
    if config['start_block']:
        roles += [('continuation_first41','raw',history[0]),('matched50','raw',history[-1])]
    else:
        roles += [('early5to20_BCE_best','raw',min(history[4:20],key=lambda row:(row['weights']['raw']['dev']['bce'],row['block']))),
                  ('matched34' if variant=='A1' else 'matched35','raw',history[33 if variant=='A1' else 34])]
    selected={}
    for role,kind,record in roles:
        item=selected.setdefault((kind,record['block']),{'variant':variant,'kind':kind,'block':record['block'],'roles':[],
                                                       'scores':record['weights'][kind]})
        item['roles'].append(role)
    result={'candidates':list(selected.values()),'test_statistics_used_for_selection':False,'target_used_for_selection':False,
            'threshold':.5,'competition_accuracy':None}
    common.freeze(STATE/f'delivery/{variant}/selection_freeze.json',result)
    return result['candidates']


def replay(variant,kind,block):
    folder=STATE/f'delivery/{variant}/{kind}_block{block:03d}'
    proof=folder/'replay_verification.json'
    if proof.exists():
        return common.load(proof)
    checkpoint=common.RUNS[variant]/f'checkpoints/{kind}/epoch{block:03d}.pt'
    expected=common.load(common.RUNS[variant]/f'verification/{kind}/epoch{block:03d}.json')
    common.require(common.digest(checkpoint)==expected['checkpoint_sha256'],'Frozen checkpoint identity mismatch')
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    model=model_for(variant).cuda().eval().requires_grad_(False)
    model.load_state_dict(state['model'],strict=True)
    before=bridge.legacy.state_hash(model)
    roles=common.roles()
    loaders={'dev':shared.loader(common.EvaluationImages(roles['dev1200']),batch_size=8),
             'test':shared.loader(parent.experiment.TestImages(common.read_rows(bridge.current.STATE/'test_manifest.csv')),batch_size=8)}
    if variant=='D1' and block in (1,5,10,15,20,25,30,35,40):
        loaders['target']=shared.loader(common.EvaluationImages(roles['target627']),batch_size=8)
    checks=[]
    for role,loader in loaders.items():
        rows=common.predict(model,loader)
        original=predictions(variant,kind,block,role)
        common.require([row['image_id'] for row in rows]==[row['image_id'] for row in original],'Replay ID order differs')
        maximum=max(abs(left['logit']-right['logit']) for left,right in zip(rows,original))
        common.require(maximum<1e-4 and all(left['prediction']==right['prediction'] for left,right in zip(rows,original)),'FP32 replay differs')
        common.table(folder/f'{role}_independent_replay.csv',rows)
        checks.append({'role':role,'images':len(rows),'maximum_logit_error':maximum})
    common.require(before==bridge.legacy.state_hash(model),'Evaluation changed model weights')
    result={'passed':True,'checkpoint_sha256':expected['checkpoint_sha256'],'checks':checks,'weights_unchanged':True}
    common.save(proof,result)
    del model,state,loaders
    gc.collect();torch.cuda.empty_cache()
    return result


def submission(path,rows):
    template=common.read_rows(parent.experiment.runtime.DATA/'sample_submission.csv')
    shared.check_test(rows,template)
    common.table(path,[{'image_id':row['image_id'],'label':int(row['probability']>=.5)} for row in rows])
    saved=common.read_rows(path)
    common.require(len(saved)==1000 and list(saved[0])==['image_id','label'] and [row['image_id'] for row in saved]==[row['image_id'] for row in template], 'Submission rows/order invalid')
    common.require(all(int(row['label'])==int(value['probability']>=.5) for row,value in zip(saved,rows)),'Submission threshold mismatch')
    return {'submission':str(path.relative_to(ROOT)),'sha256':common.digest(path),'predicted_AI':sum(int(row['label']) for row in saved)}


def processed_candidate(variant,kind,block):
    folder=STATE/f'delivery/{variant}/{kind}_block{block:03d}'
    proof=folder/'boundary_verification.json'
    if proof.exists():
        return
    state=torch.load(common.RUNS[variant]/f'checkpoints/{kind}/epoch{block:03d}.pt',map_location='cpu',weights_only=False)
    model=model_for(variant).cuda().eval().requires_grad_(False)
    model.load_state_dict(state['model'],strict=True)
    role=common.roles()
    panel=role['target_panel256'] if variant=='D1' else role['panel256']
    output=[]
    for condition in dict.fromkeys(common.CONDITIONS[1:]+common.BOUNDARIES):
        loader=shared.loader(common.EvaluationImages(panel,condition),batch_size=8)
        rows=common.predict(model,loader)
        common.table(folder/f'conditions/{condition}.csv',rows)
        output.append({'variant':variant,'kind':kind,'block':block,'condition':condition,**common.metrics(rows)})
        del loader
    common.table(folder/'processing_summary.csv',output)
    common.save(proof,{'passed':True,'frozen_before_boundaries':True,'panel_role':'target_unseen' if variant=='D1' else 'development',
                'conditions':len(output),'threshold':.5,'parameter_fitting':False})
    del model,state
    gc.collect();torch.cuda.empty_cache()


def branch_diagnosis(variant,kind,block):
    if variant not in ('N1','S1','A1'):
        return
    folder=STATE/f'delivery/{variant}/branch_diagnosis'
    if (folder/'verification.json').exists():
        return
    state=torch.load(common.RUNS[variant]/f'checkpoints/{kind}/epoch{block:03d}.pt',map_location='cpu',weights_only=False)
    model=model_for(variant).cuda().eval().requires_grad_(False)
    model.load_state_dict(state['model']);model.capture=True
    panel=common.roles()['panel256']
    modes=('native','drop_top','drop_random') if variant=='A1' else ('native','off')
    summary,all_rows,attention_summary=[],[],[]
    baseline=None
    for mode in modes:
        if variant=='A1':
            model.evidence.intervention=None if mode=='native' else mode
        else:
            model.intervention=None if mode=='native' else mode
        loader=shared.loader(common.EvaluationImages(panel),batch_size=8)
        rows=[]
        with bridge.inference_settings(),torch.inference_mode():
            for batch in loader:
                model.context(batch['image_ids'])
                values=common.forward(model,batch['images'].cuda()).float().cpu().tolist()
                for index,value in enumerate(values):
                    rows.append({'image_id':batch['image_ids'][index],'label':int(batch['labels'][index]),'logit':value,'condition':'raw',
                                 'correction':float(model.last_components['correction'][index].flatten()[0])})
                if variant=='A1' and mode=='native':
                    attention=model.evidence.last_attention
                    entropy=-(attention*attention.clamp_min(1e-12).log()).sum(-1)
                    top=attention.topk(math.ceil(attention.shape[-1]*.1),dim=-1).values.sum(-1)
                    for index,identity in enumerate(batch['image_ids']):
                        attention_summary.append({'image_id':identity,'positions':attention.shape[-1],
                                                  'normalized_entropy':float(entropy[index].mean()/math.log(attention.shape[-1])),
                                                  'top10percent_mass':float(top[index].mean())})
        if baseline is None:
            baseline=rows
        labels=np.array([row['label'] for row in rows]); before=np.array([row['logit']>=0 for row in baseline]);after=np.array([row['logit']>=0 for row in rows])
        summary.append({'variant':variant,'kind':kind,'block':block,'intervention':mode,**common.metrics(rows),
                        'rescued_native_errors':int(((before!=labels)&(after==labels)).sum()),
                        'introduced_errors':int(((before==labels)&(after!=labels)).sum()),
                        'mean_absolute_correction':float(np.mean([abs(row['correction']) for row in rows]))})
        all_rows.extend({**row,'intervention':mode} for row in rows)
        del loader
    common.table(folder/'summary.csv',summary);common.table(folder/'per_image.csv',all_rows)
    common.table(folder/'attention.csv',attention_summary)
    common.save(folder/'verification.json',{'passed':True,'fixed_weight_intervention_not_retraining':True,'test_labels_used':False,'kind':kind,'block':block})
    del model,state
    gc.collect();torch.cuda.empty_cache()


def curves(variant):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot
    history=bridge.read_metrics(common.RUNS[variant]/'metrics.jsonl')
    distribution=common.read_rows(common.RUNS[variant]/'test_epoch_distribution.csv')
    with pyplot.rc_context({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42}):
        figure,axes=pyplot.subplots(2,4,figsize=(16,7),layout='constrained')
        updates=[row['global_step']/1000 for row in history]
        axes[0,0].plot(updates,[row['train_bce'] for row in history],':',color='gray',label='Train augmented BCE')
        axes[0,1].plot(updates,[row['train_accuracy'] for row in history],':',color='gray',label='Train augmented')
        for kind,color,style in [('raw','#0072B2','-'),('ema','#D55E00','--')]:
            rows=[row for row in distribution if row['kind']==kind]
            for axis,key in zip(axes.flat,('dev_bce','dev_accuracy','dev_auc','near_threshold_040_060','predicted_AI','adjacent_flips','adjacent_mean_logit_change','rank_spearman')):
                axis.plot(updates,[float(row[key]) if row.get(key) not in ('',None) else np.nan for row in rows],color=color,linestyle=style,label=kind)
        for axis,title in zip(axes.flat,('Train / dev BCE','Train / dev accuracy','Dev AUC','Test p within 0.4--0.6','Test predicted AI /1000','Test adjacent changes','Test common logit drift','Test adjacent rank correlation')):
            axis.set(title=title,xlabel='Optimizer updates (thousands)');axis.grid(axis='y',alpha=.15);axis.legend(fontsize=7)
            if min(updates)<5.25<max(updates):
                axis.axvline(5.25,color='gray',linewidth=.6,linestyle=':')
        axes[1,0].set_ylim(0,1000)
        figure.suptitle(f'V13 {variant}: seed17; unsmoothed; test distribution is not accuracy')
        folder=STATE/'figures';folder.mkdir(parents=True,exist_ok=True)
        figure.savefig(folder/f'{variant}.png',dpi=125,facecolor='white');figure.savefig(folder/f'{variant}.pdf',facecolor='white')
        pyplot.close(figure)
    common.save(folder/f'{variant}_provenance.json',{'smoothing':None,'single_training_seed':17,
                'train_dev_inputs_differ':True,'history_sha256':common.digest(common.RUNS[variant]/'metrics.jsonl'),
                'distribution_sha256':common.digest(common.RUNS[variant]/'test_epoch_distribution.csv')})


def refresh_tables():
    distribution,candidates_table,submissions=[],[],[]
    for variant in common.VARIANTS+('J1',):
        run=common.RUNS[variant]
        if (run/'test_epoch_distribution.csv').exists():
            distribution.extend(common.read_rows(run/'test_epoch_distribution.csv'))
        selected=STATE/f'delivery/{variant}/selection_freeze.json'
        if selected.exists():
            for item in common.load(selected)['candidates']:
                row=next(value for value in distribution if value['variant']==variant and value['kind']==item['kind'] and int(value['block'])==item['block'])
                candidates_table.append({'variant':variant,'kind':item['kind'],'block':item['block'],'roles':','.join(item['roles']),
                                         'dev_BCE':item['scores']['dev']['bce'],'dev_accuracy':item['scores']['dev']['accuracy'],
                                         'test_real':row['predicted_real'],'test_AI':row['predicted_AI'],'competition_accuracy':None})
        files=STATE/f'delivery/{variant}/submissions.json'
        if files.exists():
            submissions.extend(common.load(files)['rows'])
    common.table(STATE/'test_distribution_all_models.csv',distribution)
    common.table(STATE/'selected_candidates.csv',candidates_table)
    common.table(STATE/'submission_catalog.csv',submissions)


def variant_review(variant):
    receipt=STATE/f'delivery/{variant}/verification.json'
    if receipt.exists():
        return common.load(receipt)
    folder=common.RUNS[variant]
    history=bridge.read_metrics(folder/'metrics.jsonl')
    selected=candidates(variant)
    verified=0
    for record in history:
        block=record['block']
        for kind in ('raw','ema'):
            proof=common.load(folder/f'verification/{kind}/epoch{block:03d}.json')
            common.require(common.digest(folder/f'checkpoints/{kind}/epoch{block:03d}.pt')==proof['checkpoint_sha256'],'Checkpoint hash mismatch')
            for role in ('dev','test'):
                common.require(common.digest(folder/f'{role}/{kind}/epoch{block:03d}.csv')==proof[role+'_predictions_sha256'],'Prediction hash mismatch')
            native=predictions(variant,kind,block)
            values=common.metrics(native);independent=shared.independent_metrics(native)
            common.require(abs(values['bce']-independent['bce'])<1e-10 and abs(values['auc']-independent['auc'])<1e-10,'Independent CSV metrics differ')
            common.require(abs(values['bce']-record['weights'][kind]['dev']['bce'])<1e-10,'Training history and CSV disagree')
            tests=predictions(variant,kind,block,'test')
            common.require(len(native)==1200 and len(tests)==1000 and all(row['label']==-1 for row in tests),'Prediction roles invalid')
            verified+=1
    config=common.load(folder/'config.json')
    states={(row['kind'],row['block']) for row in selected}|{('raw',config['end_block']),('ema',config['end_block'])}
    submissions=[]
    fr={row['image_id']:row for row in common.numeric(common.read_rows(location('FR18','test')))}
    for kind,block in sorted(states):
        replay(variant,kind,block)
    for item in selected:
        kind,block=item['kind'],item['block']
        rows=predictions(variant,kind,block,'test')
        destination=STATE/f'delivery/{variant}/{kind}_block{block:03d}'
        for system,values in (('single',rows),('FR18_equal',fuse({row['image_id']:row for row in rows},fr))):
            entry=submission(destination/f'submission_V13_{variant}_{kind}_block{block:03d}_{system}_s17.csv',values)
            submissions.append({'variant':variant,'kind':kind,'block':block,'system':system,'roles':','.join(item['roles']),**entry,'competition_accuracy':None})
        common.save(STATE/f'delivery/{variant}/submissions.json',{'rows':submissions,'automatic_upload':False})
        refresh_tables()
    primary=next(item for item in selected if 'raw_dev_BCE_best' in item['roles'])
    branch_diagnosis(variant,primary['kind'],primary['block'])
    curves(variant)
    proof={'passed':True,'variant':variant,'verified_states':verified,'candidate_states':selected,'replayed_states':sorted(states),
           'CSV_files':len(submissions),'test_labels_used':False,'competition_accuracy':None}
    common.save(receipt,proof);refresh_tables()
    common.event('variant_review_completed',variant=variant,verified_states=verified,submission_files=len(submissions))
    return proof


def archived_checkpoint(kind,block):
    requested=parent.RUNS['B0']/f'checkpoints/{kind}/epoch{block:03d}.pt'
    if requested.exists():
        return requested
    log=ROOT/'research/exploration_v10_20261129/baseline/archive_reads.jsonl'
    for line in log.read_text(encoding='utf-8').splitlines():
        row=json.loads(line)
        if Path(row['requested'])==requested:
            actual=Path(row['read_only_archive'])
            common.require(actual.exists() and common.digest(actual)==row['sha256'],'Archived checkpoint absent or changed')
            return actual
    raise ValueError('Missing archived baseline checkpoint: '+str(requested))


def baseline_processing(kind,block):
    path=STATE/f'reference/B0/{kind}_block{block:03d}/processing.csv'
    if path.exists():
        return common.numeric(common.read_rows(path))
    checkpoint=archived_checkpoint(kind,block)
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    model=model_for('B0').cuda().eval().requires_grad_(False);model.load_state_dict(state['model'])
    panel=common.roles()['panel256'];output=[]
    for condition in common.CONDITIONS[1:]:
        loader=shared.loader(common.EvaluationImages(panel,condition),batch_size=8)
        output.extend(common.predict(model,loader));del loader
    common.table(path,output)
    common.save(path.with_suffix('.json'),{'passed':True,'checkpoint_sha256':common.digest(checkpoint),'read_only_path':str(checkpoint),'new_training_updates':0})
    del model,state;gc.collect();torch.cuda.empty_cache()
    return output


def compare(candidate,reference,blocks):
    output=[]
    for kind in ('raw','ema'):
        for block in blocks:
            if reference=='B0' and block>40:
                reference_block=40
            else:
                reference_block=block
            role='target' if candidate=='D1' else 'dev'
            first=predictions(candidate,kind,block,role);second=aligned(first,predictions(reference,kind,reference_block,role))
            stats=paired_bootstrap(first,second)
            labels=np.array([row['label'] for row in first]);before=np.array([row['logit']>=0 for row in second]);after=np.array([row['logit']>=0 for row in first])
            output.append({'candidate':candidate,'reference':reference,'kind':kind,'block':block,'reference_block':reference_block,'role':role,
                           **{key+'_difference':value['difference'] for key,value in stats.items()},
                           **{key+'_lower95':value['lower95'] for key,value in stats.items()},
                           **{key+'_upper95':value['upper95'] for key,value in stats.items()},
                           'rescued_errors':int(((before!=labels)&(after==labels)).sum()),'introduced_errors':int(((before==labels)&(after!=labels)).sum())})
    common.table(STATE/f'comparisons/{candidate}_vs_{reference}.csv',output)
    return output


def combination_decision():
    decisions=[]
    mapping={row['image_id']:row for row in common.roles()['dev1200']}
    for variant in ('R1','R2'):
        gains,ba_changes,auc_gains,bce=[] ,[],[],[]
        for kind in ('raw','ema'):
            for block in (35,40):
                first=predictions(variant,kind,block);second=aligned(first,predictions('B0',kind,block))
                first_metric,second_metric=common.metrics(first),common.metrics(second)
                ba_changes.append(first_metric['balanced_accuracy']-second_metric['balanced_accuracy']);bce.append(first_metric['bce'])
                processed=common.numeric(common.read_rows(common.RUNS[variant]/f'processing/{kind}/epoch{block:03d}.csv'))
                reference=baseline_processing(kind,block)
                differences=[common.metrics([row for row in processed if row['condition']==condition])['auc']-
                             common.metrics([row for row in reference if row['condition']==condition])['auc'] for condition in common.CONDITIONS[1:]]
                gains.append(float(np.mean(differences))>0);auc_gains.extend(differences)
        decisions.append({'variant':variant,'processing_improved_states':sum(gains),'native_BA_average_change':float(np.mean(ba_changes)),
                          'processing_average_AUC_gain':float(np.mean(auc_gains)),'native_BCE':float(np.mean(bce)),
                          'eligible':bool(sum(gains)>=3 and np.mean(ba_changes)>=0)})
    macro,auc_changes,large_changes=[],[],[]
    for kind in ('raw','ema'):
        for block in (35,40):
            first=predictions('W1',kind,block);second=aligned(first,predictions('B0',kind,block))
            from transfer_v13 import group_metrics
            left=group_metrics(first,mapping);right=group_metrics(second,mapping)
            macro.append(np.mean([row['accuracy'] for row in left if row['historical_group']!='unmatched'])-
                         np.mean([row['accuracy'] for row in right if row['historical_group']!='unmatched']))
            auc_changes.append(common.metrics(first)['auc']-common.metrics(second)['auc'])
            select=lambda values:[row for row in values if row['label']==0 and common.historical_group(mapping[row['image_id']])=='short_gt600']
            large_changes.append(sum(row['prediction'] for row in select(first))-sum(row['prediction'] for row in select(second)))
    weight_ok=np.mean(macro)>0 and np.mean(auc_changes)>=0 and sum(value>0 for value in large_changes)<3
    eligible=[row for row in decisions if row['eligible']]
    parent_choice=sorted(eligible,key=lambda row:(-row['processing_average_AUC_gain'],row['native_BCE'],row['variant']))[0]['variant'] if eligible else None
    result={'continue':bool(parent_choice and weight_ok),'processing_parent':parent_choice,'processing':decisions,
            'W1_macro_recall_change':float(np.mean(macro)),'W1_native_AUC_change':float(np.mean(auc_changes)),
            'W1_large_real_extra_errors':large_changes,'W1_eligible':bool(weight_ok),'test_statistics_or_competition_used':False,
            'interpretation':'Engineering_budget_gate_not_competition_success_or_independent_statistical_confirmation'}
    common.freeze(STATE/'combination_decision.json',result)
    return result


def finish():
    for candidate,reference,blocks in [('L0','B0',(41,45,50)),('L1','L0',(41,45,50)),('R1','B0',(35,40)),
                                       ('R2','R1',(35,40)),('D1','D0',(20,35,40)),('W1','B0',(35,40)),
                                       ('N1','B0',(35,40)),('S1','N1',(35,40)),('S1','B0',(35,40)),
                                       ('A1','V11_P1',(20,34,35,40))]:
        compare(candidate,reference,blocks)
    decision=combination_decision()
    if decision['continue']:
        from transfer_v13 import train
        train('J1',resume=True);variant_review('J1')
        compare('J1','W1',(35,40));compare('J1',decision['processing_parent'],(35,40))
    for variant in common.VARIANTS+('J1',):
        receipt=STATE/f'delivery/{variant}/verification.json'
        if receipt.exists():
            for item in common.load(receipt)['candidate_states']:
                processed_candidate(variant,item['kind'],item['block'])
    from transfer_v13 import sources
    common.require(sources()==common.load(STATE/'contract.json')['source_hashes'],'Training sources changed during run')
    common.require(common.digest(Path(__file__))==common.load(STATE/'review_protocol.json')['script_sha256'],'Registered review rules changed')
    refresh_tables()
    completed=[name for name in common.VARIANTS+('J1',) if (common.RUNS[name]/'result.json').exists()]
    reviews=[common.load(STATE/f'delivery/{name}/verification.json') for name in completed]
    updates=sum(common.load(common.RUNS[name]/'result.json')['formal_updates'] for name in completed)
    result={'completed':True,'completed_variants':completed,'formal_updates':updates,'verified_states':sum(row['verified_states'] for row in reviews),
            'combination_started':decision['continue'],'full8000_status':'awaiting_manual_core_competition_feedback_and_frozen_recipe',
            'known_best_competition_accuracy':.784,'automatic_upload':False,'test_training':False,'at':common.timestamp()}
    attempts=common.load(STATE/'implementation_clarifications.json')['preflight_failed_attempts']
    preflight=common.load(STATE/'preflight/verification.json')
    result['discarded_AdamW_preflight_updates']=preflight['discarded_preflight_updates']+sum(item['discarded_AdamW_updates'] for item in attempts)
    result['zero_LR_SGD_gradient_checks']=preflight['zero_learning_rate_SGD_gradient_checks']+sum(item.get('zero_LR_SGD_gradient_checks',0) for item in attempts)
    result['zero_LR_SGD_gradient_checks']+=common.load(STATE/'preflight/bucket4_verification.json')['zero_LR_SGD_checks']
    common.save(STATE/'completion.json',result)
    common.save(STATE/'final_integrity_review.json',{'passed':True,**result,'sources_unchanged':True,
                'review_script_sha256':common.digest(Path(__file__)),'registered_review_script_sha256':common.load(STATE/'review_protocol.json')['script_sha256']})
    lines=['# V13核心实验完成','','当前已报最好完整系统仍0.784，本轮新比赛成绩未知。',
           '','|模型|权重/块|开发BCE|开发Accuracy|测试真实/AI|角色|','|---|---|---:|---:|---:|---|']
    for row in common.read_rows(STATE/'selected_candidates.csv'):
        lines.append(f'|{row["variant"]}|{row["kind"]}/{row["block"]}|{float(row["dev_BCE"]):.5f}|{float(row["dev_accuracy"]):.2%}|{row["test_real"]}/{row["test_AI"]}|{row["roles"]}|')
    lines.extend(['','组合追加：'+str(decision['continue'])+'；完整决定见combination_decision.json。',
                  '','同块比较、配对图像区间与净纠错见comparisons/；训练/开发及测试分布图见figures/。',
                  '','全部提交见submission_catalog.csv；已有待反馈文件见initial_submissions/catalog.csv。',
                  '','8000全量训练需先取得核心比赛反馈并冻结一个配方，未按开发或测试比例擅自开跑。',
                  '','单种子多个状态不算独立重复；开发反复使用；处理面板不是官方测试域。'])
    (STATE/'完整结果与候选.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    common.status('completed_core_waiting_manual_feedback',**result)
    common.event('core_and_final_verification_completed',formal_updates=updates,verified_states=result['verified_states'])

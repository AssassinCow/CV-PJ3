from collections import Counter
import copy
import gc
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

import transfer_v13_common as common
from transfer_v13_models import model_for, highpass_kernels


ROOT, STATE = common.ROOT, common.STATE
parent, shared, bridge = common.parent, common.shared, common.bridge


def role_files():
    names = {'fit6800': 'fit6800', 'fit5946': 'fit_D0', 'dev1200': 'dev1200', 'target627': 'target627', 'target_panel256': 'panel256'}
    for name, source in names.items():
        common.table(STATE / f'roles/{name}.csv', common.prior.role(source))
    development = common.read_rows(STATE / 'roles/dev1200.csv')
    mapping = {row['image_id']: row for row in development}
    panel_ids = common.load(bridge.history.STATE / 'panels.json')['dev']
    common.table(STATE / 'roles/panel256.csv', [mapping[identity] for identity in panel_ids])
    roles = common.roles()
    train, dev, target = [{row['image_id'] for row in roles[name]} for name in ('fit6800', 'dev1200', 'target627')]
    diagnostic = {row['image_id'] for row in roles['fit5946']}
    common.require((len(train), len(dev), len(target), len(diagnostic)) == (6800, 1200, 627, 5946), 'Role sizes differ')
    common.require(not train & dev and not diagnostic & (dev | target), 'Training/evaluation overlap')
    groups, weights = [], {}
    fit = roles['fit6800']
    for label in (0, 1):
        members = [row for row in fit if int(row['label']) == label]
        counts = Counter(common.historical_group(row) for row in members if common.historical_group(row) != 'unmatched')
        total, roots = sum(counts.values()), sum(np.sqrt(value) for value in counts.values())
        by_group = {name: (.5 * count / total + .5 * np.sqrt(count) / roots) / (count / total) for name, count in counts.items()}
        for row in members:
            weights[row['image_id']] = float(by_group.get(common.historical_group(row), 1.))
        average = np.mean([weights[row['image_id']] for row in members])
        common.require(abs(average-1) < 1e-12, 'Class weight expectation not one')
        groups.extend({'label': label, 'historical_group': name, 'images': counts[name], 'weight': by_group[name]} for name in sorted(counts))
    common.save(STATE / 'historical_weights.json', {'weights': weights, 'groups': groups, 'unmatched_weight': 1., 'fit_only': True})
    common.table(STATE / 'historical_weights.csv', groups)
    proof = {'passed': True, 'roles': {name: {'images': len(rows), 'classes': dict(Counter(row['label'] for row in rows)),
             'sha256': common.digest(STATE / f'roles/{name}.csv')} for name, rows in roles.items()},
             'test_in_training': False, 'D1_target_disjoint': True, 'other_models_target_not_unseen': True}
    common.save(STATE / 'roles_verification.json', proof)
    return roles


def accumulation_check(variant, batch, weights):
    from transfer_v13 import train_step
    bridge.current.setup()
    model = model_for(variant).cuda()
    small = {name: value[:2] for name, value in batch.items()}
    if variant == 'R2':
        small['images'] = [torch.nn.functional.interpolate(image[None], size=(size, size), mode='bilinear', align_corners=False)[0]
                           for image, size in zip(small['images'], (384, 512))]
    initial = bridge.state_cpu(model)
    gradients, outputs = [], []
    with bridge.inference_settings():
        for micro in (1, 2):
            model.load_state_dict(initial)
            optimizer = torch.optim.SGD(model.parameters(), lr=0)
            result = train_step(model, optimizer, small, 0., 2000, variant, weights, microbatch=micro, amp=False)
            gradients.append(torch.cat([parameter.grad.flatten().cpu() for parameter in model.parameters() if parameter.grad is not None]))
            outputs.append(result['logits'])
    difference = (gradients[0]-gradients[1]).norm()/gradients[0].norm().clamp_min(1e-12)
    common.require(difference < 3e-4 and torch.allclose(outputs[0], outputs[1], atol=1e-4, rtol=1e-4), 'Accumulated/bucketed FP32 mismatch')
    del model, optimizer, gradients
    gc.collect()
    torch.cuda.empty_cache()
    return {'variant': variant, 'relative_gradient_L2': float(difference), 'passed': True}


def prepare():
    from transfer_v13 import sources, train_step, rate_for
    if (STATE / 'contract.json').exists():
        common.require(sources() == common.load(STATE / 'contract.json')['source_hashes'], 'Existing V13 source contract changed')
        common.event('existing_preflight_reused')
        return
    started = time.monotonic()
    common.status('preflight_roles')
    common.require(shutil.disk_usage(ROOT).free > 20 * 1024**3, 'Insufficient free disk for all retained checkpoints')
    roles = role_files()
    weights = common.load(STATE / 'historical_weights.json')['weights']
    common.require(common.digest(bridge.current.CACHE) == common.load(bridge.current.STATE / 'rgb_cache.json')['cache_sha256'], 'RGB cache changed')
    sampling = []
    for variant in common.VARIANTS:
        fit = common.training(variant)
        sampler = common.Sampler(fit, variant)
        start, end = (40, 50) if variant.startswith('L') else (0, 40)
        coverage = Counter()
        for block in range(start, end):
            sampler.epoch = block
            for keys in sampler:
                for label in (0, 1):
                    selected = [key for key in keys if fit[key[0]]['label'] == str(label)]
                    common.require(len(selected) == 16 and Counter(bridge.effective_condition('J0', key[3]) for key in selected) == {'raw': 6, 'JPEG95': 2, 'JPEG75': 8}, 'JPEG/class quota mismatch')
                    if variant in ('R1', 'R2', 'D1'):
                        common.require(Counter(key[4] for key in selected) == {512: 8, 448: 4, 384: 4}, 'Scale quota mismatch')
                coverage.update(fit[key[0]]['image_id'] for key in keys)
            sampling.append({'variant': variant, 'block': block+1, 'slot_sha256': sampler.fingerprint()})
        common.require(len(coverage) == len(fit) and sum(coverage.values()) == (end-start)*5600, 'Planned exposure missing originals')
        common.table(STATE / f'planned_exposure/{variant}.csv', [{'image_id': identity, 'exposures': count} for identity, count in coverage.items()])
    common.table(STATE / 'planned_stream.csv', sampling)
    fit = roles['fit6800']
    sampler = common.Sampler(fit, 'W1')
    keys = list(sampler)[:2]
    dataset = common.TrainingImages(fit, 'W1')
    first, second = [common.collate([dataset[key] for key in selected]) for selected in keys]
    old_dataset = parent.TrainingImages(fit, 'B0')
    old_sampler = parent.StreamSampler(fit)
    common.require(keys == list(old_sampler)[:2], '6800 base stream changed')
    for index, key in enumerate(keys[0]):
        common.require(torch.equal(first['images'][index], old_dataset[key]['images'][0]), 'B0 RGB/JPEG/flip pixels differ')
    resized = {}
    for variant in ('R1', 'R2', 'D1'):
        members = common.training(variant)
        selected = next(iter(common.Sampler(members, variant)))
        images = common.TrainingImages(members, variant)
        resized[variant] = [images[key] for key in selected]
        common.require(all(item['images'].shape[-1] == (item['scale'] if variant == 'R2' else 512) for item in resized[variant]), 'Resize/restoration geometry differs')
    bridge.current.setup()
    baseline = parent.Baseline()
    base_initial = bridge.state_cpu(baseline)
    common.require(bridge.legacy.state_hash(baseline) == common.load(parent.RUNS['B0'] / 'environment.json')['initial_weights_sha256'], 'Public initialization changed')
    initial_hashes, checks = {}, []
    for variant in ('R1', 'R2', 'D1', 'W1', 'N1', 'S1', 'A1'):
        common.status('preflight_model', variant=variant)
        bridge.current.setup()
        model = model_for(variant).cuda()
        common.require(all(torch.equal(model.state_dict()[name].cpu(), value) for name, value in base_initial.items()), 'Shared NPR initialization mismatch')
        initial_hashes[variant] = bridge.legacy.state_hash(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        batch = common.collate(resized[variant]) if variant in resized else first
        result = train_step(model, optimizer, batch, 1e-5, 2000, variant, weights)
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        snapshot = {'model': bridge.state_cpu(model), 'ema': bridge.state_cpu(ema), 'optimizer': copy.deepcopy(optimizer.state_dict()), 'rng': bridge.legacy.rng_state()}
        path = STATE / f'preflight/{variant}_recovery.pt'
        shared.checkpoint(path, snapshot)
        expected = train_step(model, optimizer, second, 1e-5, 2001, variant, weights)
        shared.update_ema(ema, model, 2002)
        hashes = bridge.legacy.state_hash(model), bridge.legacy.state_hash(ema)
        restored = torch.load(path, map_location='cpu', weights_only=False)
        model.load_state_dict(restored['model']); ema.load_state_dict(restored['ema']); optimizer.load_state_dict(restored['optimizer'])
        bridge.legacy.restore_rng(restored['rng'])
        repeated = train_step(model, optimizer, second, 1e-5, 2001, variant, weights)
        shared.update_ema(ema, model, 2002)
        common.require(hashes == (bridge.legacy.state_hash(model), bridge.legacy.state_hash(ema)) and torch.equal(expected['logits'], repeated['logits']), 'Exact checkpoint/optimizer/EMA recovery failed')
        common.require(all(left.data_ptr()!=right.data_ptr() for left,right in zip(model.parameters(),ema.parameters())), 'EMA storage alias')
        if variant in ('N1', 'S1', 'A1'):
            common.require(expected['branch_gradient'] is not None and expected['branch_gradient'] > 0, 'New branch has no gradient')
        if variant in ('N1', 'S1'):
            with torch.no_grad():
                for value in (0., 1., 1e-7):
                    constant = torch.full((1, 3, 64, 64), value, device='cuda')
                    common.require(torch.isfinite(model.supplement_input(constant)).all(), 'Nonfinite constant/weak highpass input')
        model.eval()
        with bridge.inference_settings(), torch.inference_mode():
            for size in (384, 448, 512):
                image = torch.nn.functional.interpolate(first['images'][0][None].cuda(), size=(size,size), mode='bilinear', align_corners=False)
                values = common.forward(model, image)
                common.require(torch.isfinite(values).all() and torch.equal(values,common.forward(model,image)), 'Variable geometry or fixed inference failed')
        checks.append({'variant': variant, 'passed': True, 'exact_restore': True, 'discarded_updates': 3,
                       'parameters': sum(parameter.numel() for parameter in model.parameters()), 'branch_gradient': expected['branch_gradient']})
        common.save(STATE / 'preflight/progress.json', {'checks': checks})
        common.event('preflight_variant_passed', **checks[-1])
        del model, optimizer, ema, snapshot, restored
        gc.collect(); torch.cuda.empty_cache()
    common.require(initial_hashes['N1'] == initial_hashes['S1'], 'Highpass/control parameter initialization differs')
    kernels = highpass_kernels()
    kernel_sum_error = float(kernels.double().sum((-2,-1)).abs().max())
    common.require(kernel_sum_error < 1e-6, 'Highpass kernels not zero sum within float32 representation')
    accumulation = [accumulation_check(variant, first, weights) for variant in ('R2','W1','S1')]
    bridge.current.setup()
    model = model_for('L0').cuda()
    origin = torch.load(parent.RUNS['B0'] / 'last.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(origin['model'])
    common.require(origin['global_step'] == 7000 and origin['epoch']==40, 'Continuation origin progress differs')
    optimizer = torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    optimizer.load_state_dict(copy.deepcopy(origin['optimizer']))
    sampler = common.Sampler(fit,'L0'); sampler.epoch=40
    continuation_batch = common.collate([dataset[key] for key in next(iter(sampler))])
    second_sampler = common.Sampler(fit,'L1'); second_sampler.epoch=40
    common.require(list(sampler)==list(second_sampler), 'Continuation paired sample streams differ')
    parent_sampler = parent.StreamSampler(fit); parent_sampler.epoch=40
    common.require(list(sampler)==list(parent_sampler), 'Continuation sample progress reset')
    base_config = common.load(parent.RUNS['B0'] / 'config.json')
    rates = {name: rate_for({**base_config,'variant':name},7000) for name in ('L0','L1')}
    common.require(rates['L0']==rates['L1'] and abs(rate_for({**base_config,'variant':'L1'},8749)-1e-6)<1e-15, 'Tail LR endpoints incorrect')
    with bridge.inference_settings():
        train_step(model,optimizer,continuation_batch,rates['L0'],7000,'L0',weights,amp=False)
    expected_hash=bridge.legacy.state_hash(model)
    model.load_state_dict(origin['model']); optimizer.load_state_dict(copy.deepcopy(origin['optimizer'])); bridge.legacy.restore_rng(origin['rng'])
    with bridge.inference_settings():
        train_step(model,optimizer,continuation_batch,rates['L1'],7000,'L1',weights,amp=False)
    common.require(expected_hash==bridge.legacy.state_hash(model),'Matched first continuation update differs')
    model.load_state_dict(origin['model']); model.eval()
    sample=roles['dev1200'][:8]
    predicted=common.predict(model,shared.loader(common.EvaluationImages(sample),batch_size=8))
    reference={row['image_id']:row for row in common.read_rows(parent.RUNS['B0']/'dev/raw/epoch040.csv')}
    error=max(abs(row['logit']-float(reference[row['image_id']]['logit'])) for row in predicted)
    common.require(error<1e-4,'Frozen B0 FP32 replay mismatch')
    verification={'passed':True,'checks':checks,'initial_hashes':initial_hashes,'accumulation':accumulation,'B0_FP32_replay_error':error,
                  'matched_continuation_first_step':True,'discarded_preflight_updates':23,'all_sampling_roles_verified':True,
                  'zero_learning_rate_SGD_gradient_checks':6,'variable_geometry':[384,448,512],
                  'highpass_sha256':hashlib.sha256(kernels.numpy().tobytes()).hexdigest(), 'highpass_float32_sum_error':kernel_sum_error}
    common.save(STATE/'preflight/verification.json',verification)
    contract={'version':'v13_execution_v1','authorized':True,'authorization':'User实施afterV13completeplan','seed':17,
              'source_hashes':sources(),'core_variants':list(common.VARIANTS),'core_formal_updates':52500,'raw_EMA_states':600,
              'threshold':.5,'automatic_upload':False,'test_statistics_used_for_training_or_selection':False,
              'combination_gate':'Plan11.1_fixed35/40rawEMA_3of4processing_auc_gain_and_mean_nativeBA_nonregression;W1_macrorecall_gain_nativeAUC_nonregression_no_consistent_largeReal_error_increase',
              'F8_requires_frozen_recipe_after_manual_core_competition_feedback':True,'prepared_at':common.timestamp()}
    common.freeze(STATE/'contract.json',contract)
    for name in contract['source_hashes']:
        destination=STATE/'source'/name
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,destination)
    common.status('preflight_passed',seconds=time.monotonic()-started)
    common.event('preflight_completed',discarded_updates=23,seconds=time.monotonic()-started)

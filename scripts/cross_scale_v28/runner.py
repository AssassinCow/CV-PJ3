"""Explicitly gated single-run training, BN audit and export; never runs on import."""
from collections import Counter
import json
import time

import numpy as np
import torch
from torch import nn
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from scripts.cross_scale_v28 import common as c
from scripts.cross_scale_v28.data import Development, TestImages, role, training_loader, loader
from scripts.cross_scale_v28.models import build_model, parameter_report, CSRConv
from scripts.cross_scale_v28.selection import select, cma_preferred, bn_choice


def metrics(records):
    y = np.array([r['label'] for r in records], dtype=int)
    z = np.array([r['logit'] for r in records], dtype=float)
    c.require(set(y) == {0, 1} and np.isfinite(z).all(), 'Invalid labeled evaluation')
    real, ai = float((z[y == 0] < 0).mean()), float((z[y == 1] >= 0).mean())
    return {'BA': (real+ai)/2, 'BCE': float((np.logaddexp(0, z)-y*z).mean()),
            'AUC': float(roc_auc_score(y, z)), 'Real_recall': real, 'AI_recall': ai, 'N': len(y)}


def evaluate(model, name, tag, config, requested_conditions=None):
    old, _, _, io = c.legacy()
    saved_rng = io.rng_state()
    model.eval()
    records, conditions = [], {}
    try:
        with torch.inference_mode():
            for condition in requested_conditions or config['conditions']:
                current = []
                for batch in loader(Development(name, condition), workers=0):
                    x = torch.stack(batch['images']).cuda(non_blocking=True)
                    z = model(old.base.normalized(x)).flatten().float().cpu().tolist()
                    current.extend({'image_id': identity, 'label': int(y), 'condition': condition,
                                    'logit': value, 'probability': float(expit(value)), 'prediction': int(value >= 0)}
                                   for identity, y, value in zip(batch['image_ids'], batch['labels'], z))
                c.require(len(current) == len(role(name)) and [r['image_id'] for r in current] == [r['image_id'] for r in role(name)],
                          'Development IDs/count changed')
                conditions[condition] = metrics(current)
                records.extend(current)
                c.event('evaluation', role=name, tag=tag, condition=condition)
    finally:
        io.restore_rng(saved_rng)
    c.table(c.RUN/'predictions'/name/(tag+'.csv'), records)
    summary = {'conditions': conditions}
    if 'P0_RAW' in conditions:
        g = {k: float(np.mean([conditions[key][k] for key in config['conditions'][1:]]))
             for k in ('BA', 'BCE', 'AUC', 'Real_recall', 'AI_recall')}
        summary.update(raw=conditions['P0_RAW'], G=g)
    c.save(c.RUN/'predictions'/name/(tag+'.json'), summary)
    return summary


def prepare(config):
    c.require(torch.cuda.is_available(), 'A CUDA GPU is required for the future training action')
    old, _, _, io = c.legacy()
    members = {name: role(name) for name in ('fit6800', 'select600', 'cal600')}
    sets = []
    for name, count in (('fit6800', 6800), ('select600', 600), ('cal600', 600)):
        values = members[name]
        ids = {r['image_id'] for r in values}
        c.require(len(ids) == count and Counter(int(r['label']) for r in values) == {0: count//2, 1: count//2}, 'Invalid role '+name)
        c.require(not any(ids & prior for prior in sets), 'Data roles overlap')
        sets.append(ids)
    if (c.STATE/'contract.json').exists():
        c.verify_sources()
        return
    for condition in config['conditions']:
        Development('select600', condition)
    w_ids = {r['image_id'] for r in role('scale128')}
    c.require(len(w_ids) == 128 and w_ids <= sets[1] and not w_ids & sets[0] and not w_ids & sets[2], 'W ownership invalid')
    c.require(Counter(int(r['label']) for r in role('scale128')) == {0: 64, 1: 64}, 'W class balance invalid')
    for condition in config['W_conditions']:
        Development('scale128', condition)
    c.require(c.NATIVE.exists(), 'Native cache unavailable')
    old.setup()
    # Full-shape synthetic GPU backward only after explicit future training authorization.
    probe = build_model().cuda().train()
    c.require(parameter_report(probe)['parameters'] == config['parameters'], 'Parameter mismatch')
    with torch.autocast('cuda', dtype=torch.bfloat16):
        loss = probe(torch.randn(8, 3, 512, 512, device='cuda')).float().square().mean()
    c.require(bool(torch.isfinite(loss)), 'Preflight nonfinite loss')
    loss.backward()
    c.require(all(torch.isfinite(p.grad).all() for p in probe.parameters() if p.grad is not None), 'Nonfinite gradients')
    del probe, loss
    torch.cuda.empty_cache()
    from scripts.cross_scale_v28.preflight import runtime_checks
    runtime_checks(config)
    c.save(c.STATE/'contract.json', {'config': config, 'sources': c.sources(),
            'scope': 'A4_only_no_controls_no_automatic_test', 'training_authorized_at_execution': True})
    c.event('preflight_complete_updates_discarded', optimizer_updates=0)


def train(allow_training=False):
    config = c.configuration()
    c.require(allow_training and config['training_enabled'], 'Training is disabled; current request is code only')
    prepare(config)
    old, train_step, _, io = c.legacy()
    old.setup()
    model = build_model().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sampler, batches = training_loader(config)
    history, start = [], 0
    if (c.RUN/'last.pt').exists():
        saved = torch.load(c.RUN/'last.pt', map_location='cpu', weights_only=False)
        c.require(saved['config_sha256'] == c.sha(c.CONFIG), 'Resume config changed')
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        io.restore_rng(saved['rng'])
        batches.generator.set_state(saved['loader_rng'])
        history, start = saved['history'], saved['block']
        c.require(len(history) == start and saved['global_step'] == start*175, 'Resume progress invalid')
    for block_index in range(start, 40):
        c.verify_sources()
        sampler.epoch = block_index
        seen, correct, loss_sum, max_grad = 0, 0, 0., 0.
        began = time.perf_counter()
        exposures = []
        branch_records = []
        train_started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        for j, batch in enumerate(batches):
            c.require(Counter(batch['labels'].tolist()) == {0.: 16, 1.: 16}, 'Batch imbalance')
            step = block_index*175+j
            capture = step+1 in config['branch_diagnostic_updates'] or j == 174
            branch_modules = [(name, module) for name, module in model.named_modules() if isinstance(module, CSRConv)]
            for _, module in branch_modules:
                module.capture_diagnostics = capture
            result = train_step(model, optimizer, batch, step, microbatch=8)
            if capture:
                for name, module in branch_modules:
                    record = {'update': step+1, 'block': block_index+1, 'module': name,
                              'forward_microbatch': 'last_of_four', 'gradient_stage': 'after_clip',
                              **module.last_diagnostics}
                    for part in ('relation_q', 'relation_in', 'relation_mid', 'relation_out'):
                        grad = getattr(module, part).weight.grad
                        record[part+'_grad_norm'] = float(grad.norm()) if grad is not None else None
                    branch_records.append(record)
                c.save(c.RUN/'diagnostics/latest_branches.json', {'update': step+1, 'records': branch_records[-4:]})
            for _, module in branch_modules:
                module.capture_diagnostics = False
            seen += 32
            correct += int(((result['logits'] >= 0) == (batch['labels'] >= .5)).sum())
            loss_sum += result['hard_BCE']*32
            max_grad = max(max_grad, result['gradient'])
            exposures.extend({'image_id': identity, 'label': int(batch['labels'][i]), 'global_step': step+1,
                              'condition': batch['condition'][i], 'chain': batch['chain'][i],
                              'scale': batch['scale'][i], 'kernel': batch['kernel'][i]} for i, identity in enumerate(batch['image_ids']))
            if j % 10 == 0:
                c.event('training', block=block_index+1, update=step+1, loss=result['hard_BCE'], lr=old.rate_for(step))
        c.require(j+1 == 175 and seen == 5600, 'Block updates/exposures mismatch')
        training_seconds = time.perf_counter()-train_started
        block = block_index+1
        path = c.RUN/f'checkpoints/raw/block{block:03d}.pt'
        io.checkpoint(path, {'model': io.cpu_state(model), 'block': block, 'variant': 'A4_CSR', 'config_sha256': c.sha(c.CONFIG)})
        c.table(c.RUN/f'exposure/block{block:03d}.csv', exposures)
        c.table(c.RUN/f'diagnostics/branches_block{block:03d}.csv', branch_records)
        evaluation_started = time.perf_counter()
        summary = evaluate(model, 'select600', f'raw_block{block:03d}', config)
        w_summary = (evaluate(model, 'scale128', f'raw_block{block:03d}', config, config['W_conditions'])
                     if block in config['W_blocks'] else None)
        history.append({'block': block, 'global_step': block*175, 'train_BCE': loss_sum/seen,
                        'train_accuracy': correct/seen, 'max_gradient': max_grad, 'summary': summary,
                        'checkpoint_sha256': c.sha(path), 'seconds': time.perf_counter()-began,
                        'training_seconds': training_seconds, 'evaluation_seconds': time.perf_counter()-evaluation_started,
                        'W_summary': w_summary,
                        'peak_cuda_bytes': torch.cuda.max_memory_allocated()})
        io.checkpoint(c.RUN/'last.pt', {'model': io.cpu_state(model), 'optimizer': optimizer.state_dict(),
            'block': block, 'global_step': block*175, 'history': history, 'rng': io.rng_state(),
            'loader_rng': batches.generator.get_state(), 'config_sha256': c.sha(c.CONFIG)})
        c.save(c.RUN/'history.json', history)
        c.event('block_complete', block=block, summary=summary)
    c.save(c.RUN/'result.json', {'completed': True, 'updates': 7000, 'only_run': 'A4_CSR_s17',
                               'controls_trained': False, 'test_predictions_generated': False})
    del optimizer, model, batches
    torch.cuda.empty_cache()
    finalize()


def restored(block, state='raw'):
    path = c.RUN/f'checkpoints/{state}/block{block:03d}.pt'
    payload = torch.load(path, map_location='cpu', weights_only=False)
    c.require(payload['config_sha256'] == c.sha(c.CONFIG), 'Checkpoint/config mismatch')
    model = build_model().cuda().eval()
    model.load_state_dict(payload['model'], strict=True)
    return model, path


def calibrate(model, config):
    old, _, _, io = c.legacy()
    before = {k: v.detach().cpu().clone() for k, v in model.named_parameters()}
    rng = io.rng_state()
    try:
        model.eval()
        for layer in model.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.reset_running_stats()
                layer.momentum = None
                layer.train()
        sampler, batches = training_loader(config)
        sampler.epoch = 0
        updates = 0
        with torch.no_grad():
            for j, batch in enumerate(batches):
                order = [k for pair in zip(torch.nonzero(batch['labels'] == 0).flatten().tolist(),
                                           torch.nonzero(batch['labels'] == 1).flatten().tolist()) for k in pair]
                for offset in range(0, 32, 8):
                    x = torch.stack([batch['images'][i] for i in order[offset:offset+8]]).cuda(non_blocking=True)
                    model(old.base.normalized(x))
                    updates += 1
                if updates == config['CMA_microbatches']:
                    break
        c.require(updates == 320, 'CMA exposures invalid')
        c.require(all(torch.equal(before[k], p.detach().cpu()) for k, p in model.named_parameters()), 'CMA modified learned weights')
        del batches
    finally:
        model.eval()
        for layer in model.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.momentum = .1
        io.restore_rng(rng)


def finalize():
    config = c.configuration()
    c.require((c.RUN/'result.json').exists() and c.load(c.RUN/'result.json')['completed'], 'Training not complete')
    c.verify_sources()
    history = c.load(c.RUN/'history.json')
    c.require([h['block'] for h in history] == list(range(1, 41)), 'Incomplete selection curve')
    selection = select(history)
    freeze_path = c.RUN/'decisions/finalists_before_cal.json'
    fixed = sorted(set(selection['pool_blocks']) | {20, 30, 35, 40})
    selection['raw_checkpoint_sha256'] = {str(b): c.sha(c.RUN/f'checkpoints/raw/block{b:03d}.pt') for b in fixed}
    if freeze_path.exists():
        c.require(c.load(freeze_path) == selection, 'Candidate freeze changed')
    else:
        c.save(freeze_path, selection)
    _, _, _, io = c.legacy()
    cma = {}
    for b in fixed:
        model, path = restored(b)
        if not (c.RUN/f'predictions/scale128/raw_block{b:03d}.csv').exists():
            evaluate(model, 'scale128', f'raw_block{b:03d}', config, config['W_conditions'])
        calibrate(model, config)
        target = c.RUN/f'checkpoints/CMA/block{b:03d}.pt'
        io.checkpoint(target, {'model': io.cpu_state(model), 'block': b, 'variant': 'A4_CSR',
                             'raw_checkpoint_sha256': c.sha(path), 'config_sha256': c.sha(c.CONFIG)})
        cma[b] = evaluate(model, 'select600', f'CMA_block{b:03d}', config)
        evaluate(model, 'scale128', f'CMA_block{b:03d}', config, config['W_conditions'])
        del model
    b = selection['primary_block']
    raw = history[b-1]['summary']
    bn_decision = bn_choice(raw, cma[b])
    preferred = bn_decision['state']
    chosen = [{'block': b, 'state': preferred, 'role': 'primary'}]
    if bn_decision['reason'] == 'processing_risk_guard':
        chosen.append({'block': b, 'state': 'raw', 'role': 'rawBN_guard_comparison'})
    # Alternative BN state only when neither direction dominates: a real metric tradeoff.
    if not cma_preferred(raw, cma[b]) and not cma_preferred(cma[b], raw) and raw != cma[b]:
        chosen.append({'block': b, 'state': 'CMA', 'role': 'BN_tradeoff'})
    for name in ('G_BA', 'RAW_BCE', 'G_AUC', 'END'):
        candidate = {'block': selection['roles'][name]['block'], 'state': 'raw', 'role': name}
        if not any(x['block'] == candidate['block'] and x['state'] == candidate['state'] for x in chosen):
            chosen.append(candidate)
        if len(chosen) == 3:
            break
    for item in chosen:
        item['checkpoint_sha256'] = c.sha(c.RUN/f"checkpoints/{item['state']}/block{item['block']:03d}.pt")
    decision_path = c.RUN/'decisions/final_before_test.json'
    decision = {'candidates': chosen, 'threshold': .5, 'inference': 'single_full512',
                'reference': 'historical_FS_not_new_matched_ablation', 'cal_can_reorder': False,
                'BN_choice': bn_decision}
    if decision_path.exists():
        c.require(c.load(decision_path) == decision, 'Final freeze changed')
    else:
        c.save(decision_path, decision)
    for item in chosen:
        model, _ = restored(item['block'], item['state'])
        evaluate(model, 'cal600', f"{item['state']}_block{item['block']:03d}", config)
        del model
    c.save(c.RUN/'CMA_summary.json', {str(k): v for k, v in cma.items()})
    from scripts.cross_scale_v28.reporting import report
    report(history, decision)
    c.event('finalized_no_test_export', decision=decision)


def export(allow_test=False):
    config = c.configuration()
    c.require(allow_test, 'Test export needs a separate explicit action')
    c.verify_sources()
    old, _, _, _ = c.legacy()
    decision = c.load(c.RUN/'decisions/final_before_test.json')
    sample = c.rows(c.ROOT/'data/versions/ai_detection_20261125/sample_submission.csv')
    for item in decision['candidates']:
        model, path = restored(item['block'], item['state'])
        c.require(c.sha(path) == item['checkpoint_sha256'], 'Frozen checkpoint changed')
        output = []
        with torch.inference_mode():
            for batch in loader(TestImages()):
                z = model(old.base.normalized(torch.stack(batch['images']).cuda())).flatten().float().cpu().tolist()
                c.require(np.isfinite(z).all(), 'Nonfinite test logits')
                output.extend({'image_id': identity, 'label': int(score >= 0)} for identity, score in zip(batch['image_ids'], z))
        c.require([r['image_id'] for r in output] == [r['image_id'] for r in sample], 'Official submission order differs')
        name = f"submission_V28_A4_CSR_s17_b{item['block']:02d}_{item['state']}_single.csv"
        destination = c.STATE/'delivery'/name
        c.table(destination, output)
        c.save(destination.with_suffix('.json'), {**item, 'submission_sha256': c.sha(destination),
                                                'rows': len(output), 'threshold': .5, 'uploaded': False})
        del model

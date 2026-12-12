"""V33 frozen development comparisons, conditional gate and submission audit."""
import argparse
import math
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch
from torch import nn

import v33_run as v
from local_bag_v26 import common as old
from local_bag_v26 import data as v26

STATE, ROOT = v.STATE, v.ROOT
REF_NAME = 'reference_v26'
REF_ROOT = ROOT / 'runs/V26_LOCAL_RGB_BAG_s17'
A = v.Run('rgb_midlow')
SINGLE = v.Run('fs_single')
DUAL = v.Run('fs_dual')
CHECK = ('P0_RAW', 'P1_J75', 'P2_PRE384', 'P3_MID384', 'U4', 'U6') + v.EXTRA
PRIMARY = 'P3_MID384'


def checkpoint(run, block, bn='raw'):
    if run.name == REF_NAME:
        return REF_ROOT / 'checkpoints/raw' / f'block{block:03}.pt'
    return run.checkpoint(block, bn)


def load_model(run, path):
    state = torch.load(path, map_location='cpu', weights_only=False)
    assert state['kind'] in ('raw', 'CMA_trainBN')
    model = v.make(run).cuda().eval()
    model.load_state_dict(state['model'], strict=True)
    return model


def pred(run, name, block, bn='raw', suffix=''):
    if run.name == REF_NAME and name == 'select600' and not suffix:
        return REF_ROOT / 'predictions/select600' / f'block{block:03}_raw_grid16.csv'
    return run.folder / 'predictions' / name / f'{bn}_b{block:03}{suffix}.csv'


def assess(run, block, name, conditions, suffix='_full', bn='raw', intervention=False):
    path = checkpoint(run, block, bn)
    model = load_model(run, path)
    try:
        return v.evaluate(run, model, name, conditions, f'{bn}_b{block:03}{suffix}',
                          old.sha(path), intervention=intervention)
    finally:
        del model


def match(paths, condition):
    listings = []
    for path in paths:
        records = [r for r in old.read_rows(path) if r['condition'] == condition]
        records.sort(key=lambda row: row['image_id'])
        assert records and len({r['image_id'] for r in records}) == len(records)
        listings.append(records)
    base = [(r['image_id'], r['label']) for r in listings[0]]
    assert all([(r['image_id'], r['label']) for r in rows] == base for rows in listings[1:])
    return listings


def changes(paths, condition):
    before, after = match(paths, condition)
    y = np.array([int(r['label']) for r in before])
    a, b = (np.array([float(r['logit']) for r in rows]) for rows in (before, after))
    shift = b - a
    old_correct, new_correct = (a >= 0) == y, (b >= 0) == y
    groups = {}
    for label in (0, 1):
        mask = y == label
        groups[str(label)] = {'corrected': int((mask & ~old_correct & new_correct).sum()),
                              'new_errors': int((mask & old_correct & ~new_correct).sum()),
                              'mean_logit_shift': float(shift[mask].mean())}
    return {'by_label': groups, 'flips': int((old_correct != new_correct).sum()),
            'metrics_before': v.measure(before), 'metrics_after': v.measure(after)}


def ranking_replications(y, score, weights):
    """Weighted Mann-Whitney AUC with tie correction for resampled image IDs."""
    index = np.argsort(score, kind='stable')
    group = np.flatnonzero(np.r_[True, np.diff(score[index]) != 0])
    neg = np.add.reduceat(weights[:, index] * (y[index] == 0), group, axis=1)
    pos = np.add.reduceat(weights[:, index] * (y[index] == 1), group, axis=1)
    return np.sum(pos * (np.cumsum(neg, axis=1) - neg * .5), axis=1) / (pos.sum(1) * neg.sum(1))


def paired_window(before, after, condition):
    reference = None
    outcomes = []
    for old_path, new_path in zip(before, after, strict=True):
        left, right = match((old_path, new_path), condition)
        ids = [(r['image_id'], r['label']) for r in left]
        assert reference is None or ids == reference
        reference = ids
        outcomes.append(([float(r['logit']) for r in left], [float(r['logit']) for r in right]))
    y = np.array([int(label) for _, label in reference])
    rng = np.random.default_rng(33003)
    weights = np.zeros((5000, len(y)), dtype=np.uint16)
    for label in (0, 1):
        ix = np.flatnonzero(y == label)
        weights[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), size=len(weights))
    auc = np.zeros(len(weights))
    ba = np.zeros(len(weights))
    auc_diff, ba_diff, tpr_diff = [], [], []
    for raw_a, raw_b in outcomes:
        a, b = np.asarray(raw_a), np.asarray(raw_b)
        auc += ranking_replications(y, b, weights) - ranking_replications(y, a, weights)
        correctness = ((b >= 0) == y).astype(float) - ((a >= 0) == y)
        balanced = correctness / np.bincount(y)[y] / 2
        ba += weights @ balanced
        changes_a = v.metrics(y, a)
        changes_b = v.metrics(y, b)
        auc_diff.append(changes_b['AUC'] - changes_a['AUC'])
        ba_diff.append(float(balanced.sum()))
        a_fpr, a_tpr, _ = v.roc_curve(y, a, drop_intermediate=False)
        b_fpr, b_tpr, _ = v.roc_curve(y, b, drop_intermediate=False)
        tpr_diff.append(float(np.interp(.1, b_fpr, b_tpr) - np.interp(.1, a_fpr, a_tpr)))
    n = len(outcomes)
    return {'N': len(y), 'snapshots': n, 'AUC_diff': float(np.mean(auc_diff)),
            'AUC_CI95': (np.quantile(auc / n, [.025, .975])).tolist(),
            'BA_diff': float(np.mean(ba_diff)), 'BA_CI95': np.quantile(ba / n, [.025, .975]).tolist(),
            'AI_at_FPR10_diff': float(np.mean(tpr_diff))}


def review_blocks(run):
    history = old.load(run.folder / 'history.json')
    assert len(history) == run.blocks
    get = lambda r, c, m: r['metrics'][c][m]
    roles = {
        'raw_BCE': min(history, key=lambda r: get(r, 'P0_RAW', 'BCE'))['block'],
        'raw_BA': max(history, key=lambda r: get(r, 'P0_RAW', 'BA'))['block'],
        'P3_AUC': max(history, key=lambda r: get(r, PRIMARY, 'AUC'))['block'],
        'P3_TPR10': max(history, key=lambda r: get(r, PRIMARY, 'AI_at_FPR10'))['block'],
        'endpoint': run.blocks,
    }
    neighbors = {}
    for b in sorted(set(roles.values())):
        neighbors[str(b)] = [{'block': line['block'], 'metrics': line['metrics']}
                             for line in history[max(0, b-2):min(run.blocks, b+1)]]
    return roles, neighbors


def condition_delta(a, b, condition, field):
    return float(b[condition][field] - a[condition][field])


def compare_summary(old_summary, new_summary):
    return {condition: {field: condition_delta(old_summary, new_summary, condition, field)
                        for field in ('AUC', 'AI_at_FPR10', 'BA', 'BCE', 'real_recall', 'AI_recall')}
            for condition in new_summary if condition in old_summary}


def clear_cost(delta):
    return (delta['P0_RAW']['BA'] >= -.01 and
            min(delta[c]['real_recall'] for c in ('P0_RAW', 'P1_J75')) >= -.02)


def cma(run, block):
    raw = checkpoint(run, block)
    target = checkpoint(run, block, 'CMA')
    if target.exists():
        saved = torch.load(target, map_location='cpu', weights_only=False)
        assert saved['source_checkpoint_sha256'] == old.sha(raw)
        return
    model = load_model(run, raw)
    before = old.cpu_state(model)
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    for module in bns:
        module.reset_running_stats()
        module.momentum = None
        module.train()
    rows = v.role('fit6800')
    sampler = v.Sampler(rows, 80)
    sampler.start_step = 12000
    batches = v26.loader(v.TrainingBags(run, rows), sampler=sampler, workers=4)
    with torch.no_grad():
        for batch in batches:
            for inputs in batch['images'].split(8):
                model(inputs.cuda().float().div_(255))
    state = old.cpu_state(model)
    for key, value in state.items():
        if key.endswith(('running_mean', 'running_var', 'num_batches_tracked')):
            assert torch.isfinite(value).all()
            if key.endswith('num_batches_tracked'):
                assert int(value) == 320
        else:
            assert torch.equal(before[key], value)
    old.checkpoint(target, {'kind': 'CMA_trainBN', 'model': state,
                            'source_checkpoint_sha256': old.sha(raw), 'block': block})


def review(run, baseline):
    name = run.name
    path = STATE / f'{name}_review.json'
    if path.exists():
        return old.load(path)
    v.status('development_review', run=name)
    roles, neighbors = review_blocks(run)
    old.freeze(STATE / 'decisions' / f'{name}_before_cal.json', {'roles': roles, 'neighbors': neighbors,
               'checkpoint_sha256': {str(b): old.sha(checkpoint(run, b)) for b in set(roles.values())}})
    window = list(range(run.blocks - 9, run.blocks + 1))
    exact = paired_window([pred(baseline, 'select600', b) for b in window],
                          [pred(run, 'select600', b) for b in window], PRIMARY)
    details = {}
    for b in sorted(set(roles.values())):
        new = assess(run, b, 'cal600', CHECK)
        base = assess(baseline, b, 'cal600', CHECK)
        delta = compare_summary(base, new)
        transfer = any(delta[k]['AUC'] > 0 and delta[k]['AI_at_FPR10'] >= 0
                       for k in ('Q80_MID400', 'G2')) and all(
                           delta[k]['AUC'] >= -.01 and delta[k]['AI_at_FPR10'] >= -.02
                           for k in ('Q80_MID400', 'G2'))
        details[str(b)] = {'cal': new, 'matched_cal': base, 'delta': delta, 'transfer': transfer,
                           'clear_cost': clear_cost(delta),
                           'P3_changes': changes((pred(baseline, 'cal600', b, suffix='_full'),
                                                  pred(run, 'cal600', b, suffix='_full')), PRIMARY),
                           'BN': 'raw'}
    raw_b = roles['raw_BCE']
    p3_b = roles['P3_AUC']
    selected = raw_b
    raw = details[str(raw_b)]
    p3 = details[str(p3_b)]
    delta = compare_summary(raw['cal'], p3['cal'])
    if (p3['transfer'] and p3['clear_cost'] and clear_cost(delta)
            and delta[PRIMARY]['AUC'] >= .005 and delta[PRIMARY]['AI_at_FPR10'] >= .015):
        selected = p3_b
    picked = details[str(selected)]
    p3_delta = picked['delta'][PRIMARY]
    if p3_delta['AUC'] >= -.005 and (abs(p3_delta['real_recall'] - p3_delta['AI_recall']) > .07):
        v.status('CMA_diagnostic', run=name, block=selected)
        cma(run, selected)
        alt = assess(run, selected, 'cal600', CHECK, bn='CMA')
        bn_delta = compare_summary(picked['cal'], alt)
        picked['CMA_diagnostic'] = {'metrics': alt, 'delta': bn_delta}
        if (clear_cost(bn_delta) and bn_delta[PRIMARY]['BA'] > .03
                and bn_delta[PRIMARY]['AUC'] >= -.002
                and min(bn_delta[PRIMARY]['real_recall'], bn_delta[PRIMARY]['AI_recall']) >= -.02):
            picked['BN'] = 'CMA'
    advance = bool(exact['AUC_diff'] >= .01 and exact['AUC_CI95'][0] > 0
                   and p3_delta['AUC'] > 0 and p3_delta['AI_at_FPR10'] > 0
                   and picked['transfer'] and picked['clear_cost'])
    result = {'run': name, 'roles': roles, 'window': exact, 'window_blocks': window,
              'candidates': details, 'selected_block': selected, 'selected_BN': picked['BN'],
              'advance_to_holdout': advance}
    if run == DUAL:
        assess(run, selected, 'cal600', CHECK, suffix='_vision_intervention', intervention=True)
        result['dualscale_intervention'] = {
            condition: changes((pred(run, 'cal600', selected, suffix='_vision_intervention'),
                                pred(run, 'cal600', selected, suffix='_full')), condition)
            for condition in ('P0_RAW', PRIMARY, 'Q80_MID400', 'G2')}
    old.save(path, result)
    return result


def replay_reference():
    path = STATE / 'checks/reference_b55_replay.json'
    if path.exists():
        return
    v.status('reference_replay')
    run = v.Run(REF_NAME)
    assess(run, 55, 'select600', ('P0_RAW',), suffix='_replay')
    source, current = match((pred(run, 'select600', 55), pred(run, 'select600', 55, suffix='_replay')), 'P0_RAW')
    maximum = max(abs(float(l['logit']) - float(r['logit'])) for l, r in zip(source, current, strict=True))
    flips = sum(l['prediction'] != r['prediction'] for l, r in zip(source, current, strict=True))
    old.save(path, {'N': len(source), 'max_logit_delta': maximum, 'class_flips': flips, 'passed': flips == 0 and maximum <= .001})
    assert flips == 0 and maximum <= .001


def fold_review(baseline, alternative):
    blocks = [27, 29, 31, 33, 35] if alternative.ferret else [44, 46, 48, 50, 52]
    paths = {}
    role = 'holdout_F1024_854'
    for run in (baseline, alternative):
        assert old.load(run.folder / 'training_complete.json')['updates'] == run.steps
        for b in blocks:
            assess(run, b, role, ('P0_RAW', PRIMARY, 'U6'))
        paths[run.name] = [pred(run, role, b, suffix='_full') for b in blocks]
    left, right = paths[baseline.name], paths[alternative.name]
    result = {'runs': [baseline.name, alternative.name], 'blocks': blocks,
              'fixed_endpoint': {c: changes((left[-1], right[-1]), c) for c in ('P0_RAW', PRIMARY, 'U6')},
              'window': {c: paired_window(left, right, c) for c in ('P0_RAW', PRIMARY, 'U6')}}
    old.save(STATE / 'F1024_review.json', result)
    return result


def export_model(run, descriptor, template, fs, v26_b55):
    bn, block = descriptor['BN'], descriptor['block']
    filename = f'submission_V33_{run.name.upper()}_s17_b{block:03}_{bn}BN_grid16.csv'
    assess(run, block, 'test1000', ('official',), suffix='_official', bn=bn)
    prediction_path = pred(run, 'test1000', block, bn, '_official')
    predictions = old.read_rows(prediction_path)
    receipt = old.load(prediction_path.with_suffix('.json'))
    assert receipt['checkpoint_sha256'] == descriptor['checkpoint_sha256']
    assert len(predictions) == len(template) == 1000
    assert [r['image_id'] for r in predictions] == template
    logits = np.array([float(r['logit']) for r in predictions])
    assert np.isfinite(logits).all()
    outputs = dict(zip(template, (logits >= 0).astype(int).tolist(), strict=True))
    values = {'file': filename, 'run': run.name, 'block': block, 'BN': bn,
              'checkpoint_sha256': descriptor['checkpoint_sha256']}
    probability = expit(logits)
    return write_submission(values, outputs, template, fs, v26_b55, probability), probability


def write_submission(values, outputs, template, fs, v26_b55, probabilities):
    path = STATE / 'delivery' / values['file']
    old.table(path, [{'image_id': key, 'label': outputs[key]} for key in template])
    readback = old.read_rows(path)
    assert list(readback[0]) == ['image_id', 'label']
    assert len(set(template)) == len(readback) == 1000
    assert [r['image_id'] for r in readback] == template
    assert [int(r['label']) for r in readback] == [outputs[key] for key in template]
    true = sum(outputs.values())
    flips_up = sum(not fs[key] and outputs[key] for key in template)
    flips_down = sum(fs[key] and not outputs[key] for key in template)
    return {**values, 'path': str(path), 'sha256': old.sha(path), 'predicted_AI': true,
            'predicted_real': 1000 - true, 'FS_real_to_AI': flips_up, 'FS_AI_to_real': flips_down,
            'V26_b55_real_to_AI': sum(not v26_b55[key] and outputs[key] for key in template),
            'V26_b55_AI_to_real': sum(v26_b55[key] and not outputs[key] for key in template),
            'near_threshold_045_055': int(((probabilities >= .45) & (probabilities <= .55)).sum())}


def write_report(summaries, catalog, fold):
    lines = ['# V33 实验与提交审计', '',
             '| 实验 | P3 窗口 AUC 差 | 95% 图像配对区间 | P3 同误报率检出差 | 选点 | 跨处理门槛 |',
             '|---|---:|---:|---:|---|---|']
    for summary in summaries:
        result = summary['window']
        ci = result['AUC_CI95']
        lines.append(f"| {summary['run']} | {result['AUC_diff']:+.4f} | [{ci[0]:+.4f}, {ci[1]:+.4f}] | "
                     f"{result['AI_at_FPR10_diff']:+.2%} | b{summary['selected_block']:02} {summary['selected_BN']} | "
                     f"{'通过' if summary['advance_to_holdout'] else '未通过'} |")
    lines.extend(['', '## 冻结候选的开发集复核', '',
                  '| 实验 | 原图 BA | P3 AUC | P2→P3 AUC 差 | P3 真实召回 | P3 AI 召回 | P3 AI 检出@10% FPR |',
                  '|---|---:|---:|---:|---:|---:|---:|'])
    for summary in summaries:
        picked = summary['candidates'][str(summary['selected_block'])]
        cal = picked['CMA_diagnostic']['metrics'] if summary['selected_BN'] == 'CMA' else picked['cal']
        p3 = cal[PRIMARY]
        drop = p3['AUC'] - cal['P2_PRE384']['AUC']
        lines.append(f"| {summary['run']} | {cal['P0_RAW']['BA']:.2%} | {p3['AUC']:.4f} | "
                     f"{drop:+.4f} | {p3['real_recall']:.2%} | {p3['AI_recall']:.2%} | {p3['AI_at_FPR10']:.2%} |")
    lines.extend(['', '## F1024', '', f"运行状态为 `{(fold or {}).get('state', 'unknown')}`。"])
    if (STATE / 'F1024_review.json').exists():
        stats = old.load(STATE / 'F1024_review.json')['window'][PRIMARY]
        lines.extend(['', f"未见历史尺寸组 P3 的窗口 AUC 变化为 {stats['AUC_diff']:+.4f}，"
                           f"同误报率检出变化为 {stats['AI_at_FPR10_diff']:+.2%}。"])
    lines.extend(['', '## 提交文件', '',
                  '| 优先级 | 文件 | 预测真实 / AI | 相对 F_S 真实→AI / AI→真实 | 相对 V26 b55 真实→AI / AI→真实 | 阈值附近 |',
                  '|---|---|---:|---:|---:|---:|'])
    for item in catalog:
        lines.append(f"| {item['priority']} | [{item['file']}](delivery/{item['file']}) | "
                     f"{item['predicted_real']} / {item['predicted_AI']} | "
                     f"{item['FS_real_to_AI']} / {item['FS_AI_to_real']} | "
                     f"{item['V26_b55_real_to_AI']} / {item['V26_b55_AI_to_real']} | "
                     f"{item['near_threshold_045_055']} |")
    lines.extend(['', '阈值固定 0.5。测试预测用于分布诊断，候选顺序在测试推理前冻结。', ''])
    target = STATE / '实验结果与候选.md'
    temporary = target.with_suffix('.tmp')
    temporary.write_text('\n'.join(lines), encoding='utf-8')
    old.replace(temporary, target)


def export():
    if (STATE / 'completion.json').exists():
        return
    summaries = [old.load(STATE / f'{run.name}_review.json') for run in (A, DUAL)
                 if (STATE / f'{run.name}_review.json').exists()]
    assert summaries
    chosen = []
    for summary in summaries:
        run = v.Run(summary['run'])
        if run == DUAL and not (summary['window']['AUC_diff'] > 0 and
                                summary['candidates'][str(summary['selected_block'])]['clear_cost']):
            continue
        block, bn = summary['selected_block'], summary['selected_BN']
        chosen.append({'run': run.name, 'block': block, 'BN': bn, 'threshold': .5,
                       'checkpoint_sha256': old.sha(checkpoint(run, block, bn))})
    assert chosen
    first = summaries[0]
    fuse = first['advance_to_holdout']
    decision = {'single_candidates': chosen, 'fixed_equal_probability_FS': fuse}
    old.freeze(STATE / 'decisions/final_before_test.json', decision)
    v.status('exporting_frozen_candidates', candidates=len(chosen))
    sample = ROOT / 'data/versions/ai_detection_20261125/sample_submission.csv'
    template = [r['image_id'] for r in old.read_rows(sample)]
    fs_rows = {r['image_id']: r for r in old.read_rows(ROOT / 'runs/V22_M_OLD_s17/predictions/test1000/block040.csv')}
    assert set(fs_rows) == set(template)
    fs_prob = np.array([float(fs_rows[key]['probability']) for key in template])
    assert np.isfinite(fs_prob).all()
    fs = {key: int(prob >= .5) for key, prob in zip(template, fs_prob, strict=True)}
    legacy = old.read_rows(ROOT / 'research/local_bag_v26_20261209/delivery'
                          / 'submission_V26_LOCAL_RGB_BAG_s17_block055_raw_grid16.csv')
    assert [r['image_id'] for r in legacy] == template
    v26_b55 = {r['image_id']: int(r['label']) for r in legacy}
    catalog = []
    for i, item in enumerate(chosen):
        record, probability = export_model(v.Run(item['run']), item, template, fs, v26_b55)
        catalog.append({'priority': i + 1, **record})
        if fuse and i == 0:
            mixed = (probability + fs_prob) * .5
            outputs = dict(zip(template, (mixed >= .5).astype(int).tolist(), strict=True))
            fusion = write_submission({'file': 'submission_V33_V26_selected_plus_FS_equal_probability.csv',
                                       'run': 'V33+F_S', 'source_submission_sha256': record['sha256']},
                                      outputs, template, fs, v26_b55, mixed)
    if fuse:
        catalog.append({'priority': 'optional_system', **fusion})
    fold = old.load(STATE / 'queue.json').get('F1024')
    old.save(STATE / 'delivery/catalog.json', catalog)
    write_report(summaries, catalog, fold)
    old.save(STATE / 'completion.json', {'time': old.now(), 'candidates': catalog,
             'A_advance': summaries[0]['advance_to_holdout'],
             'B_advance': next((x['advance_to_holdout'] for x in summaries if x['run'] == DUAL.name), None),
             'F1024': fold, 'uploaded': False})
    v.status('complete', candidates=len(catalog))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('replay', 'A', 'B', 'fold_rgb', 'fold_fs', 'export'))
    args = parser.parse_args()
    old.setup()
    if args.phase == 'replay':
        replay_reference()
    elif args.phase == 'A':
        review(A, v.Run(REF_NAME))
    elif args.phase == 'B':
        review(DUAL, SINGLE)
    elif args.phase == 'fold_rgb':
        fold_review(v.Run('fold_rgb'), v.Run('fold_rgb_midlow'))
    elif args.phase == 'fold_fs':
        fold_review(v.Run('fold_fs_single'), v.Run('fold_fs_dual'))
    else:
        export()


if __name__ == '__main__':
    main()

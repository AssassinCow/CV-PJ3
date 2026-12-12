from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from rgb_residual_v25 import common as c
from rgb_residual_v25.data import TrainingImages, Sampler, loader
from rgb_residual_v25.evaluation import evaluate, predict_test
from rgb_residual_v25.models import make


def load_model(path):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    c.require(saved.get('kind') in ('raw', 'CMA_trainBN'), 'ordinary weights required')
    model = make().cuda().eval()
    model.load_state_dict(saved['model'], strict=True)
    return model


def candidate_blocks():
    history = c.load(c.RUN / 'history.json')
    c.require(len(history) == 40 and history[-1]['global_step'] == 7000, 'training not complete')
    roles = {
        'RAW_BCE': min(history, key=lambda r: (r['summary']['raw']['BCE'], -r['summary']['raw']['BA'], r['block']))['block'],
        'RAW_ACC': min(history, key=lambda r: (-r['summary']['raw']['BA'], r['summary']['raw']['BCE'], r['block']))['block'],
        'PRESSURE': min(history, key=lambda r: (-r['summary']['pressure']['BA'], -r['summary']['pressure']['AUC'], r['summary']['pressure']['BCE'], r['block']))['block'],
        'ENDPOINT': 40}
    c.freeze(c.STATE / 'decisions/candidate_roles.json', {'roles': roles, 'all_40_blocks_reviewed': True,
        'early_pressure_candidate_warning': roles['PRESSURE'] <= 4,
        'test_used': False, 'predict_AI_balance_used': False, 'time_frozen': c.load(c.STATE / 'decisions/candidate_roles.json')['time_frozen'] if (c.STATE / 'decisions/candidate_roles.json').exists() else c.now()})
    table = []
    for row in history:
        table.append({'block': row['block'], 'global_step': row['global_step'],
                      'roles': '|'.join(k for k, b in roles.items() if b == row['block']),
                      **{'raw_' + key: row['summary']['raw'][key] for key in ('BA', 'AUC', 'BCE', 'real_recall', 'AI_recall')},
                      **{'pressure_' + key: row['summary']['pressure'][key] for key in ('BA', 'AUC', 'BCE', 'real_recall', 'AI_recall')},
                      'checkpoint_sha256': row['checkpoint_sha256']})
    c.table(c.STATE / 'selection/all_blocks.csv', table)
    return sorted(set(roles.values()))


def derive_BN(blocks):
    receipt = c.STATE / 'calibration/receipt.json'
    if receipt.exists():
        saved = c.load(receipt)
        c.require(saved['blocks'] == blocks, 'BN candidate blocks changed')
        for path, expected in saved['artifacts_sha256'].items():
            c.require(c.sha(c.ROOT / path) == expected, 'BN derived artifact changed')
        return
    models, original, outputs = {}, {}, {}
    for block in blocks:
        path = c.RUN / f'checkpoints/raw/block{block:03d}.pt'
        original[block] = torch.load(path, map_location='cpu', weights_only=False)['model']
        model = load_model(path).requires_grad_(False)
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.reset_running_stats()
                module.momentum = None
                module.train()
        models[block] = model
    dataset = TrainingImages(c.role('fit6800'))
    batches = loader(dataset, sampler=Sampler(dataset.rows, start_step=7000, steps=80),
                     workers=c.load(c.STATE / 'checks/preflight.json')['workers'])
    manifest = []
    pixels_digest = hashlib.sha256()
    c.status('BN_calibration_started', blocks=blocks, exposures=2560, microbatch=8)
    with torch.inference_mode():
        for bi, batch in enumerate(batches):
            for start in range(0, 32, 8):
                c.require(int(batch['labels'][start:start + 8].sum()) == 4, 'BN class balance')
                images = batch['images'][start:start + 8].cuda(non_blocking=True).float().div_(255)
                for model in models.values():
                    logits = model(images)
                    c.require(bool(torch.isfinite(logits).all()), 'BN derivation nonfinite')
                for image, meta in zip(batch['images'][start:start + 8], batch['metadata'][start:start + 8]):
                    pixels = image.permute(1, 2, 0).contiguous().numpy().tobytes()
                    c.require(hashlib.sha256(pixels).hexdigest() == meta['pixel_sha256'], 'BN pixel digest mismatch')
                    pixels_digest.update(pixels)
                    manifest.append({'exposure': len(manifest), 'microbatch': bi * 4 + start // 8, **meta})
            if bi % 10 == 0 or bi == 79:
                c.status('BN_calibration', batches=bi + 1, total_batches=80, blocks=blocks)
    c.require(len(manifest) == 2560, 'BN exposure count')
    manifest_path = c.STATE / 'calibration/exposures.csv'
    c.table(manifest_path, manifest)
    artifacts = [manifest_path]
    checks = {}
    for block, model in models.items():
        result = c.cpu_state(model)
        changed = [key for key in result if not torch.equal(result[key], original[block][key])]
        c.require(all(key.endswith(('running_mean', 'running_var', 'num_batches_tracked')) for key in changed), 'learnable parameter changed during BN')
        counts = [int(v) for key, v in result.items() if key.endswith('num_batches_tracked')]
        c.require(set(counts) == {320}, 'BN update count')
        path = c.RUN / f'checkpoints/derived/block{block:03d}_CMA.pt'
        c.checkpoint(path, {'model': result, 'kind': 'CMA_trainBN', 'block': block,
                   'source_checkpoint_sha256': c.sha(c.RUN / f'checkpoints/raw/block{block:03d}.pt'),
                   'contract_sha256': c.sha(c.STATE / 'contract.json'), 'exposure_sha256': c.sha(manifest_path),
                   'pixel_stream_sha256': pixels_digest.hexdigest()})
        replay = torch.load(path, map_location='cpu', weights_only=False)['model']
        c.require(all(torch.equal(result[k], replay[k]) for k in result), 'BN reload mismatch')
        artifacts.append(path)
        checks[str(block)] = {'changed_buffer_keys': changed, 'all_learnable_parameters_unchanged': True,
                              'BN_modules': len(counts), 'BN_updates': 320, 'reload_exact': True}
    c.save(receipt, {'blocks': blocks, 'exposures': 2560, 'unique_IDs': len({m['image_id'] for m in manifest}),
                    'classes': dict(Counter(m['label'] for m in manifest)), 'checks': checks,
                    'calibration_pixels_sha256': pixels_digest.hexdigest(),
                    'artifacts_sha256': {str(p.relative_to(c.ROOT)).replace('\\', '/'): c.sha(p) for p in artifacts}})
    del models, model, batches, dataset, original, outputs, result, replay
    gc.collect()
    torch.cuda.empty_cache()


def state_descriptor(block, bn, tta):
    path = c.RUN / (f'checkpoints/raw/block{block:03d}.pt' if bn == 'raw' else f'checkpoints/derived/block{block:03d}_CMA.pt')
    tag = f'block{block:03d}_{bn}_' + ('D4' if tta else 'single')
    return {'block': block, 'BN': bn, 'TTA': tta, 'tag': tag,
            'checkpoint': str(path.relative_to(c.ROOT)).replace('\\', '/'), 'checkpoint_sha256': c.sha(path)}


def review_states(blocks):
    path = c.STATE / 'selection/states.json'
    if path.exists():
        return c.load(path)
    states = []
    for block in blocks:
        for bn in ('raw', 'CMA'):
            descriptor = state_descriptor(block, bn, False)
            model = load_model(c.ROOT / descriptor['checkpoint'])
            for tta in (False, True):
                descriptor = state_descriptor(block, bn, tta)
                c.status('deployment_state_review', role='select600', **descriptor)
                measured = evaluate(model, 'select600', descriptor['tag'], descriptor['checkpoint_sha256'], tta)
                states.append({**descriptor, 'summary': measured})
            del model
            gc.collect()
            torch.cuda.empty_cache()
    c.save(path, states)
    c.table(c.STATE / 'selection/deployment_state_metrics.csv',
            [{'tag': s['tag'], 'block': s['block'], 'BN': s['BN'], 'TTA': s['TTA'],
              **{'raw_' + k: s['summary']['raw'][k] for k in ('BA', 'AUC', 'BCE', 'real_recall', 'AI_recall')},
              **{'pressure_' + k: s['summary']['pressure'][k] for k in ('BA', 'AUC', 'BCE', 'real_recall', 'AI_recall')}} for s in states])
    return states


def labels_for(state, role='select600'):
    rows = c.read_rows(c.RUN / 'predictions' / role / (state['tag'] + '.csv'))
    return tuple(int(row['prediction']) for row in rows)


def finalists(states):
    path = c.STATE / 'decisions/finalists_before_cal.json'
    if path.exists():
        return c.load(path)['finalists']
    def dominates(a, b):
        av = [a['summary'][g]['BA'] for g in ('raw', 'pressure')]
        bv = [b['summary'][g]['BA'] for g in ('raw', 'pressure')]
        return all(x >= y for x, y in zip(av, bv)) and any(x > y for x, y in zip(av, bv))
    pareto = [s for s in states if not any(dominates(t, s) for t in states)]
    first = min(pareto, key=lambda s: (-s['summary']['pressure']['BA'], -s['summary']['pressure']['AUC'],
                                     s['summary']['raw']['BCE'], s['block'], s['tag']))
    selected = [{**first, 'selection_path': 'pressure'}]
    first_labels = labels_for(first)
    remaining = sorted([s for s in states if s['tag'] != first['tag']],
                       key=lambda s: (s['summary']['raw']['BCE'], -s['summary']['raw']['BA'],
                                      -s['summary']['pressure']['BA'], s['block'], s['tag']))
    for item in remaining:
        if labels_for(item) != first_labels:
            selected.append({**item, 'selection_path': 'raw_BCE'})
            break
    c.freeze(path, {'finalists': selected, 'Pareto_tags': [s['tag'] for s in pareto],
                   'threshold': .5, 'time': c.now(), 'test_used': False, 'cal_used': False,
                   'no_AI_balance_penalty': True})
    return selected


def delayed_review(selected):
    path = c.STATE / 'decisions/final_before_test.json'
    if path.exists():
        return c.load(path)
    reviewed = []
    for item in selected:
        model = load_model(c.ROOT / item['checkpoint'])
        c.status('delayed_review', tag=item['tag'], role='cal600')
        measured = evaluate(model, 'cal600', item['tag'], item['checkpoint_sha256'], item['TTA'])
        reviewed.append({**item, 'cal600': measured})
        del model
        gc.collect()
        torch.cuda.empty_cache()
    swapped = False
    if len(reviewed) == 2:
        a, b = reviewed
        av, bv = [a['cal600'][g]['BA'] for g in ('raw', 'pressure')], [b['cal600'][g]['BA'] for g in ('raw', 'pressure')]
        if all(y >= x for x, y in zip(av, bv)) and any(y > x for x, y in zip(av, bv)):
            reviewed.reverse()
            swapped = True
    archives = [state_descriptor(b, bn, tta) for b in sorted({s['block'] for s in reviewed})
                for bn in ('raw', 'CMA') for tta in (False, True)]
    result = {'finalists': reviewed, 'archive_states': archives, 'cal_dominance_order_swap': swapped,
              'cal600_was_used_for_deployment_order_not_final_test': True, 'threshold': .5,
              'test_used': False, 'time_frozen': c.now(), 'contract_sha256': c.sha(c.STATE / 'contract.json')}
    c.freeze(path, result)
    return result


def export_all(frozen):
    catalog = []
    template_path = c.ROOT / 'data/versions/ai_detection_20261125/sample_submission.csv'
    template = c.read_rows(template_path)
    ids = [r['image_id'] for r in template]
    c.require(len(ids) == len(set(ids)) == 1000, 'official template identity')
    for state in frozen['archive_states']:
        c.status('test_export', tag=state['tag'], TTA=state['TTA'])
        model = load_model(c.ROOT / state['checkpoint'])
        records = predict_test(model, state['tag'], state['checkpoint_sha256'], state['TTA'])
        lookup = {r['image_id']: r for r in records}
        c.require(set(lookup) == set(ids), 'test/template ID mismatch')
        rows = [{'image_id': identity, 'label': int(lookup[identity]['prediction'])} for identity in ids]
        path = c.STATE / 'delivery' / ('submission_V25_RGB_MED_R18_s17_' + state['tag'] + '.csv')
        c.table(path, rows)
        replay = c.read_rows(path)
        c.require([r['image_id'] for r in replay] == ids and len(replay) == 1000, 'submission ID/order mismatch')
        c.require(set(replay[0]) == {'image_id', 'label'} and set(r['label'] for r in replay) <= {'0', '1'}, 'submission format')
        priority = next((i + 1 for i, s in enumerate(frozen['finalists']) if s['tag'] == state['tag']), None)
        catalog.append({'tag': state['tag'], 'priority': priority, 'file': str(path.relative_to(c.ROOT)).replace('\\', '/'),
                        'sha256': c.sha(path), 'predicted_AI': sum(r['label'] for r in rows),
                        'checkpoint_sha256': state['checkpoint_sha256'], 'BN': state['BN'], 'TTA': state['TTA'],
                        'classification_threshold': .5, 'external_score': None})
        del model
        gc.collect()
        torch.cuda.empty_cache()
    c.save(c.STATE / 'delivery/submission_catalog.json', catalog)
    c.table(c.STATE / 'delivery/submission_catalog.csv', catalog)
    # Test agreement is computed only after all deployment decisions have been frozen.
    old_path = c.ROOT / 'runs/V22_M_OLD_s17/predictions/test1000/block040.csv'
    if not old_path.exists():
        old_path = c.ROOT / 'research/history_control_v22_20261206/test_distributions/V22_M_OLD_s17/block040.csv'
    if old_path.exists():
        old_rows = c.read_rows(old_path)
        old = {r['image_id']: int(r['prediction']) for r in old_rows if r.get('condition', 'P0_RAW') in ('P0_RAW', 'raw')}
        if set(old) == set(ids):
            agreement = []
            for row in catalog:
                new = c.read_rows(c.ROOT / row['file'])
                same = sum(int(r['label']) == old[r['image_id']] for r in new)
                agreement.append({'tag': row['tag'], 'agreement': same / 1000, 'disagreements': 1000 - same})
            c.save(c.STATE / 'delivery/FS_agreement_descriptive_only.json', {'states': agreement,
                    'not_used_for_selection': True, 'does_not_establish_orthogonality_or_accuracy': True})
    return catalog


def report(frozen, catalog):
    history = c.load(c.RUN / 'history.json')
    lines = ['# V25单主干RGB/残差组合：训练与交付完成', '',
             '训练fit6800，7000更新；未做全量重训、消融、EMA/SWA或比赛自动上传。新外部分数仍未知。', '',
             '选点来自全部40个block；原图BCE/BA、压力BA及固定终点均有覆盖。部署比较包含原始/CMA BN与单视图/D4，未默认末块或校准状态。', '',
             '| 顺序 | 状态 | select RAW BA | select压力BA | cal RAW BA | cal压力BA |',
             '|---|---|---:|---:|---:|---:|']
    for i, item in enumerate(frozen['finalists']):
        lines.append(f"| {i+1} | {item['tag']} | {item['summary']['raw']['BA']*100:.2f}% | {item['summary']['pressure']['BA']*100:.2f}% | {item['cal600']['raw']['BA']*100:.2f}% | {item['cal600']['pressure']['BA']*100:.2f}% |")
    lines += ['', 'cal600是历史上已探索的延后复核角色，并参与本轮提交顺序，不能称独立外部测试。', '',
              '## 建议提交文件', '']
    for item in sorted([s for s in catalog if s['priority'] is not None], key=lambda s: s['priority']):
        lines.append(f"{item['priority']}. `{item['file']}`；SHA256 `{item['sha256']}`。")
    lines += ['', '其余文件为同父检查点的BN/TTA存档，不要求耗尽提交额度。固定0.5阈值，测试数量/一致率不用于选择。', '',
              '## 资源与证据', '',
              f"- 正式训练更新：{history[-1]['global_step']}；曝光：{history[-1]['global_step']*32}。",
              f"- 训练用时累计：{sum(r['training_seconds'] for r in history):.1f}秒；全程开发评价：{sum(r['evaluation_seconds'] for r in history):.1f}秒。",
              '- `selection/all_blocks.csv`：全程指标与候选角色。',
              '- `selection/deployment_state_metrics.csv`：候选部署状态完整表。',
              '- `calibration/receipt.json`：参数不变、输入清单和派生状态摘要。',
              '- `decisions/final_before_test.json`：测试推理前冻结。',
              '- `delivery/submission_catalog.json`：官方格式与文件哈希。',
              '- 新组合若提分，尚不能归因于某个单独设计。']
    (c.STATE / '完成报告.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def finish():
    c.verify_contract()
    c.require((c.RUN / 'training_complete.json').exists(), 'training incomplete')
    if (c.STATE / 'completion.json').exists():
        c.require(c.load(c.STATE / 'completion.json')['complete'], 'invalid completion')
        return
    c.setup(17)
    blocks = candidate_blocks()
    derive_BN(blocks)
    states = review_states(blocks)
    selected = finalists(states)
    frozen = delayed_review(selected)
    catalog = export_all(frozen)
    c.verify_contract()
    report(frozen, catalog)
    c.save(c.STATE / 'completion.json', {'complete': True, 'time': c.now(), 'formal_training_runs': 1,
               'fit_images': 6800, 'full_refit': False, 'updates': 7000, 'blocks': 40,
               'candidate_blocks': blocks, 'deployment_states_reviewed': len(states),
               'selected_states': [s['tag'] for s in frozen['finalists']],
               'submissions_exported': len(catalog), 'submissions_uploaded': 0,
               'ordinary_weights_only': True, 'test_statistics_not_used_for_selection': True,
               'contract_sha256': c.sha(c.STATE / 'contract.json')})
    c.status('complete', selected=[s['tag'] for s in frozen['finalists']], exports=len(catalog))

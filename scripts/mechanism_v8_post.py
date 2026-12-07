from collections import Counter
import gc
import json
from types import SimpleNamespace

import numpy as np
import torch

import mechanism_v8 as experiment


ROOT, STATE, RUNS = experiment.ROOT, experiment.STATE, experiment.RUNS
bridge, shared = experiment.bridge, experiment.shared
require, table, save_json, read_csv = experiment.require, experiment.table, experiment.save_json, experiment.read_csv


def candidates(variant):
    records = bridge.read_metrics(RUNS[variant] / 'metrics.jsonl')
    require(len(records) == 40, 'V8 candidate trajectory is incomplete')
    roles = [('raw_native_BCE_best', 'raw', min(records, key=lambda row: (row['weights']['raw']['dev']['bce'], row['epoch']))),
             ('EMA_native_BCE_best', 'ema', min(records[5:], key=lambda row: (row['weights']['ema']['dev']['bce'], row['epoch']))),
             ('earlier_available_5_20_raw', 'raw', min(records[4:20], key=lambda row: (row['weights']['raw']['dev']['bce'], row['epoch']))),
             ('EMA_processing_tradeoff', 'ema', min([row for row in records[5:] if row['weights']['ema']['boundary_bce'] is not None],
                  key=lambda row: (row['weights']['ema']['boundary_bce'], row['weights']['ema']['dev']['bce'], row['epoch'])))]
    grouped = {}
    for role, kind, record in roles:
        key = kind, record['epoch']
        if key not in grouped:
            grouped[key] = {'variant': variant, 'kind': kind, 'epoch': record['epoch'], 'roles': [],
                            'development': record['weights'][kind],
                            'checkpoint': str((RUNS[variant] / f'checkpoints/{kind}/epoch{record["epoch"]:03d}.pt').relative_to(ROOT))}
        grouped[key]['roles'].append(role)
    result = {'threshold': 0.5, 'test_statistics_used_for_selection': False, 'competition_feedback_used': False,
              'candidates': list(grouped.values()), 'fixed_matched_blocks': [10, 20, 34, 40]}
    path = STATE / f'delivery/{variant}/selection_freeze.json'
    require(not path.exists() or bridge.load_json(path) == result, 'V8 preliminary freeze changed')
    save_json(path, result)
    return result['candidates']


def verify_coverage(variant):
    manifest = {row['image_id']: row for row in read_csv(experiment.MANIFEST)}
    originals, roles = Counter(), Counter()
    for block in range(1, 41):
        rows = read_csv(RUNS[variant] / f'exposure/epoch{block:03d}.csv')
        require(len(rows) == 5600, 'V8 exposure block count differs')
        for row in rows:
            metadata = manifest[row['image_id']]
            require(metadata['split'] == 'train' and int(metadata['label']) == int(row['label']), 'V8 training role/label mismatch')
            originals[row['image_id']] += 1
            roles[metadata['original_split']] += 1
    added = {identity for identity, row in manifest.items() if row['original_split'] == 'audit'}
    require(len(originals) == 6800 and sum(originals.values()) == 224000 and added.issubset(originals), 'V8 training coverage differs')
    receipt = {'passed': True, 'variant': variant, 'unique_originals_trained': len(originals),
               'new_audit_originals_trained': len(added), 'total_original_exposures': sum(originals.values()),
               'original_roles_exposure': dict(roles), 'minimum_per_image_exposure': min(originals.values()),
               'maximum_per_image_exposure': max(originals.values()), 'development_test_images_trained': 0}
    save_json(STATE / f'actual_coverage_{variant}.json', receipt)


def replay(variant, kind, block, full=False):
    source = RUNS[variant] / f'checkpoints/{kind}/epoch{block:03d}.pt'
    saved = torch.load(source, map_location='cpu', weights_only=False)
    model = experiment.model_for(variant).cuda().eval()
    model.load_state_dict(saved['model'])
    development, panel = bridge.panels()
    test_rows = read_csv(bridge.current.STATE / 'test_manifest.csv')
    selected_dev = development if full else development[:8]
    selected_test = test_rows if full else test_rows[:8]
    dev_loader = experiment.loader(shared.LabeledEvaluation([(row, 'raw') for row in selected_dev]), batch_size=8)
    test_loader = experiment.loader(bridge.full.FullTest(selected_test), batch_size=8)
    results = {}
    for role, batches in [('dev', dev_loader), ('test', test_loader)]:
        expected = {row['image_id']: row for row in shared.numeric(read_csv(RUNS[variant] / f'{role}/{kind}/epoch{block:03d}.csv'))}
        observed = experiment.predict(model, batches, 4)
        maximum = max(abs(row['logit'] - expected[row['image_id']]['logit']) for row in observed)
        require(maximum <= 1e-4, 'V8 independent FP32 replay differs')
        require(all(row['prediction'] == expected[row['image_id']]['prediction'] for row in observed), 'V8 replay decisions differ')
        results[f'{role}_replay_max_difference'] = maximum
        results[f'{role}_replayed_images'] = len(observed)
    del saved, dev_loader, test_loader
    return model, results


def finalize(variant):
    completed = STATE / f'delivery/{variant}/verification.json'
    if completed.exists():
        return
    require(bridge.load_json(RUNS[variant] / 'result.json')['global_step'] == 7000, 'V8 training is incomplete')
    selected = candidates(variant)
    development, panel = bridge.panels()
    template = read_csv(experiment.runtime.DATA / 'sample_submission.csv')
    conditions = ('raw', 'JPEG75', 'JPEG85', 'resize_half_restore', shared.BOUNDARIES[1],
                  'JPEG70', 'JPEG80', 'resize0625_JPEG80_restore', 'JPEG80_resize0625_restore')
    diagnostic_loader = experiment.loader(shared.LabeledEvaluation([(row, condition) for condition in conditions for row in panel]))
    receipts = []
    for candidate in selected:
        kind, block = candidate['kind'], candidate['epoch']
        experiment.status('finalizing', variant=variant, kind=kind, evaluation_block=block, global_step=7000)
        model, replayed = replay(variant, kind, block, full=True)
        diagnostics = experiment.predict(model, diagnostic_loader)
        folder = STATE / f'delivery/{variant}/{kind}_block{block:03d}'
        table(folder / 'development_diagnostics.csv', diagnostics)
        tests = shared.numeric(read_csv(RUNS[variant] / f'test/{kind}/epoch{block:03d}.csv'))
        native = shared.numeric(read_csv(RUNS[variant] / f'dev/{kind}/epoch{block:03d}.csv'))
        shared.check_test(tests, template)
        submission = folder / f'submission_V8_{variant}_{kind}_block{block:03d}_s17.csv'
        table(submission, [{'image_id': row['image_id'], 'label': row['prediction']} for row in tests])
        metrics = {condition: shared.independent_metrics([row for row in diagnostics if row['condition'] == condition]) for condition in conditions}
        receipt = {**candidate, **replayed, 'passed': True,
                   'checkpoint_sha256': experiment.runtime.file_sha256(ROOT / candidate['checkpoint']),
                   'submission': str(submission.relative_to(ROOT)), 'submission_sha256': experiment.runtime.file_sha256(submission),
                   'independently_recomputed_dev': shared.independent_metrics(native), 'processing_conditions': metrics,
                   'predicted_AI': sum(row['prediction'] for row in tests), 'predicted_real': 1000 - sum(row['prediction'] for row in tests),
                   'competition_accuracy': None}
        save_json(folder / 'verification.json', receipt)
        receipts.append(receipt)
        del model
        torch.cuda.empty_cache()
    last = torch.load(RUNS[variant] / 'last.pt', map_location='cpu', weights_only=False)
    for kind in ('raw', 'ema'):
        saved = torch.load(RUNS[variant] / f'checkpoints/{kind}/epoch040.pt', map_location='cpu', weights_only=False)
        require(bridge.digest(saved['model']) == bridge.digest(last['evaluation_states'][kind]), 'V8 final evaluation state differs from recovery point')
        model, replayed = replay(variant, kind, 40)
        del model, saved
    del last, diagnostic_loader
    save_json(completed, {'passed': True, 'candidates': receipts, 'final_raw_EMA_replayed': True, 'automatic_upload': False})
    import methods_v5_verify_saved as verification
    verification.runtime = SimpleNamespace(ROOT=ROOT, STATE=STATE, RUNS=RUNS, bridge=bridge, require=require,
        read_csv=read_csv, shared=shared, file_sha256=experiment.runtime.file_sha256, table=table, save_json=save_json,
        DATA=experiment.runtime.DATA)
    verification.verify(variant)
    verify_coverage(variant)
    if variant == 'FRB68':
        checks = []
        for block in range(1, 41):
            for kind in ('raw_originalBN', 'ema_originalBN'):
                source = RUNS[variant] / f'checkpoints/{kind}/epoch{block:03d}.pt'
                receipt = bridge.load_json(RUNS[variant] / f'verification/{kind}/epoch{block:03d}.json')
                require(experiment.runtime.file_sha256(source) == receipt['checkpoint_sha256'], 'Original BN snapshot changed')
                saved = torch.load(source, map_location='cpu', weights_only=False)
                require(bridge.digest(saved['model']) == receipt['model_state_sha256'], 'Original BN state digest changed')
                tests = shared.numeric(read_csv(RUNS[variant] / f'test/{kind}/epoch{block:03d}.csv'))
                shared.check_test(tests, template)
                require(experiment.runtime.file_sha256(RUNS[variant] / f'test/{kind}/epoch{block:03d}.csv') == receipt['test_predictions_sha256'], 'Original BN predictions changed')
                native = shared.numeric(read_csv(RUNS[variant] / f'dev/{kind}/epoch{block:03d}.csv'))
                record = bridge.read_metrics(RUNS[variant] / 'metrics.jsonl')[block - 1]
                require(all(abs(value - record['weights'][kind]['dev'][name]) <= 1e-10 for name, value in shared.independent_metrics(native).items()), 'Original BN development metrics changed')
                checks.append({'kind': kind, 'block': block, 'passed': True})
                del saved
        save_json(STATE / 'independent/FRB68/original_BN_verification.json', {'passed': True, 'states_checked': len(checks)})
    gc.collect()
    torch.cuda.empty_cache()
    report()
    experiment.event('delivery_completed', variant=variant, candidate_count=len(receipts))


def report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plotting
    output = STATE / 'figures'
    output.mkdir(parents=True, exist_ok=True)
    combined, summaries = [], []
    for variant in experiment.VARIANTS:
        if not (RUNS[variant] / 'metrics.jsonl').exists():
            continue
        records = bridge.read_metrics(RUNS[variant] / 'metrics.jsonl')
        rows = read_csv(RUNS[variant] / 'test_epoch_distribution.csv')
        combined.extend(rows)
        updates = [row['global_step'] / 1000 for row in records]
        with plotting.rc_context({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42}):
            figure, axes = plotting.subplots(2, 2, figsize=(10, 7), layout='constrained')
            axes[0, 0].plot(updates, [row['train_bce'] for row in records], label='Train, augmented', color='#888888')
            kinds = ('raw', 'ema', 'raw_originalBN', 'ema_originalBN') if variant == 'FRB68' else ('raw', 'ema')
            for kind, color, style in zip(kinds, ('#0072B2', '#D55E00', '#009E73', '#CC79A7'), ('-', '--', ':', '-.')):
                selected = [row for row in rows if row['kind'] == kind]
                for axis, field in [(axes[0, 0], 'dev_bce'), (axes[0, 1], 'dev_accuracy'),
                                     (axes[1, 0], 'predicted_AI'), (axes[1, 1], 'adjacent_flips')]:
                    axis.plot(updates, [float(row[field]) if row.get(field) not in ('', None) else np.nan for row in selected],
                              color=color, linestyle=style, label=kind)
            for axis, title, ylabel in [(axes[0, 0], 'Training and development loss', 'BCE'),
                                        (axes[0, 1], 'Development accuracy', 'Accuracy'),
                                        (axes[1, 0], 'Test predicted AI count', 'Images out of1000'),
                                        (axes[1, 1], 'Test adjacent-block decision changes', 'Images out of1000')]:
                axis.set(title=title, xlabel='Optimizer updates (thousands)', ylabel=ylabel)
                axis.grid(axis='y', alpha=0.15)
                axis.legend(fontsize=8)
            axes[1, 0].set_ylim(0, 1000)
            figure.suptitle(f'V8 {variant}: 6800fit; raw values; test labels unavailable')
            figure.savefig(output / f'{variant}_training_and_test.png', dpi=140)
            figure.savefig(output / f'{variant}_training_and_test.pdf')
            plotting.close(figure)
        receipt_path = STATE / f'delivery/{variant}/verification.json'
        if receipt_path.exists():
            for candidate in bridge.load_json(receipt_path)['candidates']:
                summaries.append({'variant': variant, 'kind': candidate['kind'], 'block': candidate['epoch'],
                                  **candidate['independently_recomputed_dev'], 'predicted_real': candidate['predicted_real'],
                                  'predicted_AI': candidate['predicted_AI'], 'checkpoint': candidate['checkpoint'],
                                  'checkpoint_sha256': candidate['checkpoint_sha256'], 'submission': candidate['submission'],
                                  'submission_sha256': candidate['submission_sha256']})
    if combined:
        table(STATE / 'test_distribution_all_models.csv', combined)
    if summaries:
        table(STATE / 'selected_candidates.csv', summaries)
    lines = ['# V8实验结果与候选', '', '每块175更新；6800训练／1200开发。比赛成绩未知，F0=0.776仍为已报告最好系统。', '',
             '| 模型 | 权重/块 | 开发Acc/BCE | 测试真实/AI | 文件 |', '|---|---|---|---|---|']
    for row in summaries:
        lines.append(f'| {row["variant"]} | {row["kind"]}/{row["block"]} | {row["accuracy"]:.2%}/{row["bce"]:.4f} | '
                     f'{row["predicted_real"]}/{row["predicted_AI"]} | [CSV]({(ROOT / row["submission"]).as_posix()}) |')
    lines += ['', '这里是开发规则的自动预选；最终主配对另存primary_pairs，所有原始选择均保留。',
              'FRB68主协议为fit-only重估BN；originalBN为未经重估的严格归一化对照。']
    (STATE / '结果与提交索引.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

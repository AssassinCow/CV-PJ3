from collections import Counter
import gc
import hashlib
import io
import json
import math
import time

import numpy as np
from PIL import Image, JpegImagePlugin
from scipy.stats import spearmanr
import torch

from domain_v15 import common as shared
from domain_v15.models import historical_asset, load_historical


CORE_ASSETS = ('B0', 'FR18', 'V14_H1_35', 'V14_P1_38', 'V14_C1_31', 'V13_S1_35')
OPTIONAL_ASSETS = ('F1', 'FRB26', 'W0_8', 'W0_25', 'V13_R2_39')


def membership(rows):
    return hashlib.sha256('|'.join(row['image_id'] for row in rows).encode()).hexdigest()[:20]


def raw_archive(name):
    if name in ('B0', 'FR18'):
        from evidence_v9_existing import location
        return location(name, 'dev')
    if name.startswith('V14_'):
        variant, block = name[4:].rsplit('_', 1)
        return shared.base.STATE / f'delivery/{variant}/raw_block{int(block):03d}/dev1200.csv'
    if name.startswith('V13_'):
        variant, block = name[4:].rsplit('_', 1)
        return shared.ROOT / f'runs/V13_{variant}_s17/dev/raw/epoch{int(block):03d}.csv'
    return None


def cached(name, members, condition, model=None):
    path = shared.STATE / 'reference' / name / membership(members) / (condition + '.csv')
    if path.exists():
        receipt = shared.load(path.with_suffix('.json'))
        shared.require(receipt['prediction_sha256'] == shared.digest(path), 'Reference cache changed')
        return shared.numeric(shared.read_rows(path))
    archive = raw_archive(name) if condition == 'A_raw' else None
    reused = False
    if archive is not None and archive.exists():
        known = {row['image_id']: row for row in shared.numeric(shared.read_rows(archive))}
        if all(row['image_id'] in known for row in members):
            values = [{**known[row['image_id']], 'condition': condition} for row in members]
            reused = True
    if not reused:
        owned = model is None
        if owned:
            model, unused = load_historical(name)
        shared.status('stage_A_inference', asset=name, condition=condition, images=len(members))
        values = shared.predict(model, shared.loader(shared.EvaluationImages(members, condition)),
                                {'asset': name, 'condition': condition, 'stage': 'A'})
        if owned:
            del model
            gc.collect(); torch.cuda.empty_cache()
    shared.require([row['image_id'] for row in values] == [row['image_id'] for row in members], 'Reference IDs/order mismatch')
    shared.require(all(row['label'] == int(member['label']) for row, member in zip(values, members)), 'Reference labels mismatch')
    shared.table(path, values)
    unused, checkpoint = historical_asset(name)
    shared.save(path.with_suffix('.json'), {'checkpoint': str(checkpoint.relative_to(shared.ROOT)),
                'checkpoint_sha256': shared.digest(checkpoint), 'prediction_sha256': shared.digest(path),
                'images': len(members), 'condition': condition, 'reused_raw_archive': reused,
                'stage_contract_sha256': shared.digest(shared.STATE / 'contracts/A.json')})
    return values


def audit_operators():
    pixels = (np.arange(512 * 512 * 3, dtype=np.uint32).reshape(512, 512, 3) % 256).astype(np.uint8)
    image = Image.fromarray(pixels)
    codecs = []
    for sampling in (0, 2):
        buffer = io.BytesIO()
        image.save(buffer, format='JPEG', quality=85, subsampling=sampling, optimize=False, progressive=False)
        buffer.seek(0)
        with Image.open(buffer) as encoded:
            observed = JpegImagePlugin.get_sampling(encoded)
            shared.require(observed == sampling, 'JPEG subsampling mismatch')
            codecs.append({'requested': sampling, 'observed': observed, 'tables': encoded.quantization})
    shared.require(codecs[0]['tables'] == codecs[1]['tables'], 'JPEG quantization tables differ')
    shapes = {condition: shared.process(image, condition).size for condition in shared.FACTORS + ('A_color_control',)}
    shared.require(all(shape == (512, 512) for shape in shapes.values()), 'Factor output geometry mismatch')
    control, clipped = shared.color_roundtrip(image)
    error = int(np.abs(np.asarray(control, dtype=np.int16) - pixels.astype(np.int16)).max())
    shared.require(error <= 1, 'Color roundtrip exceeds rounding tolerance')
    shared.save(shared.STATE / 'checks/operators.json', {'passed': True, 'JPEG': codecs, 'geometries': shapes,
                'RGB_resize_count_pre_mid': 2, 'color_roundtrip_max_uint8_error': error,
                'synthetic_color_control_clipped_fraction': clipped, 'chroma_operator_is_idealized': True,
                'Pillow': Image.__version__, 'test_used': False})


def paired_summary(before, after):
    shared.require([row['image_id'] for row in before] == [row['image_id'] for row in after], 'Paired IDs differ')
    shifts = [float(np.mean([right['logit'] - left['logit'] for left, right in zip(before, after) if left['label'] == label])) for label in (0, 1)]
    old = np.array([row['logit'] for row in before])
    new = np.array([row['logit'] for row in after])
    return {'mu_real': shifts[0], 'mu_AI': shifts[1], 'common_drift': (shifts[0] + shifts[1]) / 2,
            'class_mean_gap_change': shifts[1] - shifts[0], 'prediction_changes': int(((old >= 0) != (new >= 0)).sum()),
            'rank_spearman': float(spearmanr(old, new).statistic)}


def stage_a():
    folder = shared.STATE / 'stage_A'
    if (folder / 'result.json').exists():
        shared.verify_stage('A')
        return
    shared.prepare_roles()
    shared.source_snapshot('A', ['__init__.py', 'common.py', 'models.py', 'diagnostics.py', 'entry.py'])
    shared.setup()
    audit_operators()
    started = time.monotonic()
    panel = shared.role('select_panel256')
    results, groups, missing = [], [], []
    for name in CORE_ASSETS + ('V14_T_P1_35', 'V14_T_P1_40', 'V14_T_C1_35', 'V14_T_C1_40') + OPTIONAL_ASSETS:
        members = shared.role('target_panel256') if name.startswith('V14_T_') else panel
        conditions = shared.FACTORS + ('A_color_control',) if name in CORE_ASSETS else ('A_raw', 'A_pre420', 'A_mid420')
        unused, checkpoint = historical_asset(name)
        if not checkpoint.exists():
            shared.require(name in OPTIONAL_ASSETS, 'Core historical checkpoint unavailable: ' + name)
            missing.append({'asset': name, 'reason': 'Retained checkpoint unavailable', 'checkpoint': str(checkpoint)})
            continue
        model, checkpoint = load_historical(name)
        before_hash = shared.base.bridge.legacy.state_hash(model)
        reference = cached(name, members, 'A_raw', model)
        if name in CORE_ASSETS:
            repeated = shared.predict(model, shared.loader(shared.EvaluationImages(members[:8], 'A_raw')))
            maximum = max(abs(left['logit'] - right['logit']) for left, right in zip(reference[:8], repeated))
            shared.require(maximum < 2e-5, 'Historical model replay mismatch: ' + name)
        for condition in conditions:
            values = cached(name, members, condition, model)
            results.append({'asset': name, 'role': 'target_panel256' if name.startswith('V14_T_') else 'select_panel256',
                            'condition': condition, **shared.metrics(values), **paired_summary(reference, values)})
            for row in shared.group_metrics(values):
                groups.append({'asset': name, 'condition': condition, **row})
            shared.table(folder / 'summary.csv', results)
            shared.table(folder / 'groups.csv', groups)
        shared.require(before_hash == shared.base.bridge.legacy.state_hash(model), 'Historical inference modified state')
        shared.event('stage_A_asset_complete', asset=name, conditions=len(conditions), checkpoint_sha256=shared.digest(checkpoint))
        del model
        gc.collect(); torch.cuda.empty_cache()
    comparisons = []
    for name in ('B0', 'V14_P1_38'):
        for first, second in [('A_J444', 'A_J420'), ('A_pre444', 'A_pre420'), ('A_mid444', 'A_mid420')]:
            left = next(row for row in results if row['asset'] == name and row['condition'] == first)
            right = next(row for row in results if row['asset'] == name and row['condition'] == second)
            comparisons.append({'asset': name, 'comparison': second + '_vs_' + first, 'AUC_420_minus_444': right['auc'] - left['auc']})
    start_b3 = any(row['AUC_420_minus_444'] <= -.05 for row in comparisons)
    shared.freeze(shared.STATE / 'decisions/B3_start.json', {'start': start_b3, 'comparisons': comparisons,
                  'test_or_target_used': False, 'criterion': 'At_least5pp_AUC_loss_420_vs444_on_B0_or_P1_select_panel'})
    shared.save(folder / 'result.json', {'completed': True, 'at': shared.timestamp(), 'seconds': time.monotonic() - started,
                'new_training_updates': 0, 'test_images_inferred': 0, 'summary_rows': len(results), 'missing_optional_assets': missing})
    lines = ['# V15阶段A：同图处理机制审查', '', '全部为历史开发/代理留出，不估计比赛分数。', '',
             '|模型|条件|BA|AUC|真实召回|AI召回|共同漂移|', '|---|---|---:|---:|---:|---:|---:|']
    lines += [f"|{row['asset']}|{row['condition']}|{row['balanced_accuracy']:.2%}|{row['auc']:.4f}|{row['real_recall']:.2%}|{row['AI_recall']:.2%}|{row['common_drift']:.3f}|" for row in results]
    lines += ['', 'B3色度训练对照条件：' + str(start_b3), '', '未因排行榜已知成绩调整面板强度；编码/算子检查见checks/operators.json。']
    write_text = shared.write_text
    write_text(folder / '结果.md', '\n'.join(lines) + '\n')
    shared.status('stage_A_complete', B3_eligible=start_b3, summary_rows=len(results))
    shared.event('stage_complete', stage='A', seconds=time.monotonic() - started, B3_eligible=start_b3)

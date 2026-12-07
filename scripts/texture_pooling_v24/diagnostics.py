import hashlib

import numpy as np
import torch

from texture_pooling_v24 import common as shared
from texture_pooling_v24.data import CachedImages, prepare_roles
from texture_pooling_v24.models import masks


def jaccard(first, second):
    return len(set(first) & set(second)) / len(set(first) | set(second))


def run():
    destination = shared.STATE / 'checks/texture_diagnostics.json'
    if destination.exists():
        shared.require(shared.load(destination)['passed'], 'Frozen texture diagnostic failed; no automatic retuning')
        return shared.load(destination)
    prepare_roles()
    shared.freeze_sources(shared.STATE / 'contracts/diagnostics.json', 'before_texture_diagnostics')
    options = shared.load(shared.QUEUE)['diagnostics']
    members = shared.role('select600')
    measurements, base_masks = [], {}
    with shared.preserve_rng(), torch.inference_mode():
        for condition in options['conditions']:
            dataset = CachedImages('select600', condition)
            for start in range(0, 600, 8):
                items = [dataset[index] for index in range(start, min(start + 8, 600))]
                raw = torch.stack([item['images'] for item in items]).cuda()
                selected = masks(raw)
                scores = selected['scores'].cpu().numpy()
                for offset, item in enumerate(items):
                    rich = selected['rich'][offset].cpu().tolist()
                    poor = selected['poor'][offset].cpu().tolist()
                    random_a = selected['random_A'][offset].cpu().tolist()
                    random_b = selected['random_B'][offset].cpu().tolist()
                    shared.require(len(set(rich)) == len(set(poor)) == 1024 and not set(rich) & set(poor),
                                   'Invalid texture groups')
                    shared.require(set(random_a + random_b) == set(rich + poor)
                                   and len(set(random_a)) == len(set(random_b)) == 1024 and not set(random_a) & set(random_b),
                                   'Random control support mismatch')
                    shared.require(np.isfinite(scores[offset]).all(), 'Texture scores nonfinite')
                    ordered = np.sort(scores[offset])
                    tie = max(float(np.mean(scores[offset] == ordered[1023])), float(np.mean(scores[offset] == ordered[3072])))
                    gap = float(scores[offset][rich].mean() - scores[offset][poor].mean())
                    if condition == 'P0_RAW':
                        base_masks[item['image_id']] = (rich, poor)
                    original_rich, original_poor = base_masks[item['image_id']]
                    source = members[start + offset]
                    measurements.append({'image_id': item['image_id'], 'label': item['label'],
                        'historical_size': source.get('historical_size', ''), 'condition': condition,
                        'rich_mean_score': float(scores[offset][rich].mean()), 'poor_mean_score': float(scores[offset][poor].mean()),
                        'texture_gap': gap, 'boundary_tie_fraction': tie, 'flat': bool(selected['flat'][offset]),
                        'rich_Jaccard_raw': jaccard(rich, original_rich), 'poor_Jaccard_raw': jaccard(poor, original_poor),
                        'support_SHA256': hashlib.sha256(np.array(sorted(rich + poor), dtype=np.int64).tobytes()).hexdigest()})
                if start % 160 == 0:
                    shared.status('texture_diagnostics', condition=condition, images=start, total=600)
    shared.table(shared.STATE / 'diagnostics/texture_per_image.csv', measurements)
    summaries = []
    raw = [value for value in measurements if value['condition'] == 'P0_RAW']
    group_fractions = {}
    groups = [('Real', [value for value in raw if value['label'] == 0]),
              ('AI', [value for value in raw if value['label'] == 1])]
    groups += [(f'AI_{edge}', [value for value in raw if value['label'] == 1 and value['historical_size'] == f'{edge}x{edge}'])
               for edge in (128, 256, 512, 1024)]
    for identity, selected in groups:
        shared.require(selected, 'Missing raw texture group')
        fraction = float(np.mean([value['texture_gap'] > options['raw_texture_gap_minimum'] for value in selected]))
        group_fractions[identity] = {'images': len(selected), 'fraction_with_texture_gap': fraction}
    for condition in options['conditions']:
        selected = [value for value in measurements if value['condition'] == condition]
        summaries.append({'condition': condition, 'images': len(selected),
                          'median_gap': float(np.median([value['texture_gap'] for value in selected])),
                          'median_boundary_tie_fraction': float(np.median([value['boundary_tie_fraction'] for value in selected])),
                          'median_rich_Jaccard_raw': float(np.median([value['rich_Jaccard_raw'] for value in selected])),
                          'median_poor_Jaccard_raw': float(np.median([value['poor_Jaccard_raw'] for value in selected]))})
    raw_summary = next(value for value in summaries if value['condition'] == 'P0_RAW')
    gates = {'groups_have_texture_contrast': all(value['fraction_with_texture_gap'] >= .9 for value in group_fractions.values()),
             'boundary_ties': raw_summary['median_boundary_tie_fraction'] <= options['maximum_median_boundary_tie_fraction']}
    for condition, threshold in options['minimum_median_Jaccard'].items():
        summary = next(value for value in summaries if value['condition'] == condition)
        gates[condition] = min(summary['median_rich_Jaccard_raw'], summary['median_poor_Jaccard_raw']) >= threshold
    report = {'passed': all(gates.values()), 'at': shared.timestamp(), 'gates': gates, 'groups': group_fractions,
              'conditions': summaries, 'same_support_disjoint_checked_images': 2400,
              'model_training_updates': 0, 'test_images_used': 0, 'cal_images_used': 0,
              'score_predicts_external_accuracy': False, 'mathematical_RF_RGB': 127}
    shared.freeze(destination, report)
    shared.event('texture_diagnostics_complete', passed=report['passed'], gates=gates)
    return report

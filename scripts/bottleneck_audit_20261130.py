from collections import Counter, defaultdict
import gc
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
import torch

import exploration_v11 as active
from evidence_v9_common import digest, load, read_rows, require, save, table
from exploration_v11_models import model_for


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/bottleneck_audit_20261130'


def metrics(rows, field='total_logit'):
    labels = np.array([int(row['label']) for row in rows])
    require(len(rows) > 0 and set(labels) <= {0, 1}, 'Metrics require labeled development samples')
    logits = np.array([float(row[field]) for row in rows])
    predictions = logits >= 0
    result = {'images': len(rows), 'accuracy': float(np.mean(predictions == labels)),
              'bce': float(np.mean(np.logaddexp(0, logits) - labels * logits)),
              'auc': float(roc_auc_score(labels, logits)) if len(set(labels)) == 2 else None}
    for label, name in ((0, 'real_recall'), (1, 'AI_recall')):
        mask = labels == label
        result[name] = float(np.mean(predictions[mask] == labels[mask])) if mask.any() else None
    return result


def lineage_audit():
    old = {row['image_id']: row for row in read_rows(ROOT / 'splits/manifest.csv')}
    current = read_rows(active.common.MANIFEST)
    matches = {row['image_id']: row for row in read_rows(ROOT / 'research/competition_update_20261125/training_content_identity.csv') if row['old_image_id']}
    mapping = {}
    counts = Counter()
    for row in current:
        match = matches.get(row['image_id'])
        previous = old.get(match['old_image_id']) if match else None
        if previous:
            require(row['label'] == previous['label'], 'Historical training label mismatch')
            width, height = int(previous['width']), int(previous['height'])
            group = f'{width}x{height}'
            mapping[row['image_id']] = {'historical_size': group, 'old_image_id': previous['image_id'],
                                        'historical_width': width, 'historical_height': height}
        else:
            group = 'unmatched'
        counts[(row['split'], row['label'], group)] += 1
    table(STATE / 'historical_size_membership.csv', [{'split': split, 'label': label, 'historical_size': group, 'images': count}
          for (split, label, group), count in sorted(counts.items())])
    recalls = []
    selected = {'B0_raw40': 'runs/P68_B0_s17/dev/raw/epoch040.csv',
                'P1_raw34': 'runs/V11_P1_s17/dev/raw/epoch034.csv',
                'P2_raw34': 'runs/V11_P2_s17/dev/raw/epoch034.csv',
                'P3_raw34': 'runs/V11_P3_s17/dev/raw/epoch034.csv',
                'FR18': 'runs/AM1R1_FR_ferretnet_S_median3_native512_J0_s17/dev/epoch018.csv'}
    for model, relative in selected.items():
        groups = defaultdict(list)
        for row in read_rows(ROOT / relative):
            group = mapping.get(row['image_id'], {}).get('historical_size', 'unmatched')
            if row['label'] == '1':
                groups[group].append({**row, 'total_logit': row['logit']})
        for group, rows in groups.items():
            result = metrics(rows)
            recalls.append({'model': model, 'historical_AI_size': group, 'images': len(rows),
                            'AI_errors': sum(int(row['prediction']) != int(row['label']) for row in rows),
                            'AI_recall': result['AI_recall'], 'BCE': result['bce'],
                            'group_is_known_generator': False})
    table(STATE / 'historical_AI_group_recalls.csv', recalls)
    test = []
    for row in read_rows(ROOT / 'research/competition_update_20261125/test_content_lineage.csv'):
        path = ROOT / 'data/dataset/test' / row['old_image_id']
        if not path.exists():
            continue
        with Image.open(path) as image:
            width, height = image.size
        test.append({'image_id': row['new_image_id'], 'old_image_id': row['old_image_id'],
                     'historical_width': width, 'historical_height': height,
                     'historical_actual_format': row['old_actual_format'], 'labels_accessed': False})
    table(STATE / 'historical_test_geometry.csv', test)
    save(STATE / 'lineage_summary.json', {'matched_training_originals': len(mapping),
         'training_originals': len(current), 'current_images_are_RGB512_PNG': True,
         'historical_test_header_records': len(test), 'historical_test_non_square': sum(row['historical_width'] != row['historical_height'] for row in test),
         'historical_test_original_sizes_in_training_AI_four_sizes': sum(row['historical_width'] == row['historical_height'] and row['historical_width'] in (128, 256, 512, 1024) for row in test),
         'historical_metadata_is_not_current_file_format': True, 'generator_labels_established': False,
         'thumbnail_correspondence_is_not_full_pixel_identity': True, 'test_labels_accessed': False})
    return mapping


def decompose(variant, mapping):
    folder = STATE / 'components' / variant
    if (folder / 'verification.json').exists():
        return load(folder / 'verification.json')
    target = active.common.RUNS[variant]
    checkpoint = target / 'checkpoints/raw/epoch034.pt'
    receipt = load(target / 'verification/raw/epoch034.json')
    require(digest(checkpoint) == receipt['checkpoint_sha256'], 'Frozen checkpoint hash changed')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model = model_for(variant).cuda().eval().requires_grad_(False)
    model.load_state_dict(saved['model'], strict=True)
    model.capture = True
    initial_hash = active.bridge.legacy.state_hash(model)
    records, summaries, checks = {}, [], []
    query_norms = model.evidence.queries.norm(dim=-1).cpu().tolist() if hasattr(model.evidence, 'queries') else None
    development = active.common.roles()[1]
    tests = read_rows(active.bridge.current.STATE / 'test_manifest.csv')
    for role, members in (('dev', development), ('test', tests)):
        dataset = active.engine.EvaluationImages([(row, 'raw') for row in members]) if role == 'dev' else active.parent.experiment.TestImages(members)
        batches = active.shared.loader(dataset, batch_size=8)
        expected = {row['image_id']: row for row in read_rows(target / f'{role}/raw/epoch034.csv')}
        rows = []
        with active.bridge.inference_settings(), torch.inference_mode():
            for batch in batches:
                images = batch['images'].cuda(non_blocking=True)
                model.context(batch['image_ids'])
                total = active.forward(model, images).float().cpu().numpy()
                base = model.last_components['base'].flatten().numpy()
                correction = model.last_components['correction'].flatten().numpy()
                attention = model.evidence.last_attention
                for index, identity in enumerate(batch['image_ids']):
                    require((int(batch['labels'][index]) == -1) == (role == 'test'), 'Role/label mismatch')
                    row = {'variant': variant, 'role': role, 'image_id': identity, 'label': int(batch['labels'][index]),
                           'base_logit': float(base[index]), 'correction_logit': float(correction[index]), 'total_logit': float(total[index]),
                           'base_prediction': int(base[index] >= 0), 'prediction': int(total[index] >= 0)}
                    if attention is not None:
                        weights = attention[index]
                        row['attention_entropy'] = float(-(weights * weights.clamp_min(1e-12).log()).sum(-1).mean())
                        row['top26_mass'] = float(weights.topk(26, -1).values.sum(-1).mean())
                    if role == 'dev':
                        row.update(mapping.get(identity, {}))
                    rows.append(row)
        maximum = max(abs(row['total_logit'] - float(expected[row['image_id']]['logit'])) for row in rows)
        require(maximum <= 1e-4 and all(row['prediction'] == int(expected[row['image_id']]['prediction']) for row in rows), 'Decomposition replay differs')
        require([row['image_id'] for row in rows] == [row['image_id'] for row in members], 'Decomposition order differs')
        table(folder / f'{role}_components.csv', rows)
        correction = np.array([row['correction_logit'] for row in rows])
        base = np.array([row['base_logit'] for row in rows])
        total = np.array([row['total_logit'] for row in rows])
        summary = {'variant': variant, 'role': role, 'images': len(rows),
                   'base_AI_predictions': int((base >= 0).sum()), 'total_AI_predictions': int((total >= 0).sum()),
                   'base_to_total_flips': int(np.sum((base >= 0) != (total >= 0))),
                   'real_to_AI': int(np.sum((base < 0) & (total >= 0))), 'AI_to_real': int(np.sum((base >= 0) & (total < 0))),
                   'mean_correction': float(correction.mean()), 'mean_abs_correction': float(np.abs(correction).mean()),
                   'correction_p05': float(np.quantile(correction, .05)), 'correction_p95': float(np.quantile(correction, .95)),
                   'base_total_logit_correlation': float(np.corrcoef(base, total)[0, 1]),
                   'query_norms': query_norms, 'base_branch_jointly_trained_not_original_B0': True}
        if role == 'dev':
            summary.update({f'base_{key}': value for key, value in metrics(rows, 'base_logit').items()})
            summary.update({f'total_{key}': value for key, value in metrics(rows).items()})
            summary['corrected_dev_errors'] = sum(row['base_prediction'] != row['label'] and row['prediction'] == row['label'] for row in rows)
            summary['introduced_dev_errors'] = sum(row['base_prediction'] == row['label'] and row['prediction'] != row['label'] for row in rows)
        summaries.append(summary)
        checks.append({'role': role, 'images': len(rows), 'maximum_replay_logit_error': maximum})
        del batches
        gc.collect()
    require(active.bridge.legacy.state_hash(model) == initial_hash, 'Read-only audit changed model state')
    table(folder / 'summary.csv', summaries)
    result = {'passed': True, 'variant': variant, 'checkpoint_sha256': digest(checkpoint), 'replay': checks,
              'weights_unchanged': True, 'optimizer_updates': 0, 'calibration_or_threshold_fit': False,
              'test_labels_available': False, 'submissions_generated': 0}
    save(folder / 'verification.json', result)
    del model, saved
    gc.collect()
    torch.cuda.empty_cache()
    print(f'{variant}: read-only components verified', flush=True)
    return result


def main():
    started = time.monotonic()
    mapping = lineage_audit()
    active.bridge.current.setup()
    results = [decompose(variant, mapping) for variant in ('P1', 'P2', 'P3')]
    summaries = []
    for variant in ('P1', 'P2', 'P3'):
        summaries.extend(read_rows(STATE / f'components/{variant}/summary.csv'))
    table(STATE / 'component_comparison.csv', summaries)
    save(STATE / 'verification.json', {'passed': True, 'detector_optimizer_updates': 0,
         'new_submission_files': 0, 'test_labels_accessed': False, 'old_weights_modified': False,
         'models': results, 'elapsed_seconds': time.monotonic() - started,
         'script_sha256': digest(__file__), 'limitations': ['Single seed, repeated development pool',
         'Base branch learned jointly; disabling correction does not reverse its effect on backbone training',
         'Historical image sizes are export proxies, not verified generator IDs',
         'Test decision counts and logit drift do not reveal correctness or AUC']})


if __name__ == '__main__':
    main()

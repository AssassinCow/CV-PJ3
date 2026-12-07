import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import training_pool_v7 as pool
import exploration_v6_followthrough as analysis
import audit_pool_coverage_v7 as coverage


ROOT = pool.ROOT
STATE = pool.STATE


def aligned_error_comparison(variant, reference_variant=None):
    rows = []
    for block in (10, 20, 34, 40):
        for kind in ('raw', 'ema'):
            candidate = pool.shared.numeric(pool.read_csv(pool.RUNS[variant] / f'dev/{kind}/epoch{block:03d}.csv'))
            reference_root = pool.shared.RUNS['E0'] if reference_variant is None else pool.RUNS[reference_variant]
            reference = pool.shared.numeric(pool.read_csv(reference_root / f'dev/{kind}/epoch{block:03d}.csv'))
            require_ids = [(row['image_id'], row['label']) for row in candidate] == [(row['image_id'], row['label']) for row in reference]
            pool.require(require_ids, 'Matched development identity mismatch')
            errors = {row['image_id'] for row in candidate if row['label'] != row['prediction']}
            reference_errors = {row['image_id'] for row in reference if row['label'] != row['prediction']}
            rows.append({'variant': variant, 'kind': kind, 'evaluation_block': block, 'global_step': block * 175,
                         'reference': '5600_E0' if reference_variant is None else f'6800_{reference_variant}',
                         **pool.shared.independent_metrics(candidate),
                         'reference_accuracy': pool.shared.independent_metrics(reference)['accuracy'],
                         'errors': len(errors), 'reference_errors': len(reference_errors),
                         'common_errors': len(errors & reference_errors),
                         'corrected_development_errors': len(reference_errors - errors),
                         'new_development_errors': len(errors - reference_errors)})
    pool.table(STATE / f'matched_comparison_{variant}.csv', rows)
    return rows


def verify_actual_coverage(variant):
    manifest = {row['image_id']: row for row in coverage.read_rows(pool.MANIFEST)}
    observed, original_roles = Counter(), Counter()
    blocks = sorted((pool.RUNS[variant] / 'exposure').glob('epoch*.csv'))
    for source in blocks:
        for row in coverage.read_rows(source):
            identity = row['image_id']
            pool.require(manifest[identity]['split'] == 'train', 'Development/test entered training')
            pool.require(int(row['label']) == int(manifest[identity]['label']), 'Training label mismatch')
            observed[identity] += 1
            original_roles[manifest[identity]['original_split']] += 1
    added = {identity for identity, row in manifest.items() if row['original_split'] == 'audit'}
    pool.require(len(blocks) == 40 and len(observed) == 6800 and sum(observed.values()) == 224000, 'Actual training coverage mismatch')
    pool.require(added.issubset(observed), 'Some newly included images not trained')
    result = {'passed': True, 'variant': variant, 'update_blocks': 40, 'optimizer_updates': 7000,
              'unique_originals_trained': len(observed), 'total_original_exposures': sum(observed.values()),
              'new_audit_originals_trained': len(added & set(observed)), 'expected_new_originals': 1200,
              'original_roles_exposure': dict(original_roles), 'minimum_per_image_exposure': min(observed.values()),
              'maximum_per_image_exposure': max(observed.values()), 'development_test_images_trained': 0}
    pool.save_json(STATE / f'actual_coverage_{variant}.json', result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variants', nargs='+', choices=pool.VARIANTS, default=['B0'])
    arguments = parser.parse_args()
    state = pool.bridge.load_json(STATE / 'status.json')
    pool.require(state['phase'] == 'requested_batch_completed', 'GPU training queue is not complete')
    completed = []
    for variant in arguments.variants:
        pool.require((STATE / f'independent/{variant}/verification.json').exists(), 'Independent state checks missing')
        actual = verify_actual_coverage(variant)
        aligned_error_comparison(variant, None if variant == 'B0' else 'B0')
        if variant.startswith('R'):
            analysis.STATE = STATE
            analysis.experiment = SimpleNamespace(STATE=STATE, RUNS=pool.RUNS, table=pool.table,
                                                 read_csv=pool.read_csv, save_json=pool.save_json,
                                                 model_for=pool.model_for, paired_tensor=pool.experiment.paired_tensor)
            analysis.runtime = pool.runtime
            analysis.heldout_responses(variant)
        completed.append({'variant': variant, 'actual_coverage_passed': actual['passed']})
    result = {'passed': True, 'completed': completed, 'source_sha256': pool.runtime.file_sha256(Path(__file__)),
              'new_training_updates': 0, 'new_test_images_used': 0, 'competition_accuracy': None}
    pool.save_json(STATE / 'followthrough_verification.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()

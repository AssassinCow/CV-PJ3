import argparse
from collections import Counter
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/training_pool_v7_20261128'


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', default='B0')
    arguments = parser.parse_args()
    manifest = {row['image_id']: row for row in read_rows(ROOT / 'splits/ai_detection_pool6800_20261128/manifest.csv')}
    folder = ROOT / f'runs/P68_{arguments.variant}_s17'
    seen, origins, cycles = Counter(), Counter(), {}
    files = sorted((folder / 'exposure').glob('epoch*.csv'))
    for path in files:
        rows = read_rows(path)
        if len(rows) != 5600:
            raise AssertionError('Completed update block does not contain 5600 original exposures')
        for row in rows:
            identity = row['image_id']
            metadata = manifest[identity]
            if metadata['split'] != 'train' or int(row['label']) != int(metadata['label']):
                raise AssertionError('Unexpected development/test ID or label in training')
            seen[identity] += 1
            origins[metadata['original_split']] += 1
            cycles.setdefault(int(row['data_epoch']), []).append(identity)
    cycle_rows = []
    for cycle, identities in sorted(cycles.items()):
        complete = len(identities) == 6816
        if complete and len(set(identities)) != 6800:
            raise AssertionError('A complete data cycle omitted training originals')
        cycle_rows.append({'data_epoch': cycle, 'exposures': len(identities), 'unique_images': len(set(identities)), 'complete': complete})
    added_ids = {identity for identity, row in manifest.items() if row['original_split'] == 'audit'}
    report = {'passed': True, 'variant': arguments.variant, 'completed_update_blocks': len(files),
              'completed_updates': len(files) * 175, 'original_exposures': sum(seen.values()),
              'unique_training_images_seen': len(seen), 'training_pool_size': 6800,
              'newly_added_audit_images_seen': len(set(seen) & added_ids), 'newly_added_audit_pool': 1200,
              'exposures_by_original_role': dict(origins), 'all_new_images_used': added_ids.issubset(seen),
              'development_images_in_training': 0, 'data_cycles': cycle_rows}
    if len(files) == 40 and (len(seen) != 6800 or sum(seen.values()) != 224000 or not added_ids.issubset(seen)):
        raise AssertionError('Final original coverage differs from the matched protocol')
    destination = STATE / f'coverage_{arguments.variant}.json'
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({name: value for name, value in report.items() if name != 'data_cycles'}, ensure_ascii=False))


if __name__ == '__main__':
    main()

import csv
import hashlib
import json
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/domain_v15_20261202'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    desired = {f'runs/P68_B0_s17/checkpoints/raw/epoch{block:03d}.pt' for block in range(31, 41)}
    desired.update(f'runs/MV5_W0_s17/checkpoints/raw/epoch{block:03d}.pt' for block in (8, 25))
    manifests = [ROOT / 'research/checkpoint_staging_20261129_1512/move_manifest.csv',
                 ROOT / 'research/checkpoint_staging_20261128_124026/move_manifest.csv']
    entries = {}
    for manifest in manifests:
        with manifest.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                identity = row['relative_source'].replace('\\', '/')
                if identity in desired:
                    entries[identity] = row
    results = []
    for identity in sorted(desired):
        target = ROOT / identity
        entry = entries.get(identity)
        if target.exists():
            if entry and digest(target) != entry['sha256']:
                raise ValueError('Existing historical asset hash differs: ' + identity)
            results.append({'file': identity, 'action': 'already_present', 'sha256': digest(target)})
            continue
        source = Path(entry['destination']) if entry else None
        if source is None or not source.exists():
            raise FileNotFoundError('Archived asset unavailable: ' + identity)
        if digest(source) != entry['sha256']:
            raise ValueError('Archived asset hash differs: ' + identity)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        if digest(target) != entry['sha256']:
            raise ValueError('Restored copy hash differs: ' + identity)
        results.append({'file': identity, 'source': str(source), 'action': 'copied_preserving_archive', 'sha256': digest(target)})
    output = STATE / 'historical_asset_restoration.json'
    output.write_text(json.dumps({'passed': True, 'ordinary_only': True, 'training_replayed': False,
                                 'archive_preserved': True, 'files': results}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'passed': True, 'copied': sum(row['action'] == 'copied_preserving_archive' for row in results),
                      'output': str(output)}, ensure_ascii=False))


if __name__ == '__main__':
    main()

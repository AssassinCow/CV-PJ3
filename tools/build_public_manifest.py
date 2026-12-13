import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.check_repository import check_public_asset, read_rows


def git_files(*flags):
    result = subprocess.run(['git', 'ls-files', '-z', *flags], cwd=ROOT, capture_output=True, check=True)
    return set(filter(None, result.stdout.decode('utf-8').split('\0')))


def main():
    parser = argparse.ArgumentParser(description='Hash tracked files and explicitly included publication assets.')
    parser.add_argument('--include', nargs='+', default=[], metavar='PATH',
                        help='Include these Git-visible, repo-relative paths before staging.')
    arguments = parser.parse_args()
    final = ROOT / 'configs/final'
    final.mkdir(parents=True, exist_ok=True)
    original = ROOT / 'runs/V16_F_S_s17/config.json'
    if original.exists():
        shutil.copy2(original, final / 'fs_s17.json')
    elif not (final / 'fs_s17.json').exists():
        raise RuntimeError('The final F_S configuration is missing')
    tracked = git_files('--cached') - git_files('--deleted')
    untracked = git_files('--others', '--exclude-standard')
    manifest_path = ROOT / 'results/public_manifest.csv'
    previous = {row['path'] for row in read_rows(manifest_path)} if manifest_path.exists() else set()
    requested = {Path(relative).as_posix() for relative in arguments.include}
    missing = requested - tracked - untracked
    if missing:
        parser.error('Cannot publish absent or Git-ignored paths: ' + ', '.join(sorted(missing)))
    files = tracked | requested | (previous & untracked)
    records = []
    for relative in sorted(files):
        if not relative or relative in ('results/public_manifest.csv', 'docs/CLEANUP_REPORT.md'):
            continue
        path = ROOT / relative
        if not path.is_file():
            raise RuntimeError('Publication candidate is missing: ' + relative)
        size = path.stat().st_size
        check_public_asset(relative, size)
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        records.append({'path': relative, 'bytes': size, 'sha256': digest})
    with manifest_path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=('path', 'bytes', 'sha256'))
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps({'files': len(records), 'mib': round(sum(record['bytes'] for record in records) / 2 ** 20, 2), 'largest': sorted(records, key=lambda item: item['bytes'], reverse=True)[:8]}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

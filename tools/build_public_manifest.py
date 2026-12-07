import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def main():
    final = ROOT / 'configs/final'
    final.mkdir(parents=True, exist_ok=True)
    original = ROOT / 'runs/V16_F_S_s17/config.json'
    if original.exists():
        shutil.copy2(original, final / 'fs_s17.json')
    elif not (final / 'fs_s17.json').exists():
        raise RuntimeError('The final F_S configuration is missing')
    files = subprocess.run(['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'], cwd=ROOT, capture_output=True, check=True).stdout.decode('utf-8').split('\0')
    records = []
    for relative in sorted(set(files)):
        if not relative or relative in ('results/public_manifest.csv', 'docs/CLEANUP_REPORT.md'):
            continue
        path = ROOT / relative
        if not path.is_file():
            raise RuntimeError('Publication candidate is missing: ' + relative)
        size = path.stat().st_size
        if size > 50 * 1024 ** 2 or path.suffix.lower() in ('.pt', '.pth', '.npy', '.npz', '.zip', '.jpg', '.jpeg', '.png'):
            raise RuntimeError('Binary or large asset entered Git candidates: ' + relative)
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        records.append({'path': relative, 'bytes': size, 'sha256': digest})
    with (ROOT / 'results/public_manifest.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=('path', 'bytes', 'sha256'))
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps({'files': len(records), 'mib': round(sum(record['bytes'] for record in records) / 2 ** 20, 2), 'largest': sorted(records, key=lambda item: item['bytes'], reverse=True)[:8]}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

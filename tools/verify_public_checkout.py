import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description='Validate a new isolated snapshot containing only publication files.')
    parser.add_argument('--snapshot-name', default='public_checkout_check')
    arguments = parser.parse_args()
    if Path(arguments.snapshot_name).name != arguments.snapshot_name or arguments.snapshot_name in ('.', '..'):
        parser.error('snapshot name must be one directory name')
    target = ROOT / '.maintenance' / arguments.snapshot_name
    if target.exists():
        raise FileExistsError('Refusing to overwrite an existing verification snapshot')
    with (ROOT / 'results/public_manifest.csv').open(encoding='utf-8-sig', newline='') as stream:
        records = list(csv.DictReader(stream))
    for relative in [record['path'] for record in records] + ['results/public_manifest.csv']:
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    completed = subprocess.run([sys.executable, 'tools/check_repository.py', '--public'], cwd=target, text=True, capture_output=True, check=True)
    evidence = {'passed': True, 'public_only': True, 'snapshot': str(target), 'result': json.loads(completed.stdout), 'training_or_external_data': False}
    (ROOT / '.maintenance/public_checkout_verification.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(evidence, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

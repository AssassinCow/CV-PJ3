import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def file_digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def resolve_source(relative):
    aliases = json.loads((ROOT / 'results/source_path_aliases.json').read_text(encoding='utf-8'))
    return ROOT / aliases.get(relative.replace('\\', '/'), relative.replace('\\', '/'))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def public_check():
    manifest = read_rows(ROOT / 'results/public_manifest.csv')
    for record in manifest:
        path = ROOT / record['path']
        require(path.is_file(), 'Missing public file: ' + record['path'])
        require(file_digest(path) == record['sha256'], 'Public file changed: ' + record['path'])
        require(path.stat().st_size < 50 * 1024 ** 2, 'Large file entered publication manifest')
        if path.suffix == '.py':
            ast.parse(path.read_text(encoding='utf-8-sig'), filename=record['path'])
    ledger = read_rows(ROOT / 'results/main_results.csv')
    reported = [row for row in ledger if row['model_scope'] == 'single' and row['reported_external_accuracy']]
    require(len(ledger) == 26 and len(reported) == 20, 'Result ledger scope changed')
    final = next(row for row in ledger if row['model_id'] == 'FS40')
    require(final['reported_external_accuracy'] == '0.773', 'Final score changed')
    require(final['deployment_parameter_elements'] == '126289', 'Parameter count changed')
    for relative in ('docs/ARCHIVE.md', 'docs/REPRODUCIBILITY.md', 'docs/RESULTS.md', 'docs/THIRD_PARTY.md', 'data/README.md', 'configs/final/fs_s17.json', '.github/workflows/validate.yml'):
        require((ROOT / relative).is_file(), 'Missing repository entry: ' + relative)
    return {'public_files': len(manifest), 'public_bytes': sum(int(record['bytes']) for record in manifest), 'reported_single_models': len(reported)}


def local_check():
    sources = read_rows(ROOT / 'results/source_manifest.csv')
    for record in sources:
        path = resolve_source(record['path'])
        require(path.is_file(), 'Missing local evidence: ' + record['path'])
        require(file_digest(path) == record['sha256'], 'Original evidence bytes changed: ' + record['path'])
    registry = json.loads((ROOT / 'checkpoints/registry.json').read_text(encoding='utf-8'))
    for record in registry['models']:
        path = ROOT / record['checkpoint'].replace('\\', '/')
        require(path.is_file(), 'Missing checkpoint: ' + record['model_id'])
        require(file_digest(path) == record['checkpoint_sha256'], 'Checkpoint hash changed: ' + record['model_id'])
    return {'original_sources': len(sources), 'checkpoint_hashes': len(registry['models']), 'source_aliases': ['README.md']}


def model_check():
    sys.path.insert(0, str(ROOT))
    import torch
    from scripts.architecture_methods_models_v1 import Ferret
    checkpoint = torch.load(ROOT / 'runs/V16_F_S_s17/checkpoints/raw/block040.pt', map_location='cpu', weights_only=True)
    require(checkpoint.get('kind') == 'raw', 'Expected ordinary checkpoint')
    model = Ferret(dim=32)
    model.load_state_dict(checkpoint['model'], strict=True)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    require(parameters == 126289, 'F_S parameter mismatch')
    return {'strict_cpu_load': True, 'parameters': parameters, 'image_inference': False}


def main():
    parser = argparse.ArgumentParser(description='Validate public repository metadata or local frozen evidence without training.')
    parser.add_argument('--public', action='store_true', help='Check tracked source and lightweight result files.')
    parser.add_argument('--local', action='store_true', help='Also hash local original evidence and checkpoint files.')
    parser.add_argument('--model', action='store_true', help='Strictly load F_S on CPU without image inference.')
    arguments = parser.parse_args()
    checks = {}
    if arguments.public or not (arguments.local or arguments.model):
        checks['public'] = public_check()
    if arguments.local:
        checks['local'] = local_check()
    if arguments.model:
        checks['model'] = model_check()
    print(json.dumps({'passed': True, 'checks': checks}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

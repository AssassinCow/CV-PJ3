import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
FINAL_SLIDES = 'report/final/PJ3_AI生成图像检测_10分钟Pre_MSCR_Ferret_v20.pptx'
FINAL_SCRIPT = 'report/final/PJ3_AI生成图像检测_10分钟Pre_MSCR_Ferret_v21讲稿.pdf'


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


def check_public_asset(relative, size):
    limit_mib = 100 if relative == FINAL_SLIDES else 50
    require(size < limit_mib * 1024 ** 2, 'Large file entered publication manifest: ' + relative)
    require(Path(relative).suffix.lower() not in ('.pt', '.pth', '.npy', '.npz', '.zip', '.jpg', '.jpeg', '.png'),
            'Binary training or image asset entered publication manifest: ' + relative)


def public_check():
    manifest = read_rows(ROOT / 'results/public_manifest.csv')
    for record in manifest:
        path = ROOT / record['path']
        require(path.is_file(), 'Missing public file: ' + record['path'])
        require(file_digest(path) == record['sha256'], 'Public file changed: ' + record['path'])
        size = path.stat().st_size
        require(size == int(record['bytes']), 'Public file size changed: ' + record['path'])
        check_public_asset(record['path'], size)
        if path.suffix == '.py':
            ast.parse(path.read_text(encoding='utf-8-sig'), filename=record['path'])
    published = {row['path'] for row in manifest}
    results = read_rows(ROOT / 'results/report_results.csv')
    by_model = {row['model_id']: row for row in results}
    require(len(results) == len(by_model), 'Duplicate report result ID')
    expected = {'FS': ('0.768', '126289'), 'CR': ('0.786', '141649'),
                'MS': ('0.790', '132449'), 'MSCR': ('0.800', '147809')}
    for model_id, (accuracy, parameters) in expected.items():
        row = by_model[model_id]
        require((row['metric'], row['value'], row['parameter_count'], row['score_source']) ==
                ('test_accuracy', accuracy, parameters, 'final_report'), 'Report architecture mismatch: ' + model_id)
    for row in results:
        require(row['evidence_path'] in published, 'Missing published result source: ' + row['model_id'])
    require(by_model['NEW1_BOUND']['metric'] == 'conditional_test_accuracy_ceiling', 'NEW1 ceiling mislabeled')
    original, = read_rows(ROOT / 'results/main_results.csv')
    require(original['model_id'] == 'FS40' and original['checkpoint_sha256'], 'Missing historical anchor')
    for relative in (FINAL_SLIDES, FINAL_SCRIPT, 'results/report_results.csv', 'scripts/fs_front_csr.py', 'scripts/v35_train.py',
                     'src/models/ferret_ms.py', 'scripts/cross_scale_v28/models.py', 'tools/predict.py', 'docs/ARCHIVE.md',
                     'docs/REPRODUCIBILITY.md', 'docs/RESULTS.md', 'docs/THIRD_PARTY.md', 'data/README.md',
                     'configs/final/fs_s17.json', '.github/workflows/validate.yml'):
        require(relative in published, 'Missing public repository entry: ' + relative)
    return {'public_files': len(manifest), 'public_bytes': sum(int(record['bytes']) for record in manifest),
            'report_results': len(results), 'report_architectures': list(expected)}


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


def mscr_check():
    sys.path.insert(0, str(ROOT))
    from scripts.fs_front_csr import build_model
    from scripts.cross_scale_v28.models import CSRConv
    model = build_model().eval()
    parameters = sum(parameter.numel() for parameter in model.parameters())
    blocks = sum(isinstance(module, CSRConv) for module in model.modules())
    require(parameters == 147809 and blocks == 4, 'MSCR structure mismatch')
    return {'parameters': parameters, 'csr_blocks': blocks, 'trained_checkpoint_loaded': False}


def main():
    parser = argparse.ArgumentParser(description='Validate public repository metadata or local frozen evidence without training.')
    parser.add_argument('--public', action='store_true', help='Check tracked source and lightweight result files.')
    parser.add_argument('--local', action='store_true', help='Also hash local original evidence and checkpoint files.')
    parser.add_argument('--model', action='store_true', help='Strictly load F_S on CPU without image inference.')
    parser.add_argument('--mscr', action='store_true', help='Construct the report architecture on CPU without weights or images.')
    arguments = parser.parse_args()
    checks = {}
    if arguments.public or not (arguments.local or arguments.model or arguments.mscr):
        checks['public'] = public_check()
    if arguments.local:
        checks['local'] = local_check()
    if arguments.model:
        checks['model'] = model_check()
    if arguments.mscr:
        checks['mscr'] = mscr_check()
    print(json.dumps({'passed': True, 'checks': checks}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

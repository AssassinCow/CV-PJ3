import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
FINAL_SLIDES = 'report/final/PJ3_AI生成图像检测_10分钟Pre_MSCR_Ferret.pptx'
FINAL_SCRIPT = 'report/final/PJ3_MSCR-Ferret_10分钟答辩讲稿.pdf'
FS_ANCHOR_CKPT = 'runs/V16_F_S_s17/checkpoints/raw/block040.pt'
FS_ANCHOR_SHA256 = '1b3bc09a1ea3ff3262a4ad9fef8ee97da8823aa69e2a9fb8343fb0cd1e9a339a'


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def file_digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def check_public_asset(relative, size):
    limit_mib = 100 if relative == FINAL_SLIDES else 50
    require(size < limit_mib * 1024 ** 2, 'Large file entered publication manifest: ' + relative)
    require(Path(relative).suffix.lower() not in ('.pt', '.pth', '.npy', '.npz', '.zip', '.jpg', '.jpeg', '.png'),
            'Binary training or image asset entered publication manifest: ' + relative)


def check_submissions(published=None, by_model=None):
    index = 'results/submissions/index.csv'
    entries = read_rows(ROOT / index)
    expected = {
        'A4': ('0.753', 'b21_raw', 'ablation', 'JPEG_ONLY'),
        'A5': ('0.744', 'b39_raw', 'ablation', 'RANDOM_MICRO'),
        'A6': ('0.727', 'b34_cma', 'ablation', 'CROP224'),
    }
    require(len(entries) == len(expected) and {r['id'] for r in entries} == set(expected),
            'Unexpected submission identities')
    template = 'research/complementary_residual_v23_20261207/roles/test1000.csv'
    ids = [r['image_id'] for r in read_rows(ROOT / template)]
    require(len(set(ids)) == len(ids) == 1000, 'Invalid test ID list')
    if published is not None:
        require({index, template, 'results/submissions/README.md'}.issubset(published), 'Submission metadata missing')
    for item in entries:
        key, path = item['id'], item['file']
        score, block, scope, report_key = expected[key]
        require((item['reported_accuracy'], item['checkpoint'], item['scope']) == (score, block, scope),
                'Wrong submission attribution: ' + key)
        filename = Path(path)
        require(filename.parent.as_posix() == 'results/submissions/ablations' and
                filename.name.endswith('_' + score + '.csv'),
                'Wrong submission name or folder: ' + key)
        require(file_digest(ROOT / path) == item['sha256'], 'Changed submission bytes: ' + key)
        rows = read_rows(ROOT / path)
        require([r['image_id'] for r in rows] == ids and
                all(list(r) == ['image_id', 'label'] and r['label'] in ('0', '1') for r in rows),
                'Wrong IDs, order, schema or labels: ' + key)
        count = sum(int(r['label']) for r in rows)
        require((int(item['ai']), int(item['real'])) == (count, len(ids) - count), 'Wrong counts: ' + key)
        if published is not None:
            require(path in published, 'CSV not included in publication: ' + path)
            row = by_model[report_key]
            require(row['value'] == score and row['evidence_path'] == path and
                    row['score_source'] == 'reported_submission', 'Wrong ablation: ' + key)
        else:
            require(file_digest(ROOT / item['original']) == item['sha256'], 'Original mismatch: ' + key)
            source = ROOT / item['record']
            record, = [r for r in read_rows(source) if r['消融编号'] == key]
            actual = record['SHA256'], record['比赛准确率'], record['检查点']
            require((actual[0], float(actual[1]), actual[2]) == (item['sha256'], float(score), block),
                    'Historical feedback mismatch: ' + key)
    return len(entries)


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
    verified = check_submissions(published, by_model)
    original, = read_rows(ROOT / 'results/main_results.csv')
    require(original['model_id'] == 'FS40' and original['checkpoint_sha256'], 'Missing historical anchor')
    for relative in (FINAL_SLIDES, FINAL_SCRIPT, 'results/report_results.csv', 'scripts/fs_front_csr.py', 'scripts/v35_train.py',
                     'scripts/train_mscr.py', 'scripts/mscr_data.py', 'src/models/ferret_ms.py', 'scripts/cross_scale_v28/models.py', 'tools/predict.py', 'docs/ARCHIVE.md',
                     'docs/REPRODUCIBILITY.md', 'docs/RESULTS.md', 'docs/THIRD_PARTY.md', 'data/README.md',
                     'configs/final/fs_s17.json', '.github/workflows/validate.yml'):
        require(relative in published, 'Missing public repository entry: ' + relative)
    return {'submission_files': verified, 'public_files': len(manifest), 'public_bytes': sum(int(record['bytes']) for record in manifest),
            'report_results': len(results), 'report_architectures': list(expected)}


def local_check():
    ckpt = ROOT / FS_ANCHOR_CKPT
    require(ckpt.is_file(), 'Missing F_S anchor checkpoint: ' + FS_ANCHOR_CKPT)
    require(file_digest(ckpt) == FS_ANCHOR_SHA256, 'F_S anchor checkpoint hash changed')
    return {'submission_records': check_submissions(), 'fs_anchor_checkpoint': True}


def model_check():
    sys.path.insert(0, str(ROOT))
    import torch
    from scripts.architecture_methods_models_v1 import Ferret
    checkpoint = torch.load(ROOT / FS_ANCHOR_CKPT, map_location='cpu', weights_only=True)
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
    parser.add_argument('--local', action='store_true', help='Also hash local ablation originals and F_S anchor checkpoint.')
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

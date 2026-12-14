import argparse
import ast
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import sys
from xml.etree import ElementTree
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
FINAL_SLIDES = 'report/final/PJ3_AI生成图像检测_10分钟Pre_MSCR_Ferret.pptx'
FINAL_SCRIPT = 'report/final/PJ3_MSCR-Ferret_10分钟答辩讲稿.pdf'
MAIN_RESULTS = 'results/main_results.csv'
# Pin each supplied CSV independently of the regenerated publication manifest.
ARCHITECTURES = {
    'FS': ('0.768', '126289', '0.768.csv',
             'results/submissions/fs_0.768.csv',
             'efec98ea27f0222bf75c820d4fa0b133ec2e86113ee4a3d81aa989be770ca1f2'),
    'CR': ('0.786', '141649', '0.786.csv',
             'results/submissions/fs_cr_0.786.csv',
             'b008f81c591278a36c75ec1e9ecf7361173d1782169321cdf51b8ba6281a3380'),
    'MS': ('0.790', '132449', '0.79.csv',
             'results/submissions/fs_ms_0.790.csv',
             '2230951049e301640b2450e397c3e6be435ba11ef397a4de7b8068cf64169e20'),
    'MSCR': ('0.800', '147809', '0.8.csv',
             'results/submissions/mscr_ferret_0.800.csv',
             '8425395d24bd8a86ed90f840165c711ba5e33cbbfb0c829bc315b36fce7420d3'),
}
FS_SUBMISSION = ARCHITECTURES['FS'][3]

HISTORY = 'research/history_control_v22_20261206/historical_feedback_registry.csv'
LEDGER = 'research/antigravity_review_20261207/pre_deliverables/evidence/关键指标底账.csv'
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


def check_architecture_submission(item, record):
    key = item['id']
    score, parameters, original_name, path, sha256 = ARCHITECTURES[key]
    require((item['file'], item['sha256'], item['source_name'], item['record']) ==
            (path, sha256, original_name, MAIN_RESULTS), 'Wrong submission identity: ' + key)
    require((record['reported_external_accuracy'], record['submission'], record['submission_sha256'],
             record['predicted_real'], record['predicted_AI'], record['deployment_parameter_elements']) ==
            (score, path, sha256, item['real'], item['ai'], parameters), 'Main result mismatch: ' + key)
    require(not record['checkpoint'] and not record['checkpoint_sha256'],
            'No verified submission checkpoint for ' + key)

def check_baseline_references(results, baseline):
    history = {r['name']: r for r in read_rows(ROOT / HISTORY)}
    anchor = history['FS40']
    require((anchor['checkpoint'], anchor['checkpoint_sha256']) == (FS_ANCHOR_CKPT, FS_ANCHOR_SHA256)
            and not anchor['reported_score'] and anchor['status'] == 'score_withdrawn',
            'Historical checkpoint must remain separate from the submission')
    require(history['FS']['reported_score'] == baseline and history['FS']['score_source'] == FS_SUBMISSION,
            'F_S registry mismatch')
    ledger = {r['model_id']: r for r in read_rows(ROOT / LEDGER)}
    fs = ledger['FS']
    require((fs['reported_external_accuracy'], fs['submission'], fs['predicted_AI']) ==
            (baseline, FS_SUBMISSION, '368') and not ledger['FS40']['reported_external_accuracy'],
            'F_S evidence mismatch')
    for row in ledger.values():
        score = row['reported_external_accuracy']
        delta = row['delta_external_vs_FS_pp']
        require((not score and not delta) or (score and delta and
                Decimal(delta) == (Decimal(score) - Decimal(baseline)) * 100),
                'Incorrect evidence delta: ' + row['model_id'])
    for row in results:
        delta = row['delta_pp_vs_report_fs']
        if row['comparison'] in ('architecture', 'training_ablation', 'normalization_control'):
            require(delta, 'Missing report delta: ' + row['model_id'])
        if delta:
            require(Decimal(delta) == (Decimal(row['value']) - Decimal(baseline)) * 100,
                    'Incorrect report delta: ' + row['model_id'])


def check_submissions(published=None, by_model=None):
    index = 'results/submissions/index.csv'
    entries = read_rows(ROOT / index)
    records = read_rows(ROOT / MAIN_RESULTS)
    main = {r['model_id']: r for r in records}
    require(len(main) == len(records) and main.keys() == ARCHITECTURES.keys(), 'Wrong main result IDs')
    expected = {key: (spec[0], '', 'baseline' if key == 'FS' else 'architecture', key)
                for key, spec in ARCHITECTURES.items()}
    expected.update({
        'A4': ('0.753', 'b21_raw', 'ablation', 'JPEG_ONLY'),
        'A5': ('0.744', 'b39_raw', 'ablation', 'RANDOM_MICRO'),
        'A6': ('0.727', 'b34_cma', 'ablation', 'CROP224'),
    })
    require(len(entries) == len(expected) and {r['id'] for r in entries} == set(expected),
            'Unexpected submission identities')
    template = 'research/complementary_residual_v23_20261207/roles/test1000.csv'
    ids = [r['image_id'] for r in read_rows(ROOT / template)]
    require(len(set(ids)) == len(ids) == 1000, 'Invalid test ID list')
    if published is not None:
        require({index, template, MAIN_RESULTS, LEDGER, HISTORY, 'results/submissions/README.md'}.issubset(published), 'Submission metadata missing')
    for item in entries:
        key, path = item['id'], item['file']
        score, block, scope, report_key = expected[key]
        require((item['reported_accuracy'], item['checkpoint'], item['scope']) == (score, block, scope),
                'Wrong submission attribution: ' + key)
        filename = Path(path)
        if key in main:
            check_architecture_submission(item, main[key])
        else:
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
                    row['score_source'] == 'reported_submission', 'Wrong submission: ' + key)
        elif scope == 'ablation':
            require(file_digest(ROOT / item['original']) == item['sha256'], 'Original mismatch: ' + key)
            source = ROOT / item['record']
            record, = [r for r in read_rows(source) if r['消融编号'] == key]
            actual = record['SHA256'], record['比赛准确率'], record['检查点']
            require((actual[0], float(actual[1]), actual[2]) == (item['sha256'], float(score), block),
                    'Historical feedback mismatch: ' + key)
    return len(entries)


def check_report_content(by_model):
    # Only native PowerPoint text is machine-readable. P8 bars are part of a PNG.
    with ZipFile(ROOT / FINAL_SLIDES) as deck:
        def text(number):
            slide = ElementTree.fromstring(deck.read(f'ppt/slides/slide{number}.xml'))
            return ''.join(t.text or '' for t in slide.iter('{http://schemas.openxmlformats.org/drawingml/2006/main}t'))

        pages = {n: text(n) for n in (6, 7, 8, 9, 10)}
    baseline = by_model['FS']['value']
    for n, key in ((6, 'MS'), (7, 'CR')):
        require(f"{baseline} → {by_model[key]['value']}" in pages[n], f'Wrong architecture comparison on P{n}')
    fs, = [r for r in read_rows(ROOT / MAIN_RESULTS) if r['model_id'] == 'FS']
    ai = int(fs['predicted_AI'])
    share = ai / (ai + int(fs['predicted_real']))
    require(f'测试预测 AI {share:.1%}' in pages[8], 'P8 F_S prediction share mismatch')
    for n in (9, 10):
        require(by_model['MSCR']['value'] in pages[n] and
                f"{int(by_model['MSCR']['parameter_count']) / 1000:.1f}K" in pages[n],
                f'MSCR summary mismatch on P{n}')
    history = {r['name']: r['reported_score'] for r in read_rows(ROOT / HISTORY)}
    ledger = {r['model_id']: r['reported_external_accuracy'] for r in read_rows(ROOT / LEDGER)}
    for model, source, key in [('NO_RAW', ledger, 'NR40'), ('NPR', history, 'NM40'),
                               ('RECT', ledger, 'GE40'), ('GN', history, 'GN40'), ('B0', history, 'B0_40')]:
        require(Decimal(by_model[model]['value']) == Decimal(source[key]), 'Historical score mismatch: ' + model)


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
    require(len(published) == len(manifest), 'Duplicate entries in publication manifest')
    results = read_rows(ROOT / 'results/report_results.csv')
    by_model = {row['model_id']: row for row in results}
    require(len(results) == len(by_model), 'Duplicate report result ID')
    for model_id, (accuracy, parameters, *_) in ARCHITECTURES.items():
        row = by_model[model_id]
        require((row['metric'], row['value'], row['parameter_count'], row['score_source']) ==
                ('test_accuracy', accuracy, parameters, 'reported_submission'),
                'Report architecture mismatch: ' + model_id)

    for row in results:
        require(row['evidence_path'] in published, 'Missing published result source: ' + row['model_id'])
    require(by_model['NEW1_BOUND']['metric'] == 'conditional_test_accuracy_ceiling', 'NEW1 ceiling mislabeled')
    verified = check_submissions(published, by_model)
    check_baseline_references(results, by_model['FS']['value'])
    check_report_content(by_model)
    for relative in (FINAL_SLIDES, FINAL_SCRIPT, 'results/report_results.csv', 'scripts/fs_front_csr.py', 'scripts/v35_train.py',
                     'scripts/train_mscr.py', 'scripts/mscr_data.py', 'src/models/ferret_ms.py', 'scripts/cross_scale_v28/models.py', 'tools/predict.py', 'docs/ARCHIVE.md',
                     'docs/REPRODUCIBILITY.md', 'docs/RESULTS.md', 'docs/THIRD_PARTY.md', 'data/README.md',
                     'configs/final/fs_s17.json', '.github/workflows/validate.yml'):
        require(relative in published, 'Missing public repository entry: ' + relative)
    return {'submission_files': verified, 'public_files': len(manifest), 'public_bytes': sum(int(record['bytes']) for record in manifest),
            'report_results': len(results), 'report_architectures': list(ARCHITECTURES)}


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

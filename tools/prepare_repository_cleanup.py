import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil


ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / '.maintenance'
PRE = ROOT / 'research/antigravity_review_20261207/pre_deliverables'


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_rows(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def source_hashes(value):
    found = set()
    if isinstance(value, dict):
        for name, item in value.items():
            if name in ('source_hashes', 'artifact_sha256') and isinstance(item, dict):
                found.update(str(key).replace('\\', '/') for key in item)
            found.update(source_hashes(item))
    elif isinstance(value, list):
        for item in value:
            found.update(source_hashes(item))
    return found


def main():
    if (PRIVATE / 'cleanup_plan.json').exists():
        raise FileExistsError('Cleanup already has a plan; resume that plan instead of recreating it')
    inventory = json.loads((PRIVATE / 'inventory_before.json').read_text(encoding='utf-8'))
    file_map = {item['path']: item for item in inventory['files']}
    protected = set(inventory['protected'])
    ledger = rows(PRE / 'evidence/关键指标底账.csv')
    for record in ledger:
        for name in ('checkpoint', 'config_path', 'submission', 'prediction_file'):
            if record.get(name):
                protected.add(record[name].replace('\\', '/'))
    for name in ('hypotheses_v16_20261202/contract.json', 'pyramid_v14_20261201/contract.json', 'domain_v15_20261202/contracts/training.json'):
        path = ROOT / 'research' / name
        if path.exists():
            protected.update(source_hashes(json.loads(path.read_text(encoding='utf-8'))))
    protected.update(path for path in file_map if path.startswith('research/antigravity_review_20261207/pre_deliverables/'))
    keep_runs = {Path(item).parts[1] for item in protected if item.startswith('runs/')}
    keep_runs.update(path.name for path in (ROOT / 'runs').iterdir() if path.is_dir() and re.match(r'V(?:1[5-9]|2[0-4])_', path.name))
    keep_runs.update(('AM1R1_FR_ferretnet_S_median3_native512_J0_s17', 'FI1R1_npr_full512_history_s17', 'V12_D0_s17'))
    items = []

    def choose(relative, reason):
        candidates = [item for path, item in file_map.items() if path == relative or path.startswith(relative + '/')]
        if not candidates or any(item['path'] in protected for item in candidates):
            return False
        if any(relative == item['relative_path'] or relative.startswith(item['relative_path'] + '/') for item in items):
            return False
        items.append({'relative_path': relative, 'reason': reason, 'files': len(candidates), 'bytes': sum(item['bytes'] for item in candidates)})
        return True

    for name in ('.venv_gl1', 'analysis', 'outputs', 'release', 'data/dataset', 'report/robust_v3', 'research/hypotheses_v16_classwise_BN_failure_20261203_033705'):
        choose(name, 'superseded environment, analysis, release, dataset or failed branch; preserved outside active repository')
    for folder in sorted(inventory['folders']):
        if folder.startswith('research/') and folder.split('/')[-1] in ('cache', 'caches'):
            choose(folder, 'derived processing or calibration cache; original manifests and bytes retained in archive')
    for path in sorted((ROOT / 'research').rglob('cache')):
        if path.is_dir():
            choose(path.relative_to(ROOT).as_posix(), 'derived research cache')
    for path in sorted((ROOT / 'runs').iterdir()):
        if path.is_dir() and path.name not in keep_runs:
            choose(path.relative_to(ROOT).as_posix(), 'older non-anchor or health-check run; metadata indexed before moving')
    for relative in sorted(file_map):
        if relative.endswith(('.zip', '.7z')) and relative.startswith('data/'):
            choose(relative, 'download archive duplicated by decoded data; preserve original download bytes')
        elif relative.endswith(('.pyc', '.pyo')):
            choose(relative, 'generated Python bytecode')
        elif '/__pycache__/' not in relative and relative.startswith('research/') and relative.endswith(('.npy', '.npz', '.pt', '.pth', '.ckpt')):
            choose(relative, 'non-anchor cached array or checkpoint; important checkpoint identities protected')
        elif relative.startswith('research/') and '/' not in relative.removeprefix('research/') and relative.endswith(('.log', '.txt')):
            choose(relative, 'old top-level diagnostic console output')
    for name in ('scripts/wait_and_queue.py', 'scripts/wait_encoding_evaluations.py', 'scripts/stage_obsolete_weights_20261126.ps1', 'scripts/stage_checkpoint_candidates_20261127.ps1', '项目完整复盘与当前状态_20261125.md'):
        choose(name, 'obsolete waiting, staging or historical root-state entry; not part of retained source contracts')
    items.sort(key=lambda item: (item['bytes'] > 2 ** 30, item['relative_path']))
    archive = Path('E:/tmp') / ('PJ3_repository_archive_' + datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S'))
    plan = {'schema': 1, 'repository_root': str(ROOT), 'archive_root': str(archive), 'created_at': datetime.now(timezone(timedelta(hours=8))).isoformat(), 'protected': sorted(protected), 'keep_runs': sorted(keep_runs), 'items': items, 'files': sum(item['files'] for item in items), 'bytes': sum(item['bytes'] for item in items)}
    (PRIVATE / 'cleanup_plan.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for folder in ('docs/history', 'experiments/history', 'results', 'checkpoints'):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / 'README.md', ROOT / 'docs/history/README_before_cleanup_20261207.md')
    metadata_names = ('config.json', 'result.json', 'status.json', 'history.json', 'metrics.jsonl', 'environment.json', 'error.json')
    catalog = []
    for run in sorted((ROOT / 'runs').iterdir()):
        if not run.is_dir():
            continue
        metadata = ROOT / 'experiments/history' / run.name
        metadata.mkdir(parents=True, exist_ok=True)
        saved = []
        for name in metadata_names:
            original = run / name
            if original.is_file():
                shutil.copy2(original, metadata / name)
                saved.append(name)
        record = {'run_id': run.name, 'storage': 'local' if run.name in keep_runs else 'external_archive', 'metadata': metadata.relative_to(ROOT).as_posix(), 'original_run': run.relative_to(ROOT).as_posix(), 'archived_run': str(archive / 'payload/runs' / run.name) if run.name not in keep_runs else '', 'saved_metadata': ';'.join(saved)}
        catalog.append(record)
    write_rows(ROOT / 'experiments/run_catalog.csv', catalog)
    shutil.copy2(PRE / 'evidence/关键指标底账.csv', ROOT / 'results/model_ledger.csv')
    shutil.copy2(PRE / 'evidence/主张与证据映射.csv', ROOT / 'results/claim_evidence.csv')
    shutil.copy2(PRE / 'evidence/来源与哈希清单.csv', ROOT / 'results/source_manifest.csv')
    keys = ('model_id', 'run', 'model_scope', 'training_images', 'seed', 'block_or_epoch', 'reported_external_accuracy', 'external_score_status', 'deployment_parameter_elements', 'checkpoint', 'checkpoint_sha256', 'comparison_scope', 'interpretation_limit')
    write_rows(ROOT / 'results/main_results.csv', [{key: record.get(key, '') for key in keys} for record in ledger])
    (ROOT / 'checkpoints/registry.json').write_text(json.dumps({'models': [{key: record.get(key, '') for key in ('model_id', 'run', 'checkpoint', 'checkpoint_sha256', 'deployment_parameter_elements', 'model_scope', 'external_score_status')} for record in ledger if record.get('checkpoint')], 'policy': 'Checkpoints stay in original runs paths for frozen identity; never committed to Git.'}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'archive': str(archive), 'move_units': len(items), 'files': plan['files'], 'logical_gib': round(plan['bytes'] / 2 ** 30, 3), 'retained_runs': len(keep_runs), 'indexed_runs': len(catalog), 'protected_files': len(protected), 'largest_moves': sorted(items, key=lambda item: item['bytes'], reverse=True)[:10]}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

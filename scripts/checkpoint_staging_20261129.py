import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
EXTENSIONS = {'.pt', '.pth', '.ckpt', '.safetensors'}
FAMILIES = {
    'pool': ('research/training_pool_v7_20261128', 'P68_', ('B0', 'M1', 'F1', 'R0', 'R1', 'M2', 'M2D')),
    'mechanism': ('research/mechanism_v8_20261129', 'V8_', ('FRB68', 'FN68', 'AN68')),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def timestamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False, suffix='.json.tmp') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        temporary = Path(handle.name)
    temporary.replace(path)


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def table(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        path.write_text('', encoding='utf-8')
        return
    fields = list(dict.fromkeys(key for record in records for key in record))
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def scoped(path, base):
    base = Path(base).resolve()
    path = Path(path)
    absolute = path.resolve()
    require(absolute != base and absolute.is_relative_to(base), 'Path escaped allowed tree: ' + str(path))
    current = path
    while current != current.parent:
        require(not current.is_symlink() and not current.is_junction(), 'Reparse point in path: ' + str(current))
        if current.resolve() == base:
            break
        current = current.parent
    return absolute


def print_event(name, **values):
    print(json.dumps({'event': name, 'at': timestamp(), **values}, ensure_ascii=False), flush=True)


def checkpoint_references(value):
    found = []
    if isinstance(value, dict):
        for key, child in value.items():
            if key == 'checkpoint' and isinstance(child, str) and Path(child).suffix.lower() in EXTENSIONS:
                found.append(child)
            elif isinstance(child, (dict, list)):
                found.extend(checkpoint_references(child))
    elif isinstance(value, list):
        for child in value:
            found.extend(checkpoint_references(child))
    return found


def plan(record_dir, archive):
    require(not (record_dir / 'plan.json').exists(), 'Plan already exists; use its frozen manifest')
    scoped(record_dir, ROOT / 'research')
    scoped(archive, Path('E:/tmp'))
    require(not archive.exists(), 'Destination archive already exists')
    keep = defaultdict(set)
    candidates, inputs = [], {}
    completed = {}
    protected_prefixes = (ROOT / 'runs/V10_', ROOT / 'research/exploration_v10_20261129')

    def protect(path, reason):
        path = Path(path)
        if not path.is_absolute():
            path = ROOT / path
        scoped(path, ROOT)
        if path.is_file():
            keep[path.resolve()].add(reason)

    for relative in ('research/checkpoint_retention_cleanup_20261127/protected_weights.csv',
                     'research/checkpoint_staging_20261128_124026/protected_weights.csv'):
        path = ROOT / relative
        if path.exists():
            inputs[relative] = digest(path)
            for row in rows(path):
                protect(row['relative_source'], '此前按skill冻结保留的历史候选或辅助状态')

    for family_state, prefix, variants in FAMILIES.values():
        for variant in variants:
            run = ROOT / f'runs/{prefix}{variant}_s17'
            require((run / 'result.json').exists() and load(run / 'result.json').get('completed'), 'Incomplete family member: ' + run.name)
            completed[run.resolve()] = {'kind': 'full_detector', 'name': run.name}
            selection_file = ROOT / family_state / f'delivery/{variant}/selection_freeze.json'
            selection = load(selection_file)
            inputs[str(selection_file.relative_to(ROOT))] = digest(selection_file)
            history = [json.loads(line) for line in (run / 'metrics.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
            for candidate in selection['candidates']:
                kind, block = candidate['kind'], int(candidate['epoch'])
                path = run / f'checkpoints/{kind}/epoch{block:03d}.pt'
                protect(path, '主要候选：' + '+'.join(candidate.get('roles', [])))
                record = history[block - 1]
                values = record['weights'][kind]
                distribution = next(row for row in rows(run / 'test_epoch_distribution.csv') if row['kind'] == kind and int(row['epoch']) == block)
                candidates.append({'model': run.name, 'role': '+'.join(candidate.get('roles', [])), 'kind': kind, 'block_or_step': block,
                                   'checkpoint': str(path.relative_to(ROOT)), 'dev_accuracy': values['dev']['accuracy'], 'dev_bce': values['dev']['bce'],
                                   'dev_auc': values['dev'].get('auc'), 'processing_bce': values.get('boundary_bce'),
                                   'predicted_AI': int(distribution['predicted_AI']), 'selection_used_test_proportion_target': False})
            primary = ROOT / family_state / f'primary_pairs/{variant}/selection_freeze.json'
            if primary.exists():
                inputs[str(primary.relative_to(ROOT))] = digest(primary)
                for reference in checkpoint_references(load(primary)):
                    protect(reference, '已冻结主提交普通/EMA权重')
            for kind in ('raw', 'ema'):
                for block in (20, 34, 40):
                    protect(run / f'checkpoints/{kind}/epoch{block:03d}.pt', '固定同进度机制对照')
            if variant == 'B0':
                protect(run / 'checkpoints/raw/epoch028.pt', 'v9已导出P5早期停止候选')
            if variant == 'FRB68':
                for kind in ('raw_originalBN', 'ema_originalBN'):
                    for block in (10, 20, 34, 40):
                        protect(run / f'checkpoints/{kind}/epoch{block:03d}.pt', '已验证BN缓冲区机制对照')
            protect(run / 'last.pt', '最近完整可恢复状态（不计主候选配额）')

    lmr = ROOT / 'runs/R9_LMR68_s17'
    require(load(lmr / 'result.json')['completed'], 'LMR incomplete')
    completed[lmr.resolve()] = {'kind': 'full_detector', 'name': lmr.name}
    lmr_selection = ROOT / 'research/evidence_v9_20261129/operator/selection_freeze.json'
    inputs[str(lmr_selection.relative_to(ROOT))] = digest(lmr_selection)
    for candidate in load(lmr_selection)['candidates']:
        kind, block = candidate['kind'], int(candidate['block'])
        checkpoint = lmr / f'checkpoints/{kind}/epoch{block:03d}.pt'
        roles = candidate['roles']
        protect(checkpoint, 'LMR已冻结导出候选/固定对照：' + '+'.join(roles))
        if 'raw_BCE_best' in roles or (kind, block) in (('raw', 19), ('ema', 30)):
            values = candidate['development']['dev']
            distribution = next(row for row in rows(lmr / 'test_epoch_distribution.csv') if row['kind'] == kind and int(row['epoch']) == block)
            candidates.append({'model': lmr.name, 'role': '+'.join(roles), 'kind': kind, 'block_or_step': block,
                               'checkpoint': str(checkpoint.relative_to(ROOT)), 'dev_accuracy': values['accuracy'], 'dev_bce': values['bce'],
                               'dev_auc': values.get('auc'), 'predicted_AI': int(distribution['predicted_AI']), 'selection_used_test_proportion_target': False})
    for kind in ('raw_originalBN', 'ema_originalBN'):
        for block in (10, 20, 34, 40):
            protect(lmr / f'checkpoints/{kind}/epoch{block:03d}.pt', 'LMR固定BN诊断对照')
    protect(lmr / 'last.pt', '最近完整可恢复状态（不计主候选配额）')

    v9 = ROOT / 'research/evidence_v9_20261129'
    require(load(v9 / 'completion.json')['completed'], 'V9 incomplete')
    for family in ('H0', 'H1', 'H2', 'H3', 'H4', 'H5', 'H6', 'K0', 'K1', 'K2', 'K3'):
        folder = v9 / 'heads' / family
        require(load(folder / 'verification.json')['passed'], 'Head completion missing')
        completed[folder.resolve()] = {'kind': 'small_head', 'name': 'V9_' + family}
        selection_file = folder / 'selection_freeze.json'
        inputs[str(selection_file.relative_to(ROOT))] = digest(selection_file)
        selected = {}
        for candidate in load(selection_file)['candidates']:
            key = candidate['kind'], int(candidate['step'])
            selected.setdefault(key, []).append(candidate['role'])
            checkpoint = folder / f'checkpoints/{key[0]}_step{key[1]:03d}.pt'
            protect(checkpoint, '小头主候选：' + candidate['role'])
        for (kind, step), roles in selected.items():
            candidate = next(row for row in load(selection_file)['candidates'] if row['kind'] == kind and row['step'] == step)
            candidates.append({'model': 'V9_' + family, 'role': '+'.join(roles), 'kind': kind, 'block_or_step': step,
                               'checkpoint': str((folder / f'checkpoints/{kind}_step{step:03d}.pt').relative_to(ROOT)),
                               'dev_accuracy': candidate['dev_raw_accuracy'], 'dev_bce': candidate['dev_raw_bce'],
                               'dev_auc': candidate['dev_raw_auc'], 'predicted_AI': candidate.get('predicted_AI'),
                               'selection_used_test_proportion_target': False})
        protect(folder / 'last.pt', '小头最近完整恢复点')

    protected_extra = {
        'runs/P68_B0_s17/checkpoints/raw/epoch040.pt': '当前0.784系统及0.766单模型组件',
        'runs/AM1R1_FR_ferretnet_S_median3_native512_J0_s17/checkpoints/epoch018.pt': '当前0.784与历史0.776系统必需组件',
        'runs/NX3R1_GJ_nprGN32_native512_J0_micro8_s17/checkpoints/epoch034.pt': '历史0.776系统及v9固定专家',
        'research/evidence_v9_20261129/conditional_reference/reference_step2000.pt': '最终固定真实参考网络',
        'research/evidence_v9_20261129/conditional_reference/last.pt': '真实参考网络恢复点',
    }
    for relative, reason in protected_extra.items():
        protect(relative, reason)
        require((ROOT / relative).is_file(), 'Required incumbent/reference missing')

    inventory, move, kept = [], [], []
    active_preserved = []
    for prefix in ('runs', 'research', 'analysis'):
        for path in sorted((ROOT / prefix).rglob('*')):
            if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                continue
            scoped(path, ROOT / prefix)
            relative = path.relative_to(ROOT)
            active = (relative.parts[0] == 'runs' and relative.parts[1].startswith('V10_')) or relative.parts[:2] == ('research', 'exploration_v10_20261129')
            if active:
                active_preserved.append(str(relative))
                continue
            owner = next((folder for folder in completed if path.resolve().is_relative_to(folder)), None)
            superseded = relative.parts[:4] == ('research', 'evidence_v9_20261129', 'implementation_repairs', 'attempt2_reference_depth')
            if owner is None and not superseded:
                continue
            info = path.stat()
            row = {'source': str(path.resolve()), 'relative_source': str(relative), 'bytes': info.st_size,
                   'mtime_ns': info.st_mtime_ns, 'sha256': digest(path),
                   'model': completed[owner]['name'] if owner else 'V9_superseded_implementation',
                   'destination': str((archive / relative).resolve())}
            inventory.append(row)
            if path.resolve() in keep:
                row = {**row, 'reason': '；'.join(sorted(keep[path.resolve()]))}
                kept.append(row)
            else:
                move.append({**row, 'reason': '已完成轨迹的非候选快照/已归档旧实现权重；保留预测和日志，可按清单恢复'})
    for path, reasons in keep.items():
        if not any(row['source'] == str(path) for row in kept):
            kept.append({'source': str(path), 'relative_source': str(path.relative_to(ROOT)), 'bytes': path.stat().st_size,
                         'mtime_ns': path.stat().st_mtime_ns, 'sha256': digest(path), 'model': path.relative_to(ROOT).parts[1],
                         'reason': '；'.join(sorted(reasons))})
    require(not ({row['source'] for row in kept} & {row['source'] for row in move}), 'Move overlaps protection set')
    require(len({row['destination'] for row in move}) == len(move), 'Duplicate archive destinations')
    require(shutil.disk_usage('E:/').free > sum(row['bytes'] for row in move) + 1024 ** 3, 'E volume has insufficient space')
    record_dir.mkdir(parents=True, exist_ok=True)
    table(record_dir / 'move_manifest.csv', move)
    table(record_dir / 'protected_weights.csv', kept)
    table(record_dir / 'main_candidates.csv', candidates)
    table(record_dir / 'active_queue_preserved.csv', [{'path': path, 'reason': 'V10整批运行中，连同已完成成员原样保留'} for path in active_preserved])
    summary = []
    for model in sorted({row['model'] for row in inventory}):
        selected = [row for row in candidates if row['model'] == model]
        preserved = [row for row in kept if row['model'] == model]
        shifted = [row for row in move if row['model'] == model]
        summary.append({'model': model, 'main_candidates': len(selected), 'retained_files_including_controls_resume': len(preserved),
                        'moved_files': len(shifted), 'moved_GiB': sum(row['bytes'] for row in shifted) / 1024 ** 3,
                        'main_candidate_points': '; '.join(f"{row['kind']}:{row['block_or_step']}" for row in selected)})
    table(record_dir / 'per_model_summary.csv', summary)
    document = {'state': 'planned_not_moved', 'created_at': timestamp(), 'root': str(ROOT), 'archive': str(archive),
                'record_dir': str(record_dir), 'move_count': len(move), 'move_bytes': sum(row['bytes'] for row in move),
                'protected_files': len(kept), 'main_candidate_count': len(candidates), 'models_reviewed': len(completed),
                'active_queue_preserved_files': len(active_preserved), 'active_queue_policy': 'All V10 models and state excluded, including completed G0',
                'old_sparse_candidates': 'Previous verified retention decisions left unchanged',
                'candidate_roles': 'Native BCE best raw/EMA, useful early point, processing role; deduplicated. Fixed controls/submitted/component/resume states preserved separately.',
                'inputs_sha256': inputs, 'source_sha256': digest(Path(__file__)),
                'move_manifest_sha256': digest(record_dir / 'move_manifest.csv'), 'protected_sha256': digest(record_dir / 'protected_weights.csv'),
                'delete_files': False, 'new_training': False, 'new_GPU_inference': False}
    save(record_dir / 'plan.json', document)
    print_event('plan_ready', record_dir=str(record_dir), archive=str(archive), move_count=len(move), move_GiB=document['move_bytes'] / 1024 ** 3,
                protected_files=len(kept), reviewed_models=len(completed), active_queue_files_untouched=len(active_preserved))


def apply(record_dir):
    document = load(record_dir / 'plan.json')
    archive = Path(document['archive'])
    require(document['source_sha256'] == digest(Path(__file__)), 'Staging implementation changed after plan')
    require(document['root'] == str(ROOT), 'Project root changed')
    scoped(archive, Path('E:/tmp'))
    require(digest(record_dir / 'move_manifest.csv') == document['move_manifest_sha256'], 'Move manifest changed')
    require(digest(record_dir / 'protected_weights.csv') == document['protected_sha256'], 'Protection manifest changed')
    for relative, expected in document['inputs_sha256'].items():
        require(digest(ROOT / relative) == expected, 'Frozen selection input changed: ' + relative)
    for row in rows(record_dir / 'protected_weights.csv'):
        require(Path(row['source']).is_file() and digest(row['source']) == row['sha256'], 'Protected checkpoint changed or missing')
    inventory = rows(record_dir / 'move_manifest.csv')
    before = {'C_free_bytes': shutil.disk_usage('C:/').free, 'E_free_bytes': shutil.disk_usage('E:/').free}
    archive.mkdir(parents=True, exist_ok=True)
    for file in ('plan.json', 'move_manifest.csv', 'protected_weights.csv', 'main_candidates.csv', 'per_model_summary.csv', 'active_queue_preserved.csv'):
        target = archive / '_清单' / file
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            require(digest(target) == digest(record_dir / file), 'Destination manifest changed')
        else:
            shutil.copy2(record_dir / file, target)
    moved = 0
    for row in inventory:
        source, destination = Path(row['source']), Path(row['destination'])
        scoped(source, ROOT)
        scoped(destination, archive)
        require(source.suffix.lower() in EXTENSIONS, 'Only weight files may be moved')
        require(not source.relative_to(ROOT).parts[1].startswith('V10_'), 'Active queue path in move manifest')
        if not source.exists():
            require(destination.is_file() and digest(destination) == row['sha256'], 'Source missing without a verified archive copy')
            moved += 1
            continue
        info = source.stat()
        require(info.st_size == int(row['bytes']) and info.st_mtime_ns == int(row['mtime_ns']), 'Source changed after plan')
        require(digest(source) == row['sha256'], 'Source content changed after plan')
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            require(digest(destination) == row['sha256'], 'Destination collision differs from source')
        else:
            temporary = destination.with_name(destination.name + '.verified_copy_tmp')
            require(not temporary.exists(), 'Partial archive copy exists; inspect before retry')
            with source.open('rb') as input_handle, temporary.open('xb') as output_handle:
                shutil.copyfileobj(input_handle, output_handle, length=4 * 1024 * 1024)
                output_handle.flush()
                os.fsync(output_handle.fileno())
            shutil.copystat(source, temporary)
            require(temporary.stat().st_size == int(row['bytes']) and digest(temporary) == row['sha256'], 'Archive copy failed hash verification')
            temporary.replace(destination)
        require(source.stat().st_size == int(row['bytes']) and source.stat().st_mtime_ns == int(row['mtime_ns'])
                and digest(source) == row['sha256'], 'Source mutated while copying; original kept')
        source.unlink()
        entry = {'at': timestamp(), 'source': str(source), 'destination': str(destination), 'sha256': row['sha256'], 'bytes': int(row['bytes']),
                 'destination_hash_verified_before_source_removal': True}
        with (record_dir / 'move_journal.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + '\n')
        moved += 1
        if moved % 100 == 0:
            print_event('move_progress', moved=moved, total=len(inventory))
    after = {'C_free_bytes': shutil.disk_usage('C:/').free, 'E_free_bytes': shutil.disk_usage('E:/').free}
    save(record_dir / 'move_completion.json', {'completed': True, 'at': timestamp(), 'moved_files': moved,
                'moved_bytes': sum(int(row['bytes']) for row in inventory), 'disk_before': before, 'disk_after': after,
                'note': 'Concurrent training can change free space; moved bytes are the precise relocation total'})
    verify(record_dir)


def verify(record_dir):
    document = load(record_dir / 'plan.json')
    archive = Path(document['archive'])
    inventory = rows(record_dir / 'move_manifest.csv')
    for row in inventory:
        require(not Path(row['source']).exists(), 'Moved source still present')
        require(Path(row['destination']).is_file() and digest(row['destination']) == row['sha256'], 'Relocated weight hash differs')
    protected = rows(record_dir / 'protected_weights.csv')
    for row in protected:
        require(Path(row['source']).is_file() and digest(row['source']) == row['sha256'], 'Kept weight failed independent verification')
    candidates = rows(record_dir / 'main_candidates.csv')
    for row in candidates:
        require((ROOT / row['checkpoint']).is_file(), 'Main candidate not available at original path')
    result = {'passed': True, 'at': timestamp(), 'moved_files': len(inventory),
              'moved_bytes': sum(int(row['bytes']) for row in inventory), 'moved_GiB': sum(int(row['bytes']) for row in inventory) / 1024 ** 3,
              'protected_weights_verified': len(protected), 'main_candidate_records': len(candidates),
              'all_destination_sha256_verified': True, 'all_source_relocations_verified': True,
              'active_V10_queue_excluded': True, 'new_training_or_inference': False, 'archive': str(archive)}
    save(record_dir / 'verification.json', result)
    shutil.copy2(record_dir / 'verification.json', archive / '_清单/verification.json')
    shutil.copy2(record_dir / 'move_completion.json', archive / '_清单/move_completion.json')
    lines = ['# PJ3已完成权重整理', '', f"归档：{archive}", '',
             f"已将{len(inventory)}份非候选权重移至E盘，合计{result['moved_GiB']:.3f}GiB。全部目标SHA256与原文件一致；没有永久删除归档权重。", '',
             '各模型主候选见main_candidates.csv，通常2—4个；已测组件、固定机制对照、历史已冻结候选和一个完整恢复点另行保留，因此部分模型实际保留文件数超过4。',
             '旧稀疏历史候选不重新缩减；当前V10整个队列（含已完成G0）不移动，以免影响后续独立核验。',
             '源代码、日志、逐图预测、提交CSV、数据与当前训练状态不修改。未归档部分不足以释放全部模型空间，实际迁移字节以verification.json为准。', '',
             '恢复时按move_manifest.csv的source/destination逐文件复制回原路径，目标存在先核对SHA256，不覆盖不同文件。旧报告中的未保留权重路径需先恢复；表格与预测仍可直接查看。', '',
             '若确认不再需要，可手动删除本归档目录；删除后，已移走快照无法再回放，保留候选和恢复点仍在项目原位置。']
    (record_dir / '整理说明.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    shutil.copy2(record_dir / '整理说明.md', archive / '整理说明.md')
    print_event('staging_verified', **{key: result[key] for key in ('moved_files', 'moved_GiB', 'protected_weights_verified', 'archive')})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('plan', 'apply', 'verify'))
    parser.add_argument('--records', required=True)
    parser.add_argument('--archive')
    args = parser.parse_args()
    record_dir = Path(args.records).resolve()
    scoped(record_dir, ROOT / 'research')
    if args.command == 'plan':
        require(args.archive, 'Missing archive directory')
        plan(record_dir, Path(args.archive).resolve())
    elif args.command == 'apply':
        apply(record_dir)
    else:
        verify(record_dir)


if __name__ == '__main__':
    main()

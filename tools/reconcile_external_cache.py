import json
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]


def main():
    plan_path = ROOT / '.maintenance/cleanup_plan.json'
    plan = json.loads(plan_path.read_text(encoding='utf-8-sig'))
    relative = 'research/normalization_v20_20261205/cache'
    source = ROOT / relative
    target = source.resolve()
    if not source.is_junction() or not target.is_relative_to(Path('E:/tmp').resolve()):
        raise RuntimeError('Expected the already external cache junction under E:/tmp')
    if plan.get('preexisting_external'):
        raise RuntimeError('External storage has already been reconciled')
    selected = [item for item in plan['items'] if item['relative_path'] == relative]
    if len(selected) != 1:
        raise RuntimeError('Expected one planned external cache unit')
    record = {**selected[0], 'resolved_target': str(target), 'action': 'preserve_existing_external_storage', 'hashes_recomputed_this_cleanup': False}
    backup = ROOT / '.maintenance/cleanup_plan_initial.json'
    if backup.exists():
        raise FileExistsError(backup)
    shutil.copy2(plan_path, backup)
    plan['items'] = [item for item in plan['items'] if item['relative_path'] != relative]
    plan['files'] -= record['files']
    plan['bytes'] -= record['bytes']
    plan['preexisting_external'] = [record]
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    archive = Path(plan['archive_root'])
    (archive / 'preexisting_external_storage.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'already_external_logical_gib': record['bytes'] / 2 ** 30, 'remaining_move_units': len(plan['items']), 'planned_new_moved_logical_gib': plan['bytes'] / 2 ** 30, 'target_unchanged': str(target)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

import ast
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / '.maintenance'


def main():
    OUTPUT.mkdir(exist_ok=True)
    if (OUTPUT / 'inventory_before.json').exists():
        raise FileExistsError('Refusing to overwrite the pre-cleanup inventory')
    files = []
    folders = defaultdict(lambda: {'files': 0, 'bytes': 0})
    for path in ROOT.rglob('*'):
        if not path.is_file() or '.maintenance' in path.relative_to(ROOT).parts:
            continue
        relative = path.relative_to(ROOT).as_posix()
        size = path.stat().st_size
        files.append({'path': relative, 'bytes': size})
        parts = relative.split('/')
        for depth in range(1, min(3, len(parts))):
            folder = '/'.join(parts[:depth])
            folders[folder]['files'] += 1
            folders[folder]['bytes'] += size
    protected = {}
    manifest = ROOT / 'research/antigravity_review_20261207/pre_deliverables/evidence/来源与哈希清单.csv'
    with manifest.open(encoding='utf-8-sig', newline='') as stream:
        for item in csv.DictReader(stream):
            protected[item['path'].replace('\\', '/')] = item['sha256']
    imports = {}
    dependencies = Counter()
    for file in files:
        if not file['path'].endswith('.py') or file['path'].startswith(('.venv', 'runs/')):
            continue
        try:
            tree = ast.parse((ROOT / file['path']).read_text(encoding='utf-8-sig'))
        except (SyntaxError, UnicodeError):
            continue
        names = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.append(node.module)
        imports[file['path']] = sorted(set(names))
        dependencies.update(name.split('.')[0] for name in set(names))
    payload = {'root': str(ROOT), 'files': files, 'folders': folders, 'protected': protected, 'imports': imports, 'import_roots': dependencies}
    (OUTPUT / 'inventory_before.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'total_files': len(files), 'total_gib': round(sum(file['bytes'] for file in files) / 2 ** 30, 3), 'largest_folders': sorted(({'path': path, **values} for path, values in folders.items() if path.count('/') == 1), key=lambda item: item['bytes'], reverse=True)[:45], 'largest_files': sorted(files, key=lambda item: item['bytes'], reverse=True)[:25], 'import_roots': dependencies.most_common(45), 'protected_files': len(protected)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

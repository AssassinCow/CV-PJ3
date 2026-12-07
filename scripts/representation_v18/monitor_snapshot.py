import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from representation_v18 import common as shared


def main():
    status = shared.load(shared.STATE / 'status.json')
    result = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,power.draw', '--format=csv,noheader,nounits'],
                            capture_output=True, text=True, timeout=8, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    record = {'at': shared.timestamp(), 'status': status, 'GPU_utilization_memoryMiB_powerW': result.stdout.strip(), 'assistant_personally_checked': True}
    budget = shared.STATE / 'budget.json'
    if budget.exists():
        record['reserved_runs'] = len(shared.load(budget)['attempts'])
    name = status.get('name')
    if name and (shared.run_path(name) / 'history.json').exists():
        history = shared.load(shared.run_path(name) / 'history.json')
        record['completed_block'] = history[-1]['block']
        record['selection'] = history[-1]['selection']
        record['mean_recent_block_seconds'] = sum(row['seconds'] for row in history[-5:]) / len(history[-5:])
    record['completed_runs'] = [path.parent.name for path in (shared.ROOT / 'runs').glob('V18_*/result.json')]
    with (shared.STATE / 'assistant_monitor.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + '\n')
    print(json.dumps(record, ensure_ascii=False))


if __name__ == '__main__':
    main()

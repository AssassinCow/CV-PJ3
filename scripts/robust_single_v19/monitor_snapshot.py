import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

from robust_single_v19 import common as shared


def main():
    record = {'at': shared.timestamp(), 'assistant_personally_checked': True,
              'status': shared.load(shared.STATE / 'status.json')}
    probe = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=8, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    record['GPU_util_memoryMiB_powerW_temperature'] = probe.stdout.strip()
    record['completed_runs'] = sorted(path.parent.name.removeprefix('V19_') for path in (ROOT / 'runs').glob('V19_*/result.json'))
    name = record['status'].get('name')
    if name and (shared.run_path(name) / 'history.json').exists():
        history = shared.load(shared.run_path(name) / 'history.json')
        record['completed_block'] = history[-1]['block']
        record['selection'] = history[-1]['selection']
        record['mean_recent_block_seconds'] = sum(item['seconds'] for item in history[-5:]) / len(history[-5:])
    with (shared.STATE / 'assistant_monitor.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + '\n')
    print(json.dumps(record, ensure_ascii=False))


if __name__ == '__main__':
    main()

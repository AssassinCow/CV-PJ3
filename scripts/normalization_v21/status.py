import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from normalization_v21 import common as shared

def snapshot():
    path = shared.STATE / 'status.json'
    status = shared.load(path) if path.exists() else {'phase': 'not_started'}
    path = shared.STATE / 'budget.json'
    attempts = shared.load(path)['attempts'] if path.exists() else []
    runs, updates = [], 0
    for attempt in attempts:
        folder = shared.run_path(attempt['name'])
        history = shared.load(folder / 'history.json') if (folder / 'history.json').exists() else []
        result = shared.load(folder / 'result.json') if (folder / 'result.json').exists() else {}
        updates += result.get('updates', 0)
        last = history[-1] if history else None
        runs.append({'name': attempt['name'], 'completed': bool(result.get('completed')), 'last_block': last['block'] if last else 0,
                     'select_accuracy': last['selection']['accuracy'] if last else None,
                     'select_BCE': last['selection']['bce'] if last else None,
                     'train_BCE': last['train_BCE'] if last else None,
                     'last_block_seconds': last['seconds'] if last else None,
                     'data_wait_fraction': sum(row['data_wait_seconds'] for row in history) / max(sum(row['seconds'] for row in history), 1e-12) if history else None})
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)).stdout.strip()
    value = {'at': shared.timestamp(), 'active_assistant_check': True, 'status': status, 'runs': runs, 'completed_formal_updates': updates, 'GPU_util_memoryMiB_powerW_temperature': gpu}
    with (shared.STATE / 'assistant_monitor_log.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
    return value

if __name__ == '__main__':
    print(json.dumps(snapshot(), ensure_ascii=False, indent=2, allow_nan=False))

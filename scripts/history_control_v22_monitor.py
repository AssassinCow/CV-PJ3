from datetime import datetime
import json
from pathlib import Path
import statistics
import subprocess
from zoneinfo import ZoneInfo

import psutil


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/history_control_v22_20261206'


def read(path, default=None):
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.exists() else default


def main():
    status = read(STATE / 'status.json', {})
    budget = read(STATE / 'budget.json', {'attempts': []})
    attempts = budget.get('attempts', [])
    active = [row for row in attempts if row['status'] == 'running']
    name = status.get('name') or (active[-1]['name'] if active else None)
    history = read(ROOT / 'runs' / name / 'history.json', []) if name else []
    recent = history[-5:]
    elapsed = [row['seconds'] for row in recent if row['block'] != 1]
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,power.draw',
                          '--format=csv,noheader'], capture_output=True, text=True, timeout=10)
    completed_updates = sum(row.get('completed_updates', 0) for row in attempts)
    current_step = status.get('global_step')
    block = status.get('block')
    if name and block is None:
        checkpoints = list((ROOT / 'runs' / name / 'checkpoints/raw').glob('block*.pt'))
        if checkpoints:
            block = max(int(path.stem.removeprefix('block')) for path in checkpoints)
            current_step = block * 175
    memory = psutil.virtual_memory()
    result = {'at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
              'phase': status.get('phase'), 'name': name, 'block': block,
              'global_step': current_step, 'status_timestamp': status.get('at'),
              'accounted_formal_updates': completed_updates,
              'core_formal_budget': 29750, 'maximum_formal_budget': 43750,
              'engineering_updates': budget.get('engineering_updates', 0),
              'GPU_utilization_memory_power': gpu.stdout.strip(),
              'system_available_memory_GB': round(memory.available / 1024 ** 3, 2),
              'system_memory_percent': memory.percent,
              'recent_median_block_seconds': statistics.median(elapsed) if elapsed else None,
              'latest_development': history[-1]['selection'] if history else None,
              'recent_data_wait_seconds': [row.get('data_wait_seconds') for row in recent],
              'completed_runs': [row['name'] for row in attempts if row['status'] == 'completed'],
              'completion_file_exists': (STATE / 'completion.json').exists()}
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / 'assistant_monitor_checks.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(result, ensure_ascii=False) + '\n')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()

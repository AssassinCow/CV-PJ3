from datetime import datetime
import json
from pathlib import Path
import subprocess
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'research/hypotheses_v16_20261202'


def main():
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    phases, trajectories = {}, []
    for folder in ('domain_v15_20261202', 'hypotheses_v16_20261202'):
        path = ROOT / 'research' / folder / 'status.json'
        phases[folder] = json.loads(path.read_text(encoding='utf-8-sig')) if path.exists() else None
    for folder in sorted((ROOT / 'runs').glob('V1[56]_*_s17')):
        path = folder / 'history.json'
        if not path.exists():
            continue
        history = json.loads(path.read_text(encoding='utf-8-sig'))
        if not history:
            continue
        last = history[-1]
        trajectories.append({'run': folder.name, 'blocks': len(history), 'global_step': last['global_step'],
                             'selection_accuracy': last['selection']['accuracy'], 'selection_BCE': last['selection']['bce'],
                             'selection_AUC': last['selection']['auc'], 'completed': (folder / 'result.json').exists()})
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu', '--format=csv,noheader'],
                         text=True, capture_output=True, timeout=10, check=False)
    result = {'at': stamp, 'phases': phases, 'trajectories': trajectories, 'GPU': gpu.stdout.strip(),
              'assistant_explicit_check': True, 'EMA_enabled': False}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / 'assistant_latest_check.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    with (OUTPUT / 'assistant_checks.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(result, ensure_ascii=False) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

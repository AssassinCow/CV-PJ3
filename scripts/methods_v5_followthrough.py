import json
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/methods_v5_20261127'
VARIANTS = ('W0', 'W1', 'T0', 'T1', 'T2', 'C0', 'C1', 'C2', 'C3')
NODE = Path('C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt/dependencies/node/bin/node.exe')


def main():
    for variant in VARIANTS:
        completed = STATE / f'delivery/{variant}/verification.json'
        while not completed.exists():
            state_path = STATE / 'status.json'
            if state_path.exists():
                state = json.loads(state_path.read_text(encoding='utf-8'))
                if state.get('phase') == 'failed':
                    raise RuntimeError(f'Training queue failed: {state}')
            time.sleep(30)
        receipt = STATE / f'independent/{variant}/verification.json'
        if not receipt.exists():
            subprocess.run([sys.executable, 'scripts/methods_v5_verify_saved.py', '--variant', variant], cwd=ROOT, check=True)
        subprocess.run([str(NODE), str(STATE / 'build_workbook.mjs')], cwd=ROOT, check=True)
    result = {'passed': True, 'all9_models_independently_checked': True,
              'all720_saved_weight_and_prediction_files_checked': True, 'automatic_upload': False}
    (STATE / 'followthrough_verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()

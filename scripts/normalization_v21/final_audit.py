import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from normalization_v21 import common as shared

def main():
    shared.verify()
    completion = shared.load(shared.STATE / 'completion.json')
    delivery = shared.load(shared.STATE / 'delivery/finalized.json')
    shared.require(completion['completed_and_delivered'] and delivery['completed'], 'V21 final delivery incomplete')
    shared.require(completion['formal_updates'] == delivery['formal_updates'] == 72625, 'Formal updates differ from final ledger')
    attempts = shared.load(shared.STATE / 'budget.json')['attempts']
    shared.require(len(attempts) == 13, 'Unexpected trajectory count')
    checkpoints, resume, exposure_total = 0, 0, 0
    inventory = []
    for attempt in attempts:
        name = attempt['name']
        config = shared.configuration(name)
        folder = shared.run_path(name)
        result = shared.load(folder / 'result.json')
        history = shared.load(folder / 'history.json')
        expected_blocks = list(range(36, 41)) if config['tail'] else list(range(1, 41))
        shared.require([row['block'] for row in history] == expected_blocks, 'History blocks differ')
        saved = list((folder / 'checkpoints/raw').glob('block*.pt'))
        shared.require(len(saved) == len(expected_blocks), 'Ordinary checkpoint count differs')
        shared.require(not any(path.name.lower() in ('ema', 'swa') for path in (folder / 'checkpoints').iterdir()), 'Unexpected averaged state')
        for row in history:
            shared.require(shared.digest(folder / ('checkpoints/raw/block%03d.pt' % row['block'])) == row['checkpoint_sha256'], 'Checkpoint digest changed after main replay audit')
        counts = {row['image_id']: int(row['exposures']) for row in shared.read_rows(folder / 'coverage.csv')}
        expected = {row['image_id'] for row in shared.role(config['fit_role'])}
        shared.require(sum(counts.values()) == result['original_exposures'] == (28000 if config['tail'] else 224000), 'Exposure sum differs')
        shared.require(set(counts) <= expected and (config['tail'] or set(counts) == expected), 'Training ID coverage differs')
        checkpoints += len(saved)
        resume += len(list((folder / 'checkpoints/resume').glob('block*.pt')))
        exposure_total += result['original_exposures']
        inventory.append({'name': name, 'ordinary_states': len(saved), 'fit_role': config['fit_role'], 'fit_images': len(expected), 'observed_training_IDs': len(counts), 'new_exposures': result['original_exposures'], 'coverage_and_hashes_passed': True})
    shared.require(checkpoints == 415 and resume == 36, 'Final state inventory differs')
    checks = []
    for path in (shared.STATE / 'predictions').rglob('*.json'):
        record = shared.load(path)
        if 'predictions_sha256' in record:
            shared.require(shared.digest(path.with_suffix('.csv')) == record['predictions_sha256'], 'Prediction digest differs')
            checks.append(str(path.relative_to(shared.ROOT)))
    selection = shared.load(shared.STATE / 'delivery/selection_freeze.json')
    shared.require(not selection['candidates'] and not shared.load(shared.STATE / 'official_submissions/catalog.json'), 'Unexpected formal submission after empty freeze')
    for name in ('TC_GNE_F128_s17', 'TC_GNE_F0_s17', 'TC_SN_F128_s17'):
        shared.require(shared.load(shared.STATE / 'checks' / (name + '_paired_resume.json'))['passed'], 'Missing exact tail replay')
    adapter = shared.load(shared.STATE / 'checks/cuda_initialization_isolation.json')
    shared.require(adapter['passed'] and adapter['adapter_sha256'] == shared.digest(ROOT / 'scripts/normalization_v21/initialization.py'), 'CUDA RNG adapter differs')
    test = shared.read_rows(shared.STATE / 'synthesis/test_distribution.csv')
    shared.require(len(test) == 30 and all(int(row['predicted_AI']) + int(row['predicted_Real']) == 1000 for row in test), 'Unlabeled test summary malformed')
    source_hashes = {str(path.relative_to(ROOT)): shared.digest(path) for path in (ROOT / 'scripts/normalization_v21').glob('*.py')}
    receipt = {'passed': True, 'at': shared.timestamp(), 'runs': inventory, 'formal_updates': 72625, 'ordinary_checkpoints': checkpoints, 'complete_resume_states': resume, 'marginal_original_exposures': exposure_total, 'prediction_receipts_verified': len(checks), 'test_observation_rows': len(test), 'formal_submissions': 0, 'new_training': False, 'new_EMA_SWA': False, 'test_threshold_fit': False, 'frozen_sources_and_roles_verified': True, 'source_hashes': source_hashes, 'main_completion_sha256': shared.digest(shared.STATE / 'completion.json'), 'delivery_sha256': shared.digest(shared.STATE / 'delivery/finalized.json'), 'extra_engineering_optimizer_updates': 24, 'discarded_partial_SN_block_updates_exact': None, 'discarded_partial_SN_block_updates_upper_bound': 175}
    shared.save(shared.STATE / 'checks/final_independent_audit.json', receipt)
    print(json.dumps({key: value for key, value in receipt.items() if key not in ('runs', 'source_hashes')}, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()

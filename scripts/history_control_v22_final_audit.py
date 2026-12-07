from collections import Counter, defaultdict
from datetime import datetime
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/history_control_v22_20261206'


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    completion = load(STATE / 'completion.json')
    assert completion['completed']
    contract = load(STATE / 'contracts/training.json')
    for relative, expected in contract['source_hashes'].items():
        assert digest(ROOT / relative) == expected, relative
    progress = load(STATE / 'progress.json')['tasks']
    assert len(progress) == 13 and all(item['status'] in ('completed', 'skipped') for item in progress.values())
    assert progress['D_COMB17']['status'] == progress['D_CONFIRM29']['status'] == 'skipped'
    assert not load(STATE / 'decisions/NR.json')['eligible']
    assert not load(STATE / 'decisions/GE.json')['eligible']
    assert completion['schedule'] == 'OLD' and not completion['candidate_locally_promoted']
    assert completion['formal_updates'] == 29750 and completion['engineering_updates'] == 7
    budget = load(STATE / 'budget.json')
    assert sum(item['completed_updates'] for item in budget['attempts']) == 29750
    assert all(item['status'] == 'completed' for item in budget['attempts'])
    fit_ids = {row['image_id'] for row in read(STATE / 'roles/fit6800.csv')}
    template = [row['image_id'] for row in read(ROOT / 'data/versions/ai_detection_20261125/sample_submission.csv')]
    freeze = load(STATE / 'decisions/final_before_test.json')
    freeze_time = datetime.fromisoformat(freeze['at'])
    reports = []
    for attempt in budget['attempts']:
        name = attempt['name']
        folder = ROOT / 'runs' / name
        config = load(folder / 'config.json')
        tail = config['tail']
        assert config['seed'] in (17, 29) and not config['EMA']
        assert len(list((folder / 'checkpoints/raw').glob('block*.pt'))) == (5 if tail else 40)
        assert not [path for path in folder.rglob('*') if 'ema' in path.name.lower() or 'swa' in path.name.lower()]
        history = load(folder / 'history.json')
        assert len(history) == 40
        assert [row['block'] for row in history] == list(range(1, 41))
        assert all(row['global_step'] == row['block'] * 175 for row in history)
        checkpoint = torch.load(folder / 'checkpoints/raw/block040.pt', map_location='cpu', weights_only=False)
        last = torch.load(folder / 'last.pt', map_location='cpu', weights_only=False)
        assert checkpoint['kind'] == 'raw' and checkpoint['global_step'] == 7000
        assert {'model', 'optimizer', 'rng', 'loader_rng', 'sampler', 'history'} <= set(last)
        assert all(torch.equal(value, last['model'][key]) for key, value in checkpoint['model'].items())
        assert {'python', 'numpy', 'torch', 'cuda'} <= set(last['rng'])
        if name == 'V22_M_OLD_s17':
            old = torch.load(ROOT / 'runs/V16_F_S_s17/checkpoints/raw/block040.pt', map_location='cpu', weights_only=False)
            assert all(torch.equal(value, old['model'][key]) for key, value in checkpoint['model'].items())
        covered = Counter()
        exposure_count = 0
        for path in sorted((folder / 'exposure').glob('block*.csv')):
            rows = read(path)
            assert len(rows) == 5600
            by_batch = defaultdict(list)
            for row in rows:
                assert row['image_id'] in fit_ids and len(row['pixel_sha256']) == 64
                covered[row['image_id']] += 1
                by_batch[int(row['global_step'])].append(row)
                exposure_count += 1
            assert len(by_batch) == 175
            for step, batch in by_batch.items():
                assert Counter(row['label'] for row in batch) == {'0': 16, '1': 16}
                for label in ('0', '1'):
                    selected = [row for row in batch if row['label'] == label]
                    chains = Counter(row['chain'] for row in selected)
                    expected = {'direct': 10, 'pre': 3, 'mid': 3} if config['recipe'] == 'NR' else {'raw': 6, 'direct': 4, 'pre': 3, 'mid': 3}
                    assert chains == expected, (name, step, chains)
                    expected_high = 2 + [1, 1, 1, 1, 2][(step - 1) % 5] if config['recipe'] == 'NR' else 2
                    assert sum(row['condition'] == 'JPEG95' for row in selected) == expected_high
        assert exposure_count == (28000 if tail else 224000)
        if not tail:
            assert set(covered) == fit_ids
        for block in range(35, 41):
            path = folder / f'predictions/test1000/block{block:03d}.csv'
            rows = read(path)
            assert [row['image_id'] for row in rows] == template
            assert len(rows) == 1000 and {row['label'] for row in rows} == {'-1'}
            assert all(np.isfinite(float(row['logit'])) and int(row['prediction']) == int(float(row['logit']) >= 0) for row in rows)
            assert path.stat().st_mtime >= freeze_time.timestamp() - 1
        reports.append({'name': name, 'ordinary_block40_matches_complete_state': True,
                        'exposures': exposure_count, 'covered_images': len(covered), 'batch_quotas_verified': True,
                        'test_IDs_and_label_direction_verified': True, 'test_predictions_after_freeze': True})
    submissions = completion['submissions']
    for item in submissions:
        rows = read(ROOT / item['file'])
        assert list(rows[0]) == ['image_id', 'label']
        assert [row['image_id'] for row in rows] == template
        assert {row['label'] for row in rows} <= {'0', '1'}
        assert len(rows) == 1000 and digest(ROOT / item['file']) == item['sha256']
        prediction = read(ROOT / 'runs' / item['name'] / 'predictions/test1000/block040.csv')
        assert [row['label'] for row in rows] == [row['prediction'] for row in prediction]
    assert load(STATE / 'checks/seed17_block001_replay.json')['passed']
    for seed in (17, 29):
        assert load(STATE / f'checks/V22_M_OLD_s{seed}_tail_resume.json')['passed']
    result = {'passed': True, 'formal_updates': 29750, 'engineering_updates': 7,
              'all_13_tasks_resolved': True, 'frozen_source_files': len(contract['source_hashes']),
              'ordinary_checkpoints': 170, 'new_EMA_states': 0, 'run_audits': reports,
              'verified_submissions': len(submissions), 'external_accuracy_unknown': True,
              'script_sha256': digest(Path(__file__))}
    (STATE / 'independent_final_audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()

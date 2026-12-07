from collections import Counter
import gc
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import numpy as np
from scipy.stats import spearmanr
import torch

from representation_v18 import common as shared
from representation_v18.diagnostics import reference


def main():
    shared.verify()
    completion = shared.load(shared.STATE / 'completion.json')
    shared.require(completion['completed'], 'Queue incomplete')
    analysis_contract = shared.load(shared.STATE / 'analysis_contract.json')
    shared.require(all(shared.digest(shared.ROOT / path) == digest for path, digest in analysis_contract['source_hashes'].items()), 'Analysis source mismatch')
    tests = {row['image_id'] for row in shared.read_rows(shared.ROOT / 'research/competition_update_20261125/source_text/sample_submission.csv')}
    dev = {row['image_id'] for row in shared.role('dev1200')}
    checks, costs, stability_rows = [], [], []
    shared.setup()
    for name in completion['runs']:
        folder = shared.run_path(name)
        config = shared.load(folder / 'config.json')
        fit = {row['image_id'] for row in shared.role(config['fit_role'])}
        shared.require(not fit & (tests | dev), 'Training ownership mismatch')
        if config['transfer']:
            shared.require(not fit & {row['image_id'] for row in shared.role('target627')}, 'Target leakage')
        exposures = Counter()
        for path in sorted((folder / 'exposure').glob('block*.csv')):
            rows = shared.read_rows(path)
            shared.require(len(rows) == 5600 and Counter(row['label'] for row in rows) == {'0': 2800, '1': 2800}, 'Block class/exposure mismatch')
            exposures.update(row['image_id'] for row in rows)
        shared.require(set(exposures) == fit and sum(exposures.values()) == 224000, 'Coverage mismatch')
        weights = sorted((folder / 'checkpoints/raw').glob('block*.pt'))
        shared.require(len(weights) == 40, 'Missing per-block ordinary weights')
        for path in weights:
            checkpoint = torch.load(path, map_location='cpu', weights_only=False)
            shared.require(checkpoint['kind'] == 'raw' and 'ema' not in checkpoint and not config['EMA'], 'Nonordinary state found')
        selection = shared.load(shared.STATE / 'delivery' / name / 'selection_freeze.json')
        for item in selection['candidates']:
            block = item['block']
            model, path = reference(name, block)
            shared.require(shared.digest(path) == item['checkpoint_sha256'], 'Frozen checkpoint hash mismatch')
            values = shared.panel_predict(model, shared.role('select600'), ('A_raw',), {'audit': name, 'block': block})
            old = {row['image_id']: row for row in shared.numeric(shared.read_rows(folder / f'select/raw/block{block:03d}.csv'))}
            shared.require(max(abs(row['logit'] - old[row['image_id']]['logit']) for row in values) == 0, 'Independent candidate FP32 mismatch')
            del model
            shared.clear()
            gc.collect()
            torch.cuda.empty_cache()
        checks.append({'name': name, 'updates': 7000, 'fit_images': len(fit), 'exposures': sum(exposures.values()), 'ordinary_checkpoints': len(weights), 'candidate_replay_exact': True})
        history = shared.load(folder / 'history.json')
        costs.append({'name': name, 'training_and_inblock_eval_seconds': sum(row['seconds'] for row in history), 'data_wait_seconds': sum(row['data_wait_seconds'] for row in history)})
        summary_path = shared.STATE / 'test_distributions' / name / 'summary.csv'
        if summary_path.exists():
            records = shared.read_rows(summary_path)
            adjacent = [row for row in records if row.get('block_gap') == '1']
            stability_rows.append({'name': name, 'min_predicted_AI': min(int(row['predicted_AI']) for row in records), 'max_predicted_AI': max(int(row['predicted_AI']) for row in records),
                                   'mean_adjacent_flips': float(np.mean([int(row['flips']) for row in adjacent])), 'max_adjacent_flips': max(int(row['flips']) for row in adjacent), 'test_correctness_unknown': True})
    shared.table(shared.STATE / 'synthesis/independent_training_audit.csv', checks)
    shared.table(shared.STATE / 'synthesis/test_stability_by_run.csv', stability_rows)
    for item in completion['submissions']:
        path = shared.ROOT / item['path']
        shared.require(shared.digest(path) == item['sha256'], 'Submission hash mismatch')
        rows = shared.read_rows(path)
        template = shared.read_rows(shared.ROOT / 'research/competition_update_20261125/source_text/sample_submission.csv')
        shared.require(len(rows) == 1000 and [row['image_id'] for row in rows] == [row['image_id'] for row in template], 'Submission format/order mismatch')
        base = shared.numeric(shared.read_rows(shared.STATE / 'test_distributions' / item['name'] / f"block{item['block']:03d}.csv"))
        partner = {row['image_id']: row for row in shared.numeric(shared.read_rows(shared.ROOT / 'runs/P68_B0_s17/test/raw/epoch040.csv'))}
        expected = {row['image_id']: int((row['probability'] if item['system'] == 'single' else (row['probability'] + partner[row['image_id']]['probability']) / 2) >= .5) for row in base}
        shared.require(all(int(row['label']) == expected[row['image_id']] for row in rows), 'Submission arithmetic mismatch')
    plot_distributions(completion['runs'])
    result = {'passed': True, 'at': shared.timestamp(), 'runs': len(checks), 'formal_updates': sum(row['updates'] for row in checks), 'ordinary_only': True,
              'candidate_replays_exact': True, 'test_training': False, 'new_EMA_states': 0, 'submission_files': len(completion['submissions'])}
    shared.save(shared.STATE / 'final_independent_audit.json', result)
    shared.status('completed', final_audit_passed=True, runs=len(checks), formal_updates=result['formal_updates'])
    print(json.dumps(result))


def plot_distributions(names):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot
    mains = [name for name in names if not shared.specification(name)['transfer']]
    columns = 3
    figure, axes = pyplot.subplots((len(mains) + columns - 1) // columns, columns, figsize=(12, 3.1 * ((len(mains) + columns - 1) // columns)), layout='constrained', squeeze=False)
    for axis, name in zip(axes.flat, mains):
        rows = shared.read_rows(shared.STATE / 'test_distributions' / name / 'summary.csv')
        axis.plot([int(row['block']) for row in rows], [int(row['predicted_AI']) for row in rows], 'o', color='#0072B2', label='Predicted AI')
        axis.set(title=name, xlabel='175-update block', ylabel='Images', ylim=(0, 1000))
        axis.axhline(500, linestyle=':', color='gray', linewidth=.8)
        axis.legend()
    for axis in list(axes.flat)[len(mains):]:
        axis.set_visible(False)
    figure.suptitle('V18 unlabeled test counts; sampled checkpoints; accuracy unknown; no interpolation')
    figure.savefig(shared.STATE / 'figures/test_prediction_distributions.png', dpi=150)
    figure.savefig(shared.STATE / 'figures/test_prediction_distributions.pdf')
    pyplot.close(figure)


if __name__ == '__main__':
    main()

from datetime import datetime
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from robust_single_v19 import common as shared


def main():
    shared.verify()
    complete = shared.load(shared.STATE / 'completion.json')
    shared.require(shared.load(shared.STATE / 'delivery_complete.json')['passed'], 'Delivery incomplete')
    metric_map = {}
    for path in sorted((shared.STATE / 'decisions').glob('*_vs_*.json')):
        decision = shared.load(path)
        for record in decision['records']:
            key = (decision['candidate'], record['block'], decision['role'], decision['branch'], record['condition'])
            metric_map[key] = record['candidate']
    absolute = [{'name': name, 'block': block, 'role': role, 'branch': branch, 'condition': condition, **values}
                for (name, block, role, branch, condition), values in metric_map.items()]
    shared.table(shared.STATE / 'synthesis/fixed_state_metrics.csv', absolute)
    distributions = shared.read_rows(shared.STATE / 'synthesis/test_distribution_all.csv')
    distribution_map = {(row['name'], int(row['block'])): row for row in distributions}
    main_rows, costs, processing = [], [], []
    curves_path = shared.STATE / 'figures/fixed_processing_curves_all.pdf'
    with PdfPages(curves_path) as document:
        for name in complete['runs']:
            folder = shared.run_path(name)
            history = shared.load(folder / 'history.json')
            config = shared.load(folder / 'config.json')
            result = shared.load(folder / 'result.json')
            role = 'select600' if config['fold'] == 'F0' else 'holdout_' + config['fold'] + '_600'
            branches = ('native', 'encoded') if config['normalization'] == 'auxiliary' else ('native',)
            for branch in branches:
                for block in (35, 40):
                    raw = metric_map[(name, block, role, branch, 'A_raw')]
                    row = {'name': name, 'fold': config['fold'], 'role': role, 'branch': branch,
                           'block': block, 'raw_BA': raw['balanced_accuracy'], 'raw_BCE': raw['bce'],
                           'raw_AUC': raw['auc'], 'raw_real_recall': raw['real_recall'], 'raw_AI_recall': raw['AI_recall']}
                    for family, conditions in (('pressure', shared.PRESSURE), ('unseen', shared.UNSEEN), ('geometry', shared.GEOMETRY)):
                        for metric in ('auc', 'balanced_accuracy', 'real_recall', 'AI_recall', 'AI_recall_at_FPR5'):
                            row[family + '_' + metric] = float(np.mean([metric_map[(name, block, role, branch, condition)][metric] for condition in conditions]))
                    test = distribution_map.get((name, block))
                    row['test_predicted_AI'] = test['predicted_AI'] if test else None
                    row['test_accuracy'] = None
                    main_rows.append(row)
            seconds = sum(item['seconds'] for item in history)
            waiting = sum(item['data_wait_seconds'] for item in history)
            costs.append({'name': name, 'fold': config['fold'], 'seed': config['seed'], 'views': config['views'],
                          'updates': result['updates'], 'original_exposures': result['original_exposures'],
                          'view_exposures': result['view_exposures'], 'block_loop_seconds': seconds,
                          'data_wait_seconds': waiting, 'data_wait_share_of_block_loop': waiting / seconds,
                          'peak_cuda_MiB': max(item['peak_cuda_bytes'] for item in history) / 1024 ** 2,
                          'scope': 'Block loops include scheduled evaluation; post-training review and preflight excluded'})
            figure, axes = pyplot.subplots(1, 3, figsize=(13, 4), layout='constrained')
            for branch in branches:
                for family, conditions, color, marker in (
                        ('native', ('A_raw',), '#0072B2', 'o'),
                        ('pressure macro', shared.PRESSURE, '#D55E00', 's'),
                        ('unseen macro', shared.UNSEEN, '#009E73', '^')):
                    observed = [item for item in history if item['processing']]
                    for axis, metric in zip(axes, ('auc', 'balanced_accuracy', 'bce')):
                        values = []
                        for item in observed:
                            value = (item['branches'][branch][metric] if family == 'native' else
                                     float(np.mean([item['processing'][branch][condition][metric] for condition in conditions])))
                            values.append(value)
                            processing.append({'name': name, 'role': 'select600', 'block': item['block'],
                                               'branch': branch, 'family': family, 'metric': metric, 'value': value})
                        axis.plot([item['block'] for item in observed], values, color=color, marker=marker,
                                  linestyle='-' if branch == 'native' else '--', label=branch + ': ' + family)
            for axis, metric in zip(axes, ('AUC', 'Balanced accuracy', 'BCE')):
                axis.set(xlabel='175-update block; observed checkpoints only', ylabel=metric)
                axis.set_xticks([20, 30, 35, 40])
                if metric in ('AUC', 'Balanced accuracy'):
                    axis.set_ylim(0, 1.02)
                else:
                    axis.set_ylim(bottom=0)
                axis.legend(fontsize=7)
            figure.suptitle(name + '; select600; ordinary weights; unsmoothed')
            document.savefig(figure)
            figure.savefig(shared.STATE / 'figures' / (name + '_fixed_processing.png'), dpi=180)
            pyplot.close(figure)
    shared.table(shared.STATE / 'synthesis/main_single_model_table.csv', main_rows)
    shared.table(shared.STATE / 'synthesis/run_resource_ledger.csv', costs)
    shared.table(shared.STATE / 'synthesis/fixed_processing_curve_data.csv', processing)
    stability = []
    for name in sorted({row['name'] for row in distributions}):
        rows = [row for row in distributions if row['name'] == name and 31 <= int(row['block']) <= 40]
        adjacent = [row for row in rows if int(row['block']) >= 32 and int(row['block_gap']) == 1]
        stability.append({'name': name, 'observed_blocks': '31-40', 'AI_min': min(int(row['predicted_AI']) for row in rows),
                          'AI_max': max(int(row['predicted_AI']) for row in rows), 'one_block_transitions': len(adjacent),
                          'flips_mean': float(np.mean([int(row['flips']) for row in adjacent])),
                          'flips_max': max(int(row['flips']) for row in adjacent),
                          'spearman_median': float(np.median([float(row['rank_spearman']) for row in adjacent])),
                          'accuracy_available': False})
    shared.table(shared.STATE / 'synthesis/test_stability_31_40.csv', stability)
    events = [json.loads(line) for line in (shared.STATE / 'events.jsonl').read_text(encoding='utf-8').splitlines()]
    starts = [datetime.fromisoformat(item['at']) for item in events if item['event'] == 'training_started']
    ending = datetime.fromisoformat(shared.load(shared.STATE / 'delivery_complete.json')['at'])
    shared.save(shared.STATE / 'synthesis/post_delivery_checks.json', {
        'passed': True, 'runs': len(costs), 'formal_updates': sum(row['updates'] for row in costs),
        'ordinary_light_checkpoints': 40 * len(costs), 'discarded_preflight_updates': 96,
        'wall_hours_first_formal_start_to_delivery': (ending - min(starts)).total_seconds() / 3600,
        'summed_block_loop_hours': sum(row['block_loop_seconds'] for row in costs) / 3600,
        'additional_optimizer_updates': 0, 'test_labels_used': False,
        'source_sha256': shared.digest(Path(__file__)), 'at': shared.timestamp()})


if __name__ == '__main__':
    main()

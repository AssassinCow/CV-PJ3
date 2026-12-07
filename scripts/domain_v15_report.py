import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/domain_v15_20261202'
OUTPUT = STATE / 'synthesis'
CORE = ('B0', 'FR18', 'V14_H1_35', 'V14_P1_38', 'V14_C1_31', 'V13_S1_35')
CONDITIONS = ('A_raw', 'A_scale', 'A_J444', 'A_J420', 'A_pre444', 'A_pre420', 'A_mid444', 'A_mid420', 'A_chroma')


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def table(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def timestamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def snapshot():
    status = load(STATE / 'status.json')
    histories = []
    for folder in sorted((ROOT / 'runs').glob('V15_*_s17')):
        path = folder / 'history.json'
        if not path.exists():
            continue
        history = load(path)
        if not history:
            continue
        last = history[-1]
        best = min(history, key=lambda row: row['selection']['bce'])
        recent = history[-5:]
        histories.append({'run': folder.name, 'completed_blocks': len(history), 'last_block': last['block'],
                          'global_step': last['global_step'], 'native_accuracy': last['selection']['accuracy'],
                          'native_BCE': last['selection']['bce'], 'native_AUC': last['selection']['auc'],
                          'BCE_best_block_so_far': best['block'], 'last5_mean_seconds': sum(row['seconds'] for row in recent) / len(recent),
                          'completed': (folder / 'result.json').exists()})
    command = ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu', '--format=csv,noheader']
    gpu = subprocess.run(command, text=True, capture_output=True, check=False)
    result = {'at': timestamp(), 'status': status, 'runs': histories, 'GPU': gpu.stdout.strip(),
              'assistant_explicit_check': True, 'EMA_enabled': False}
    write(OUTPUT / 'assistant_latest_check.json', result)
    with (OUTPUT / 'assistant_checks.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


def stage_a():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot
    import numpy as np
    rows = read(STATE / 'stage_A/summary.csv')
    lookup = {(row['asset'], row['condition']): row for row in rows}
    contrasts = []
    for asset in CORE:
        for first, second in [('A_raw', 'A_scale'), ('A_J444', 'A_J420'), ('A_pre444', 'A_pre420'),
                              ('A_mid444', 'A_mid420'), ('A_scale', 'A_pre420'), ('A_scale', 'A_mid420')]:
            before, after = lookup[asset, first], lookup[asset, second]
            contrasts.append({'asset': asset, 'before': first, 'after': second, 'images': int(before['images']),
                              **{key + '_change': float(after[key]) - float(before[key])
                                 for key in ('auc', 'balanced_accuracy', 'real_recall', 'AI_recall', 'bce')}})
    table(OUTPUT / 'stage_A_contrasts.csv', contrasts)
    complementarity = []
    for asset in ('F1', 'FRB26', 'W0_8', 'W0_25', 'V13_R2_39'):
        for condition in ('A_raw', 'A_pre420', 'A_mid420'):
            available = list((STATE / 'reference' / asset).glob('*/' + condition + '.csv'))
            if not available:
                continue
            expert = read(available[0])
            identities = {row['image_id'] for row in expert}
            references = []
            for reference in ('B0', 'FR18'):
                path = next((STATE / 'reference' / reference).glob('*/' + condition + '.csv'))
                references.append({row['image_id']: row for row in read(path)})
                if not identities <= set(references[-1]):
                    raise ValueError('Old-asset diagnostic ID mismatch')
            counters = dict(both_correct=0, both_wrong=0, reference_wrong_expert_correct=0, reference_correct_expert_wrong=0)
            for row in expert:
                identity, label = row['image_id'], int(row['label'])
                probability = sum(float(values[identity]['probability']) for values in references) / 2
                reference_correct = int(probability >= .5) == label
                expert_correct = int(float(row['logit']) >= 0) == label
                key = 'both_correct' if reference_correct and expert_correct else 'both_wrong' if not reference_correct and not expert_correct else 'reference_wrong_expert_correct' if expert_correct else 'reference_correct_expert_wrong'
                counters[key] += 1
            complementarity.append({'asset': asset, 'condition': condition, 'images': len(expert), **counters,
                                    'reference': 'S784 fixed probability mean', 'error_complementarity_does_not_prove_fusion_gain': True})
    table(OUTPUT / 'old_asset_error_complementarity.csv', complementarity)
    with pyplot.rc_context({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42}):
        figure, axes = pyplot.subplots(2, 1, figsize=(11, 6.8), layout='constrained')
        values = np.array([[float(lookup[asset, condition]['auc']) for condition in CONDITIONS] for asset in CORE])
        image = axes[0].imshow(values, vmin=.5, vmax=1, cmap='cividis', aspect='auto')
        figure.colorbar(image, ax=axes[0], label='AUC')
        axes[0].set(title='AUC on the same 256 development images (128 per class)', yticks=range(len(CORE)), yticklabels=CORE)
        axes[0].set_xticks(range(len(CONDITIONS)), CONDITIONS, rotation=20, ha='right')
        for row_index, asset in enumerate(CORE):
            for column_index, condition in enumerate(CONDITIONS):
                value = values[row_index, column_index]
                axes[0].text(column_index, row_index, f'{value:.3f}', ha='center', va='center', color='black' if value > .8 else 'white')
        values = np.array([[float(lookup[asset, condition]['common_drift']) for condition in CONDITIONS] for asset in CORE])
        limit = float(abs(values).max())
        image = axes[1].imshow(values, vmin=-limit, vmax=limit, cmap='RdBu_r', aspect='auto')
        figure.colorbar(image, ax=axes[1], label='Mean class logit drift')
        axes[1].set(title='Common drift relative to each model\'s raw input; logit scales differ between models', yticks=range(len(CORE)), yticklabels=CORE)
        axes[1].set_xticks(range(len(CONDITIONS)), CONDITIONS, rotation=20, ha='right')
        for row_index, asset in enumerate(CORE):
            for column_index, condition in enumerate(CONDITIONS):
                value = values[row_index, column_index]
                axes[1].text(column_index, row_index, f'{value:+.2f}', ha='center', va='center', color='white' if abs(value) > limit * .6 else 'black')
        figure.suptitle('V15 stage A: processing changes ranking and score position; no competition labels')
        figure.savefig(OUTPUT / 'stage_A_mechanisms.png', dpi=120)
        figure.savefig(OUTPUT / 'stage_A_mechanisms.pdf')
        pyplot.close(figure)
    write(OUTPUT / 'stage_A_figure_provenance.json', {'source': str((STATE / 'stage_A/summary.csv').relative_to(ROOT)),
          'source_sha256': digest(STATE / 'stage_A/summary.csv'), 'processing': 'No smoothing; values as recorded; fixed color limits',
          'sampling_unit': 'image; conditions are paired; six models are not independent replicates',
          'uncertainty': 'Descriptive values only; no uncertainty interval shown', 'missing_assets': load(STATE / 'stage_A/result.json')['missing_optional_assets'],
          'audience': 'Internal research review; provisional general figure', 'at': timestamp()})


def decision_map():
    rows = []
    for path in sorted((STATE / 'decisions').glob('*_vs_*.json')):
        result = load(path)
        rows.append({'candidate': result['candidate'], 'parent': result['parent'],
                     'verdict': '保留为下一阶段候选' if result['continue'] else '本轮不追加迁移',
                     'mechanism_supported': result['mechanism_supported'], 'system_supported': result['system_supported'],
                     'processing_mean_AUC_change': result['processing_mean_AUC_change'],
                     'native_mean_BA_change': result['native_mean_BA_change'],
                     'native_worst_class_mean_recall_change': result['native_worst_class_mean_recall_change'],
                     'single_seed': True, 'competition_gain': 'UNKNOWN', 'evidence': str(path.relative_to(ROOT))})
    table(OUTPUT / 'parameter_effect_map.csv', rows)
    ledger = []
    for folder in sorted((ROOT / 'runs').glob('V15_*_s17')):
        path = folder / 'history.json'
        if not path.exists():
            continue
        history = load(path)
        ledger.append({'run': folder.name, 'completed_blocks': len(history), 'formal_updates': len(history) * 175,
                       'original_exposures': len(history) * 5600, 'logged_block_seconds': sum(row['seconds'] for row in history),
                       'peak_cuda_bytes': max((row['peak_cuda_bytes'] for row in history), default=0),
                       'completed': (folder / 'result.json').exists(), 'EMA_updates': 0})
    table(OUTPUT / 'training_costs.csv', ledger)
    write(OUTPUT / 'cost_scope.json', {'logged_block_seconds_include': ['training', 'block development evaluation', 'ordinary checkpoint save'],
          'excluded_from_block_seconds': ['preflight', 'stage A', 'post-training replay', 'calibration', 'transfer diagnostics', 'final test inference'],
          'stage_A_seconds': load(STATE / 'stage_A/result.json')['seconds'],
          'discarded_preflight_updates': load(STATE / 'checks/training_preflight.json')['discarded_optimizer_updates'],
          'formal_updates_completed': sum(row['formal_updates'] for row in ledger),
          'wall_time_is_not_GPU_compute_time': True, 'at': timestamp()})


def test_comparisons():
    summaries, changes = [], []
    for folder in sorted((STATE / 'delivery').glob('*')):
        paths = sorted(folder.glob('raw_block*/test_predictions.csv'))
        predictions = {}
        for path in paths:
            rows = read(path)
            identities = [row['image_id'] for row in rows]
            if len(rows) != 1000 or len(set(identities)) != 1000:
                raise ValueError('Invalid test IDs: ' + str(path))
            predicted = {row['image_id']: int(float(row['probability']) >= .5) for row in rows}
            predictions[path.parent.name] = predicted
            summaries.append({'variant': folder.name, 'checkpoint': path.parent.name, 'images': len(rows),
                              'predicted_AI': sum(predicted.values()), 'predicted_real': len(rows) - sum(predicted.values()),
                              'sha256': digest(path), 'competition_accuracy': 'UNKNOWN'})
        names = sorted(predictions)
        for first_index, first in enumerate(names):
            for second in names[first_index + 1:]:
                before, after = predictions[first], predictions[second]
                if set(before) != set(after):
                    raise ValueError('Compared test ID sets differ')
                to_AI = sum(before[identity] == 0 and after[identity] == 1 for identity in before)
                to_real = sum(before[identity] == 1 and after[identity] == 0 for identity in before)
                changes.append({'variant': folder.name, 'first': first, 'second': second, 'real_to_AI': to_AI,
                                'AI_to_real': to_real, 'total_changes': to_AI + to_real,
                                'net_AI_change': to_AI - to_real, 'spacing': 'Frozen candidates; unequal block gaps'})
    table(OUTPUT / 'test_distribution.csv', summaries)
    table(OUTPUT / 'test_bidirectional_changes.csv', changes)


def final_audit():
    if not (STATE / 'completion.json').exists():
        raise ValueError('Queue has not completed')
    template = read(ROOT / 'data/versions/ai_detection_20261125/sample_submission.csv')
    expected = [row['image_id'] for row in template]
    receipts = []
    for path in sorted(STATE.rglob('submission_V15_*.csv')):
        rows = read(path)
        if len(rows) != 1000 or [row['image_id'] for row in rows] != expected or any(row['label'] not in ('0', '1') for row in rows):
            raise ValueError('Invalid official submission: ' + str(path))
        receipts.append({'file': str(path.relative_to(ROOT)), 'sha256': digest(path), 'rows': len(rows),
                         'predicted_AI': sum(int(row['label']) for row in rows)})
    write(OUTPUT / 'final_submission_audit.json', {'passed': True, 'submissions': receipts, 'at': timestamp(),
          'official_template_sha256': digest(ROOT / 'data/versions/ai_detection_20261125/sample_submission.csv'),
          'competition_upload_performed': False})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['snapshot', 'A', 'summary', 'final'])
    arguments = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if arguments.command == 'snapshot':
        snapshot()
    elif arguments.command == 'A':
        stage_a()
    else:
        decision_map()
        test_comparisons()
        if arguments.command == 'final':
            final_audit()
        print(json.dumps({'completed': arguments.command, 'output': str(OUTPUT), 'at': timestamp()}, ensure_ascii=False))


if __name__ == '__main__':
    main()

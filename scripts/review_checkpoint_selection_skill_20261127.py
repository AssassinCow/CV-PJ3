import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'research/checkpoint_selection_skill_20261127'
SKILL = Path('C:/Users/LZX/.codex/skills/pj3-checkpoint-selection-temp')
RUNS = {
    'GJ': 'NX3R1_GJ_nprGN32_native512_J0_micro8_s17',
    'SJ': 'NX3_SJ_nprBN_native512_scaleonly_s17',
    'LJ': 'NX3_LJ_nprBN_native512_J0_earlyLR_s17',
    'FR': 'AM1R1_FR_ferretnet_S_median3_native512_J0_s17',
    'MR': 'AM1R1_MR_mambaout_femto_native512_J0_s17',
}


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    candidates = []
    for method in RUNS:
        run = ROOT / 'runs' / RUNS[method]
        records = {row['epoch']: row for row in
                   [json.loads(line) for line in (run / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()]}
        selection = json.loads((run / 'selection.json').read_text(encoding='utf-8'))
        epochs = {selection['best_native']['epoch']: ['native_min_bce']}
        epochs.setdefault(selection['best_boundary']['epoch'], []).append('registered_boundary_min_bce')
        epochs.setdefault(20, []).append('fixed_epoch_control')
        if method == 'GJ':
            epochs.setdefault(35, []).append('measured_incumbent')
        if method in ('GJ', 'SJ', 'LJ'):
            manifest = read_csv(ROOT / 'research/next_round_v3_20261126' / f'checkpoint_manifest_{method}.csv')
        else:
            manifest = read_csv(ROOT / 'research/architecture_methods_v1_20261126' / f'checkpoint_manifest_{method}.csv')
        for epoch, roles in sorted(epochs.items()):
            if method in ('MR', 'FR'):
                base = ROOT / 'research/architecture_methods_v1_20261126/test_distribution_all_epochs' / method / f'epoch{epoch:03d}'
            else:
                base = ROOT / 'research/next_round_v3_20261126/delivery' / method / 'all_epochs' / f'epoch{epoch:03d}'
            entry = next(row for row in manifest if int(row['epoch']) == epoch)
            receipt = json.loads((base / 'verification.json').read_text(encoding='utf-8'))
            conditions = records[epoch]['conditions']
            candidate = {
                'id': f'{method}{epoch}', 'run_id': RUNS[method], 'epoch': epoch, 'roles': roles,
                'checkpoint': entry['path'], 'checkpoint_sha256': entry['sha256'],
                'predictions_csv': str((base / 'test_predictions.csv').relative_to(ROOT)),
                'predictions_sha256': receipt['predictions_sha256'], 'threshold': 0.5,
                'development': records[epoch]['dev'],
                'conditions': {name: values for name, values in conditions.items() if name in
                               ('JPEG85', 'resize_075_then_JPEG85_then_restore')},
            }
            candidates.append(candidate)
    data = {
        'project_root': str(ROOT), 'goal': {'accuracy': '0.744', 'comparison': 'strictly_greater'},
        'scoring': {'metric': 'accuracy', 'all_submission_rows_scored': True,
                    'count_information_allowed': True, 'ai_count': 500, 'prior_verified': False,
                    'evidence': 'Conditional full1000 assumption; archived Accuracy definition and user all-real0.5; public subset not independently checked'},
        'template_csv': 'data/versions/ai_detection_20261125/sample_submission.csv',
        'candidates': candidates,
    }
    source = OUTPUT / 'historical_audit_input.json'
    source.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    result_path = OUTPUT / 'historical_audit_result.json'
    subprocess.run([sys.executable, '-X', 'utf8', str(SKILL / 'scripts/audit_candidates.py'),
                    '--input', str(source), '--output', str(result_path)], check=True)
    result = json.loads(result_path.read_text(encoding='utf-8'))
    if any(row['status'] != 'eligible' for row in result['candidates']):
        raise ValueError('Unexpected identity issue in historical candidates')
    by_id = {row['id']: row for row in result['candidates']}
    if 'native_min_bce' not in by_id['GJ34']['roles']:
        raise ValueError('Coverage omitted GJ34 native optimum')
    if by_id['MR15']['count_bounds']['goal_possible_under_assumptions']:
        raise ValueError('MR15 count ceiling failed to expose limitation')
    if by_id['MR15']['hard_exclusion_by_verified_bound']:
        raise ValueError('Conditional bound was incorrectly treated as verified scoring fact')
    if by_id['GJ35']['count_bounds']['maximum_accuracy'] >= by_id['LJ20']['count_bounds']['maximum_accuracy']:
        raise ValueError('Count bound test fixture inconsistent')
    if result['ranking'] != 'not automated; inspect curve context, candidate-role coverage and comparable conditions':
        raise ValueError('Audit unexpectedly ranks by count bound')
    if by_id['GJ35']['development']['bce'] <= by_id['GJ34']['development']['bce']:
        raise ValueError('GJ minimum-BCE coverage evidence inconsistent')
    evidence = {
        'passed': True, 'historical_candidates_audited': len(candidates),
        'all_hashes_and_prediction_ID_checks_passed': True,
        'native_optimum_GJ34_included': True, 'MR_count_ceiling_and_scope_caveat_preserved': True,
        'no_ranking_by_balance_or_bound': True,
        'new_training_inference_or_submission': False,
        'input_sha256': sha256(source), 'output_sha256': sha256(result_path),
        'skill_files_sha256': {str(path.relative_to(SKILL)): sha256(path) for path in SKILL.rglob('*')
                              if path.is_file() and '__pycache__' not in path.parts},
        'limitations': 'Identity/count audit and manual historical decision review; not an independent test of future leaderboard selection performance',
    }
    (OUTPUT / 'skill_review.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'passed': True, 'historical_candidates': len(candidates),
                      'GJ34_coverage_verified': True, 'test_scores_not_predicted': True}))


if __name__ == '__main__':
    main()

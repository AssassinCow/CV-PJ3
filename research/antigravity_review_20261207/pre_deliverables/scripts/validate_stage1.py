import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
DESTINATION = Path(__file__).resolve().parents[1]
EVIDENCE = DESTINATION / 'evidence'


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    ranked = [0.] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        for position in order[start:end]:
            ranked[position] = (start + 1 + end) / 2
        start = end
    return ranked


def correlation(first, second):
    first_ranks, second_ranks = ranks(first), ranks(second)
    center = (len(first) + 1) / 2
    numerator = sum((left - center) * (right - center) for left, right in zip(first_ranks, second_ranks))
    denominator = math.sqrt(sum((value - center) ** 2 for value in first_ranks)
                            * sum((value - center) ** 2 for value in second_ranks))
    return numerator / denominator


def main():
    models = read_csv(EVIDENCE / '关键指标底账.csv')
    claims = read_csv(EVIDENCE / '主张与证据映射.csv')
    manifest = read_csv(EVIDENCE / '来源与哈希清单.csv')
    calculated = json.loads((EVIDENCE / '阶段1实算记录.json').read_text(encoding='utf-8'))
    require(len(models) == 26 and len({row['model_id'] for row in models}) == 26, 'Candidate ledger count or duplicates')
    require(len(claims) == 26 and len({row['claim_id'] for row in claims}) == 26, 'Claim count or duplicates')
    require(all(None not in row and all(value is not None for value in row.values()) for row in models + claims), 'Malformed CSV')
    source_paths = {row['path'] for row in manifest}
    for source in manifest:
        require(digest(ROOT / source['path']) == source['sha256'], 'Protected source changed: ' + source['path'])
    for claim in claims:
        for source in claim['evidence_sources'].split(';'):
            relative = source.split('::', 1)[0].replace('\\', '/')
            require(relative in source_paths, 'Unregistered claim source: ' + relative)
    checkpoints = [row for row in models if row.get('checkpoint')]
    require(len(checkpoints) == 24, 'Checkpoint count')
    require(all(row['checkpoint_exists'] == 'True' and row['checkpoint_hash_matches_registry'] == 'True'
                for row in checkpoints), 'Checkpoint identity mismatch')
    require(not calculated['checkpoint_hash_mismatches'] and not calculated['missing_checkpoints'], 'Metadata mismatch')
    scored = [row for row in models if row['model_scope'] == 'single' and row['reported_external_accuracy']]
    require(len(scored) == 20, 'Scored single model count')
    require(max(float(row['reported_external_accuracy']) for row in scored) == .773, 'Historical selected best differs')
    pending = [row for row in models if row['external_score_status'] == 'pending']
    require(len(pending) == 3 and all(not row['reported_external_accuracy'] for row in pending), 'Pending scores changed')
    require(all(row['score_independently_fetched_this_stage'] == 'False' for row in models), 'Provenance falsely upgraded')
    lookup = {row['model_id']: row for row in models}
    require(int(lookup['FS40']['deployment_parameter_elements']) == 126289, 'FS parameters')
    require(int(lookup['AE_E40']['checkpoint_saved_parameter_elements']) == 128305, 'AuxBN checkpoint parameters')
    require(int(lookup['AE_E40']['deployment_parameter_elements']) == 126289, 'AuxBN deployed parameters')
    require(lookup['NEW1_e132']['reported_external_accuracy'] == '', 'Bound mistaken for observed accuracy')
    submitted = [row for row in models if row.get('submission')]
    require(all(row['submission_hash_verified'] == 'True' for row in submitted), 'Submission hash mismatch')
    rows = read_csv(ROOT / 'research/history_control_v22_20261206/retrospective_panel_audit.csv')
    rows = [row for row in rows if row['include_correlation'] == 'True']
    require(len(rows) == 13, 'Correlation population differs')
    for metric in ('core_balanced_accuracy', 'core_auc'):
        observed = correlation([float(row[metric]) for row in rows], [float(row['reported_score']) for row in rows])
        require(abs(observed - calculated['correlations'][metric]) < 1e-12, 'Independent correlation arithmetic mismatch')
    roles = calculated['roles']
    require(roles['fit_dev_overlap'] == roles['select_cal_overlap'] == roles['fit_test_overlap'] == 0, 'Role overlap')
    require(roles['select_union_cal_equals_dev'] and roles['fit_plus_dev'] == 8000, 'Role union mismatch')
    require(calculated['training_steps_executed'] == calculated['model_forward_calls'] == calculated['test_images_opened'] == 0,
            'Scope changed')
    require(not list(DESTINATION.rglob('*.pptx')), 'Slide creation started before stage2')
    require(not (DESTINATION / '02_逐页故事板与配速.md').exists(), 'Stage2 unexpectedly started')
    outputs = [DESTINATION / '01_汇报定位与证据审计.md', *EVIDENCE.glob('*.csv'), EVIDENCE / '阶段1实算记录.json',
               DESTINATION / 'scripts/collect_stage1.py', Path(__file__)]
    audit = {'passed': True, 'at': datetime.now(timezone(timedelta(hours=8))).isoformat(),
             'stage': 1, 'candidate_records': len(models), 'reported_single_models': len(scored), 'pending_scores': len(pending),
             'claim_records': len(claims), 'checkpoint_hashes_rechecked': len(checkpoints),
             'submission_hashes_rechecked': len(submitted), 'protected_source_hashes_rechecked': len(manifest),
             'all_claim_sources_registered': True, 'correlations_recomputed_independently': True,
             'source_files_unchanged': True, 'training_updates': 0, 'new_model_inference': False,
             'external_scores_independently_verified': False, 'official_Pre_rubric_verified': False,
             'PPT_created': False, 'stage2_started': False,
             'artifact_sha256': {str(path.relative_to(DESTINATION)).replace('\\', '/'): digest(path) for path in outputs}}
    (EVIDENCE / '阶段1验收.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    status = {'stage1': 'completed', 'stage2': 'not_started', 'stop_reason': 'user requested stage1 only',
              'audit': 'evidence/阶段1验收.json', 'report': '01_汇报定位与证据审计.md',
              'next_deliverable': '10+4 page storyboard and timing outline; separate stage2',
              'open_items': ['original external score provenance', 'three pending external scores',
                             'teacher original Pre requirements', 'timing benchmark measurement scope'], 'at': audit['at']}
    (DESTINATION / '阶段状态.json').write_text(json.dumps(status, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in audit.items() if key != 'artifact_sha256'}, ensure_ascii=False))


if __name__ == '__main__':
    main()

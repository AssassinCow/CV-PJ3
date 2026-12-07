import hashlib
import json
from datetime import datetime
from itertools import combinations
from pathlib import Path
from zoneinfo import ZoneInfo
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
V20 = ROOT / 'research/normalization_v20_20261205'
V21 = ROOT / 'research/normalization_v21_20261206'
OUTPUT = ROOT / 'research/evidence_submissions_20261206'
UNSEEN = tuple('U' + str(number) for number in range(1, 7))
INPUT_HASHES = {}

CANDIDATES = (
    ('01_GN', V20, 'GN_F0_s17', 'native', 'runs/V20_GN_F0_s17/checkpoints/raw/block040.pt', 'GN相对已测FS：无批统计的单模型效果'),
    ('02_GNE', V21, 'GNE_F0_s17', 'native', 'runs/V21_GNE_F0_s17/checkpoints/raw/block040.pt', 'GNE相对GN：41参数绝对能量头的完整训练增量'),
    ('03_AE_E', V20, 'AE_F0', 'encoded', 'runs/V19_P01_s17/checkpoints/raw/block040.pt', '训练期AuxBN，推理固定encoded分支'),
    ('04_FS_RE', V20, 'FS_F0_R_E', 'native', 'research/normalization_v20_20261205/derived/FS_F0_R_E/block040.pt', '已测FS仅更换静态BN统计：推理统计域的作用'),
    ('05_TC_GNE', V21, 'TC_GNE_F0_s17', 'native', 'runs/V21_TC_GNE_F0_s17/checkpoints/raw/block040.pt', '同b35完整状态：尾段退火相对原GNE的单模型效果'),
)


def digest(path):
    result = hashlib.sha256(path.read_bytes()).hexdigest()
    INPUT_HASHES[str(path.relative_to(ROOT))] = result
    return result


def load_json(path):
    digest(path)
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_frame(path):
    digest(path)
    return pd.read_csv(path)


def write_frame(name, records):
    frame = records if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
    destination = OUTPUT / name
    frame.to_csv(destination, index=False, encoding='utf-8-sig')
    return destination


def saved_prediction(state, name, role, branch='native'):
    folder = state / 'predictions' / name / 'block040' / role / branch
    conditions = ('A_raw',) if role == 'test1000' else ('A_raw',) + UNSEEN
    token = hashlib.sha256('|'.join(conditions).encode()).hexdigest()[:12]
    path = folder / (token + '.csv')
    frame = read_frame(path)
    receipt = load_json(path.with_suffix('.json'))
    assert INPUT_HASHES[str(path.relative_to(ROOT))] == receipt['predictions_sha256']
    assert receipt['branch'] == branch and receipt['FP32'] is True
    assert digest(state / 'roles' / (role + '.csv')) == receipt['role_sha256']
    assert not frame.duplicated(['image_id', 'condition']).any()
    assert np.isfinite(frame.logit).all()
    if role == 'test1000':
        assert set(frame.label) == {-1}
        assert set(frame.condition) <= {'raw', 'A_raw'}
    else:
        assert set(conditions) == set(frame.condition)
        assert set(frame.label) == {0, 1}
    assert ((frame.logit >= 0).astype(int) == frame.prediction).all()
    assert np.allclose(frame.probability, 1 / (1 + np.exp(-frame.logit)), atol=1e-12, rtol=1e-10)
    return frame, receipt, path


def metric_rows(frame, name):
    records = []
    for condition, group in frame.groupby('condition', sort=False):
        real = group.label.eq(0)
        ai = group.label.eq(1)
        real_recall = group.loc[real, 'prediction'].eq(0).mean()
        ai_recall = group.loc[ai, 'prediction'].eq(1).mean()
        records.append({'name': name, 'condition': condition, 'images': len(group),
                        'AUC': roc_auc_score(group.label, group.logit),
                        'BA': (real_recall + ai_recall) / 2,
                        'real_recall': real_recall, 'AI_recall': ai_recall,
                        'BCE': np.mean(np.logaddexp(0, group.logit) - group.label * group.logit)})
    processed = [record for record in records if record['condition'] in UNSEEN]
    records.append({'name': name, 'condition': 'U_macro', 'images': 600,
                    **{key: np.mean([record[key] for record in processed]) for key in ('AUC', 'BA', 'real_recall', 'AI_recall', 'BCE')}})
    return records


def complementarity():
    records = []
    for fold in ('F1024', 'F128'):
        role = 'holdout_' + fold + '_600'
        configurations = {
            'FS': (V20, 'FS_' + fold, 'native'),
            'GN': (V20, 'GN_' + fold + '_s17', 'native'),
            'AE': (V20, 'AE_' + fold + ('_s17' if fold == 'F128' else ''), 'encoded'),
            'GNE': (V21, 'GNE_' + fold + '_s17', 'native'),
        }
        cached = {name: saved_prediction(state, source, role, branch)[0]
                  for name, (state, source, branch) in configurations.items()}
        for left_name, right_name in (('FS', 'GN'), ('FS', 'AE'), ('GN', 'AE'), ('GN', 'GNE')):
            left = cached[left_name].sort_values(['condition', 'image_id']).reset_index(drop=True)
            right = cached[right_name].sort_values(['condition', 'image_id']).reset_index(drop=True)
            assert left[['condition', 'image_id', 'label']].equals(right[['condition', 'image_id', 'label']])
            per_condition = []
            for condition in ('A_raw',) + UNSEEN:
                selected = left.condition.eq(condition)
                left_group = left[selected]
                right_group = right[selected]
                left_correct = left_group.prediction.to_numpy() == left_group.label.to_numpy()
                right_correct = right_group.prediction.to_numpy() == right_group.label.to_numpy()
                left_only = int((left_correct & ~right_correct).sum())
                right_only = int((right_correct & ~left_correct).sum())
                record = {'fold': fold, 'left': left_name, 'right': right_name, 'condition': condition,
                          'images': len(left_group), 'left_accuracy': left_correct.mean(), 'right_accuracy': right_correct.mean(),
                          'left_only_correct': left_only, 'right_only_correct': right_only,
                          'joint_wrong': int((~left_correct & ~right_correct).sum()),
                          'disagreements': left_only + right_only,
                          'spearman': spearmanr(left_group.logit, right_group.logit).statistic,
                          'oracle_any_correct': (left_correct | right_correct).mean(),
                          'oracle_improvement_over_better': min(left_only, right_only) / len(left_group),
                          'diagnostic_upper_bound_not_a_model': True}
                for label, class_name in ((0, 'real'), (1, 'AI')):
                    class_members = left_group.label.to_numpy() == label
                    record[class_name + '_left_only_correct'] = int((class_members & left_correct & ~right_correct).sum())
                    record[class_name + '_right_only_correct'] = int((class_members & right_correct & ~left_correct).sum())
                records.append(record)
                per_condition.append(record)
            processed = per_condition[1:]
            macro = {'fold': fold, 'left': left_name, 'right': right_name, 'condition': 'U_macro', 'images': 600,
                     **{key: np.mean([record[key] for record in processed]) for key in ('left_accuracy', 'right_accuracy', 'left_only_correct', 'right_only_correct', 'joint_wrong', 'disagreements', 'spearman', 'oracle_any_correct', 'real_left_only_correct', 'real_right_only_correct', 'AI_left_only_correct', 'AI_right_only_correct')},
                     'diagnostic_upper_bound_not_a_model': True}
            macro['oracle_improvement_over_conditionwise_better'] = np.mean([record['oracle_improvement_over_better'] for record in processed])
            macro['oracle_improvement_over_better'] = macro['oracle_any_correct'] - max(macro['left_accuracy'], macro['right_accuracy'])
            records.append(macro)
    write_frame('labeled_complementarity.csv', records)
    return records


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    freezes = {path: digest(path) for path in (V20 / 'delivery/selection_freeze.json', V21 / 'delivery/selection_freeze.json')}
    template = read_frame(ROOT / 'data/versions/ai_detection_20261125/sample_submission.csv')
    assert list(template.columns) == ['image_id', 'label'] and len(template) == 1000
    baseline_path = ROOT / 'research/hypotheses_v16_20261202/delivery/F_S/raw_block040/submission_V16_F_S_raw_block040_single_s17.csv'
    baseline = read_frame(baseline_path)
    assert baseline.image_id.tolist() == template.image_id.tolist()
    known = load_json(ROOT / 'research/single_model_baselines_20261204/baseline_audit.json')
    known_submission_hashes = {record['submission_sha256']: record['name'] for record in known['baselines'] if record.get('submission_sha256')}
    catalog, metrics, test_predictions = [], [], {}
    for prefix, state, name, branch, checkpoint_relative, purpose in CANDIDATES:
        frame, receipt, source = saved_prediction(state, name, 'test1000', branch)
        checkpoint = ROOT / checkpoint_relative
        assert digest(checkpoint) == receipt['checkpoint_sha256']
        aligned = frame.set_index('image_id').loc[template.image_id].reset_index()
        assert len(aligned) == 1000 and aligned.image_id.tolist() == template.image_id.tolist()
        submission = template.copy()
        submission['label'] = aligned.prediction.to_numpy().astype(int)
        destination = write_frame('submission_' + prefix + '_F0_b40_single.csv', submission)
        submission_hash = hashlib.sha256(destination.read_bytes()).hexdigest()
        canonical_hash = hashlib.sha256(submission.to_csv(index=False, lineterminator='\n').encode()).hexdigest()
        assert submission_hash not in known_submission_hashes
        flips = submission.label.ne(baseline.label)
        probabilities = aligned.probability
        record = {'priority': int(prefix[:2]), 'name': name, 'branch': branch, 'block': 40,
                  'checkpoint': checkpoint_relative, 'checkpoint_sha256': receipt['checkpoint_sha256'],
                  'source_predictions': str(source.relative_to(ROOT)), 'source_predictions_sha256': receipt['predictions_sha256'],
                  'submission': str(destination.relative_to(ROOT)), 'submission_sha256': submission_hash,
                  'canonical_content_sha256': canonical_hash, 'test_predicted_AI': int(submission.label.sum()),
                  'test_predicted_Real': int(1000 - submission.label.sum()), 'disagreements_vs_FS40': int(flips.sum()),
                  'FS_real_to_AI': int((flips & submission.label.eq(1)).sum()), 'FS_AI_to_real': int((flips & submission.label.eq(0)).sum()),
                  'scores_near_05': int(probabilities.between(.45, .55).sum()), 'purpose': purpose,
                  'threshold': .5, 'seed': 17, 'fit_images': 6800, 'reported_competition_score': None,
                  'submission_status': 'prepared_not_uploaded_no_matching_feedback_found',
                  'selection_scope': 'new user-requested exploratory evidence batch; original promotion freezes unchanged'}
        catalog.append(record)
        test_predictions[name] = aligned
        selected, unused_receipt, unused_path = saved_prediction(state, name, 'select600', branch)
        metrics.extend(metric_rows(selected, name))
    assert len({record['canonical_content_sha256'] for record in catalog}) == 5
    pairs = []
    for left_name, right_name in combinations(test_predictions, 2):
        left, right = test_predictions[left_name], test_predictions[right_name]
        assert left.image_id.tolist() == right.image_id.tolist()
        pairs.append({'left': left_name, 'right': right_name, 'disagreements': int(left.prediction.ne(right.prediction).sum()),
                      'left_real_to_right_AI': int((left.prediction.eq(0) & right.prediction.eq(1)).sum()),
                      'left_AI_to_right_real': int((left.prediction.eq(1) & right.prediction.eq(0)).sum()),
                      'spearman': spearmanr(left.logit, right.logit).statistic, 'test_labels_used': False})
    write_frame('submission_catalog.csv', catalog)
    write_frame('fixed40_select600_metrics.csv', metrics)
    write_frame('unlabeled_test_pair_differences.csv', pairs)
    contrasts = complementarity()
    for path, expected in freezes.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    manifest = {'completed': True, 'at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                'new_training': False, 'new_model_inference': False, 'EMA_SWA': False,
                'test_labels_used': False, 'test_threshold_fit': False, 'fusion_search': False, 'automatic_upload': False,
                'original_promotion_decisions_unchanged': True, 'source_hashes': INPUT_HASHES,
                'selection_rationale': 'fixed40 paired mechanism tests; no test count matching, no adjacent-block search',
                'exploratory': True, 'existing_unlabeled_test_outputs_already_observed': True,
                'auxBN_vs_FS_RE_limit': 'different training trajectories/view budgets; not a pure isolation of AuxBN feature learning',
                'oracle_limit': 'labeled pair upper bound with unavailable per-image correctness routing; not deployable accuracy',
                'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'candidates': catalog}
    (OUTPUT / 'audit_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    archive = OUTPUT / 'PJ3_五份证据提交_20261206.zip'
    with ZipFile(archive, 'w', compression=ZIP_DEFLATED) as package:
        for record in catalog:
            source = ROOT / record['submission']
            package.write(source, '提交文件/' + source.name)
        for filename in ('submission_catalog.csv', 'fixed40_select600_metrics.csv', 'labeled_complementarity.csv', 'unlabeled_test_pair_differences.csv', 'audit_manifest.json', '提交顺序_互补证据与单模型方向.md'):
            source = OUTPUT / filename
            if source.exists():
                package.write(source, '说明与审计/' + source.name)
    print(json.dumps({'candidates': [{key: record[key] for key in ('priority', 'name', 'test_predicted_AI', 'disagreements_vs_FS40')} for record in catalog],
                      'complementarity': [record for record in contrasts if record['condition'] == 'U_macro']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

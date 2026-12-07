import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/history_control_v22_20261206'
OUTPUT = ROOT / 'research/v23_independent_review_20261207'
DOCUMENT = ROOT / 'research/antigravity_review_20261207/V22收官复盘_全量证据链与V23新架构及全量重训引导_20261207.md'
FEEDBACK = (
    ('NR', .753, 'V22_NR_s17', '1_submission_V22_NR_s17_b40_single.csv', '40cfb6ff9d28'),
    ('TC', .700, 'V22_M_TC_s17', '2_submission_V22_M_TC_s17_b40_single.csv', '92ced5ab98ca'),
    ('GE', .708, 'V22_GE_s17', '3_submission_V22_GE_s17_b40_single_diagnostic_only.csv', '0b0998e82836'),
)
HASHES = {}


def digest(path):
    value = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    HASHES[str(Path(path).relative_to(ROOT))] = value
    return value


def frame(path):
    digest(path)
    return pd.read_csv(path)


def load(path):
    digest(path)
    return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    template = frame(ROOT / 'data/versions/ai_detection_20261125/sample_submission.csv')
    identities = template.image_id.tolist()
    parent = frame(ROOT / 'runs/V22_M_OLD_s17/predictions/test1000/block040.csv').set_index('image_id').loc[identities]
    results = []
    for name, score, run, filename, expected_prefix in FEEDBACK:
        submitted_path = ROOT / 'research/antigravity_review_20261206/submissions_20261207' / filename
        submitted = frame(submitted_path)
        checkpoint = ROOT / 'runs' / run / 'checkpoints/raw/block040.pt'
        predictions_path = ROOT / 'runs' / run / 'predictions/test1000/block040.csv'
        predictions = frame(predictions_path).set_index('image_id').loc[identities]
        assert submitted.columns.tolist() == ['image_id', 'label']
        assert len(submitted) == 1000 and submitted.image_id.tolist() == identities
        assert submitted.label.tolist() == predictions.prediction.tolist()
        assert set(predictions.label) == {-1}
        assert digest(submitted_path).startswith(expected_prefix)
        positive = int(((parent.prediction == 0) & (predictions.prediction == 1)).sum())
        negative = int(((parent.prediction == 1) & (predictions.prediction == 0)).sum())
        difference = round((score - .773) * 1000)
        changes = positive + negative
        rescued = (changes + difference) // 2
        new_errors = changes - rescued
        assert (changes + difference) % 2 == 0
        predicted_ai = int(predictions.prediction.sum())
        conditional_tp = (round(score * 1000) + predicted_ai - 500) // 2
        conditional_fp = predicted_ai - conditional_tp
        results.append({'name': name, 'run': run, 'block': 40, 'seed': 17,
                        'reported_accuracy': score, 'reported_delta_vs_FS': round(score - .773, 6),
                        'score_source': str(DOCUMENT.relative_to(ROOT)),
                        'score_source_kind': 'user-supplied Gemini conversation summary',
                        'score_independently_fetched_or_screenshot_read': False,
                        'submission': str(submitted_path.relative_to(ROOT)), 'submission_sha256': digest(submitted_path),
                        'prediction_sha256': digest(predictions_path), 'checkpoint_sha256': digest(checkpoint),
                        'all_official_rows_match_frozen_prediction': True,
                        'predicted_AI': predicted_ai, 'zero_to_one': positive, 'one_to_zero': negative,
                        'conditional_changed_rescued': rescued, 'conditional_changed_new_errors': new_errors,
                        'changed_outcome_requires_exact_full1000_scores': True,
                        'conditional_TP_if_500_AI': conditional_tp, 'conditional_FP_if_500_AI': conditional_fp,
                        'per_image_test_labels_inferred': False})
    pd.DataFrame(results).to_csv(OUTPUT / 'new3_feedback_identity.csv', index=False, encoding='utf-8-sig')
    digest(DOCUMENT)
    right = frame(ROOT / 'runs/P68_B0_s17/test/raw/epoch040.csv').set_index('image_id').loc[identities]
    fusion_path = ROOT / 'research/hypotheses_v16_20261202/delivery/F_S/raw_block040/submission_V16_F_S_raw_block040_B0_equal_s17.csv'
    fusion = frame(fusion_path).set_index('image_id').loc[identities]
    assert ((parent.probability + right.probability) / 2 >= .5).astype(int).tolist() == fusion.label.tolist()
    disagreements = int((parent.prediction != right.prediction).sum())
    both_wrong = (227 + 234 - disagreements) // 2
    agreed_correct = 773 - (disagreements + 773 - 766) // 2
    complementarity = {'FS_reported_accuracy': .773, 'B0_reported_accuracy': .766,
                      'fusion_reported_accuracy': .791, 'fusion_equal_probability_predictions_verified': True,
                      'branch_disagreements': disagreements, 'branch_agreements': 1000 - disagreements,
                      'fusion_AI_predictions': int(fusion.label.sum()),
                      'fusion_changes_vs_FS_zero_to_one': int(((fusion.label == 1) & (parent.prediction == 0)).sum()),
                      'fusion_changes_vs_FS_one_to_zero': int(((fusion.label == 0) & (parent.prediction == 1)).sum()),
                      'conditional_both_wrong': both_wrong, 'conditional_agreed_correct': agreed_correct,
                      'conditional_FS_correct_in_disagreements': 773 - agreed_correct,
                      'conditional_B0_correct_in_disagreements': 766 - agreed_correct,
                      'conditional_fusion_correct_in_disagreements': 791 - agreed_correct,
                      'conditional_oracle_accuracy': 1 - both_wrong / 1000,
                      'oracle_is_descriptive_upper_bound_not_predictor': True,
                      'counts_require_same_exact_full1000_scoring_domain': True,
                      'training_or_model_inference': False, 'per_image_test_labels_inferred': False}
    (OUTPUT / 'existing_system_complementarity.json').write_text(json.dumps(complementarity, ensure_ascii=False, indent=2), encoding='utf-8')
    configurations = {}
    for name in ('P68_B0_s17', 'V16_F_S_s17'):
        config = load(ROOT / 'runs' / name / 'config.json')
        configurations[name] = {key: config.get(key) for key in ('learning_rate', 'weight_decay', 'batch_size',
                                  'microbatch', 'warmup_updates', 'warmup_epochs', 'cosine_horizon',
                                  'schedule_horizon_epochs', 'quarter_LR_step', 'lr_multiplier_start_epoch')}
    for relative in ('scripts/next_round_v3.py', 'scripts/optimization_v4.py', 'scripts/exploration_v6.py',
                     'scripts/hypotheses_v16/runner.py', 'scripts/domain_v15/runner.py',
                     'scripts/architecture_methods_models_v1.py', 'scripts/robust_single_v19/models.py',
                     'scripts/robust_single_v19/execution.py'):
        digest(ROOT / relative)
    coverage = load(ROOT / 'research/robust_single_v19_20261204/completion.json')
    no_dual_executed = not any(load(ROOT / 'runs' / ('V19_' + name) / 'config.json').get('architecture') == 'dual'
                               for name in coverage['runs'])
    optimizer_review = {'configurations': configurations,
                        'both_optimizers': 'AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4), default betas=(0.9,0.999)',
                        'both_schedules': 'warmup875, cosine_horizon26250, quarter LR from step5250, final step6999',
                        'both_gradient_clip': 10, 'both_microbatch': 8,
                        'important_difference': 'FS interleaves 4 real/4 AI in each BN microbatch; B0 uses GroupNorm',
                        'B0_historical_EMA_code_must_not_be_reused_for_new_training': True,
                        'V19_dual_factory_exists_but_no_completed_dual_training': no_dual_executed,
                        'FS_parameters': 126289, 'B0_parameters': 1437761,
                        'two_full_branch_parameters_before_gate': 126289 + 1437761,
                        'proposed_six_channel_single_backbone_parameters': 126721,
                        'single_backbone_extra_parameters': 432,
                        'full8000_fixed7000_average_exposures': 224000 / 8000,
                        'fit6800_fixed7000_average_exposures': 224000 / 6800,
                        'same_average_exposure_target_updates_unrounded': 7000 * 8000 / 6800,
                        'training_authorized_by_this_review': False}
    (OUTPUT / 'architecture_and_training_audit.json').write_text(json.dumps(optimizer_review, ensure_ascii=False, indent=2), encoding='utf-8')
    receipt = {'completed': True, 'scope': 'independent review; no training or fitted gate',
               'new_training_updates': 0, 'model_inference': False, 'new_test_prediction_generation': False,
               'threshold_or_gate_fit': False, 'new_submission_generation': False,
               'frozen_V22_contract_or_registry_modified': False, 'new_feedback': results,
               'input_hashes': HASHES, 'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (OUTPUT / 'review_audit.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'new3_feedback': results, 'complementarity': complementarity,
                      'training_audit': optimizer_review}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

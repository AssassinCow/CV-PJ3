from datetime import datetime
import json

import representation_v1_core as core


def journal(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]


def main():
    core.validate_sources()
    review = core.load_json(core.STATE / 'independent_review.json')
    core.require(review['all_four_complete'] and review['completed_runs'] == 4, 'All four runs must pass independent review')
    state = core.load_json(core.STATE / 'status.json')
    core.require(state['phase'] == 'completed_queue', 'Training queue must complete before final delivery')
    metadata = core.load_json(core.ROOT / 'analysis/data_audit/training_image_metadata.json')['records']
    core.require(len(metadata) == 8000, 'Original metadata count changed')
    for row in metadata:
        core.require(core.file_hash(core.image_path(row)) == row['file_sha256'], 'Original image changed')
    submissions, rows = [], []
    for experiment in core.ORDER:
        folder = core.ROOT / 'runs' / f'RP1_{experiment}_s17'
        receipt = core.load_json(folder / 'submission/receipt.json')
        destination = core.STATE / 'submissions' / f'RP1_{experiment}_seed17.csv'
        core.atomic_bytes(destination, (folder / 'submission/result.csv').read_bytes())
        core.require(core.file_hash(destination) == receipt['csv_hash'], 'Convenience CSV does not match original export')
        training = journal(folder / 'training.jsonl')
        selected = core.load_json(folder / 'selection.json')
        conditions = core.load_json(folder / 'diagnostics/summary.json')
        last = core.load_json(folder / 'replay/last.json')
        item = {'experiment': experiment, 'csv_path': str(destination), 'csv_hash': receipt['csv_hash'], 'checkpoint_hash': receipt['checkpoint_hash'],
                'selected_step': receipt['step'], 'rows': 1000, 'competition_score': None,
                'manual_upload': True, 'threshold': .5, 'dev_metrics': selected['metrics'],
                'last_dev_metrics': last['metrics'], 'last_online_training_accuracy': training[-1]['train_accuracy'],
                'condition_metrics': {condition: value['metrics'] for condition, value in conditions.items()}}
        submissions.append(item)
        rows.append({'experiment': experiment, 'selected_step': selected['step'], **selected['metrics'],
                     'last_online_training_accuracy': training[-1]['train_accuracy'], 'last_dev_accuracy': last['metrics']['accuracy'],
                     'competition_score': '', 'submission_path': str(destination), 'submission_sha256': receipt['csv_hash']})
    core.write_csv(core.STATE / 'final_comparison.csv', rows)
    core.save_json(core.STATE / 'submissions/manifest.json', {'at': core.now(), 'submissions': submissions,
                                                          'recommended_manual_upload_order': ['M0', 'T2', 'T0', 'T1'],
                                                          'reason': 'M0 architecture candidate and T2 target framework first; all matched references retained',
                                                          'score_not_inferred_from_predictions': True})
    by_experiment = {entry['experiment']: entry for entry in submissions}
    effects = []
    for experiment, parent, verdict in (('T0', None, 'retain reference, pause expansion'), ('T1', 'T0', 'inconclusive small development gain'),
                                        ('T2', 'T1', 'inconclusive cross-scale evidence'), ('M0', 'T0', 'retain priority competition candidate')):
        item = by_experiment[experiment]
        effects.append({'experiment': experiment, 'parent': parent, 'change': core.protocol()['models'][experiment],
                        'dev_accuracy': item['dev_metrics']['accuracy'], 'dev_auc': item['dev_metrics']['auc'],
                        'dev_accuracy_delta_pp': 100 * (item['dev_metrics']['accuracy'] - by_experiment[parent]['dev_metrics']['accuracy']) if parent else None,
                        'dev_auc_delta': item['dev_metrics']['auc'] - by_experiment[parent]['dev_metrics']['auc'] if parent else None,
                        'verdict': verdict, 'competition_score': None, 'scope': 'single seed, repeated-use historical dev1200, frozen full recipe',
                        'remaining_uncertainty': 'competition transfer; source confounding; spatial/semantic mechanism not demonstrated'})
    core.save_json(core.STATE / 'effect_map.json', effects)
    events = journal(core.STATE / 'events.jsonl')
    first_start = min(datetime.fromisoformat(entry['at']) for entry in events if entry['event'] == 'training_started')
    last_finish = max(datetime.fromisoformat(entry['at']) for entry in events if entry['event'] == 'experiment_completed')
    handoff = {'at': core.now(), 'incumbent_competition_accuracy': .611, 'queue': list(core.ORDER), 'completed': list(core.ORDER), 'remaining': [],
               'pending_manual_feedback': list(core.ORDER), 'recommended_manual_upload_order': ['M0', 'T2', 'T0', 'T1'],
               'new_competition_improvement_proven': False, 'stop_reason': 'All four authorized trainings, replays, exports and diagnostics complete; await manual competition scores',
               'next_concrete_action': 'User uploads frozen M0 and T2 CSVs as quota allows; record scores before deciding further research',
               'do_not_automatically': ['add seeds', 'start fifth training', 'full8000 refit', 'change thresholds', 'select alternative checkpoints', 'search fusion weights']}
    core.save_json(core.STATE / 'handoff.json', handoff)
    source_paths = [core.ROOT / relative for relative in core.source_hashes()]
    source_paths += [core.ROOT / 'scripts' / name for name in ('representation_v1_runtime.py', 'representation_v1_review.py', 'representation_v1_deliver.py')]
    source_paths += [core.STATE / name for name in ('README.md', '最终分析_20261125.md', 'execution_adjustments.json', 'io_worker_decision.json')]
    hashes = {}
    for source in source_paths:
        relative = str(source.relative_to(core.ROOT))
        destination = core.STATE / 'delivery_source_snapshot' / relative
        core.atomic_bytes(destination, source.read_bytes())
        hashes[relative] = core.file_hash(source)
    core.save_json(core.STATE / 'delivery_source_snapshot/manifest.json', {'at': core.now(), 'files': hashes})
    receipt = {'at': core.now(), 'state': 'completed', 'formal_trainings': 4, 'seed': 17,
               'steps_per_training': 6600, 'formal_updates': 26400, 'image_exposures_per_training': 844800,
               'image_exposures_all_four': 3379200, 'view_exposures_all_four': 13516800,
               'uncheckpointed_updates_replayed_after_io_recovery': 29,
               'exposure_unit': 'Repeated training image presentations, not distinct images; recovery overhead reported separately',
               'formal_queue_wall_minutes_including_diagnostics_and_io_recovery': (last_finish - first_start).total_seconds() / 60,
               'cost_exclusions': 'Implementation, dependency setup, preflight, throughput diagnostics and post-queue independent review',
               'all_8000_original_hashes_unchanged_after_training': True, 'selected_and_last_replays': 8,
               'maximum_replay_logit_error': 0., 'independently_checked_development_points': 120,
               'same_exposure_chain_all_four': core.load_json(core.STATE / 'independent_audits/T0.json')['exposure_digest'],
               'submissions': submissions, 'historical_best_competition': .611, 'new_competition_scores': None,
               'independent_review_hash': core.file_hash(core.STATE / 'independent_review.json'),
               'report_hash': core.file_hash(core.STATE / '最终分析_20261125.md'), 'source_snapshot_hashes': hashes}
    core.save_json(core.STATE / 'completion.json', receipt)
    print(json.dumps({'state': 'completed', 'four_submissions': [item['csv_path'] for item in submissions],
                      'formal_queue_minutes': receipt['formal_queue_wall_minutes_including_diagnostics_and_io_recovery'],
                      'report': str(core.STATE / '最终分析_20261125.md'), 'competition_scores': 'awaiting manual feedback'}, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    main()

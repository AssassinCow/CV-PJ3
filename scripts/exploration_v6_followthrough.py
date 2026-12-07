import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import exploration_v6 as experiment


ROOT = experiment.ROOT
STATE = experiment.STATE
runtime = experiment.runtime
shared = experiment.shared
bridge = experiment.bridge
require = experiment.require


class QualityPairs(experiment.BASE_EVALUATION):
    def __init__(self, requests, quality):
        super().__init__(requests)
        self.quality = quality

    def __getitem__(self, index):
        result = super().__getitem__(index)
        result['images'] = experiment.paired_tensor(result['images'], self.quality)
        return result


def error_overlap(variant, kind, epoch, reference):
    rows = shared.numeric(experiment.read_csv(experiment.RUNS[variant] / f'dev/{kind}/epoch{epoch:03d}.csv'))
    first = {row['image_id']: row for row in rows}
    second = {row['image_id']: row for row in reference}
    require(set(first) == set(second), 'Paired development IDs differ')
    require(all(first[identity]['label'] == second[identity]['label'] for identity in first), 'Paired labels differ')
    errors = {identity for identity, row in first.items() if row['label'] != row['prediction']}
    reference_errors = {identity for identity, row in second.items() if row['label'] != row['prediction']}
    return {'variant': variant, 'kind': kind, 'epoch': epoch, 'images': len(rows),
            **shared.independent_metrics(rows), 'reference_errors': len(reference_errors),
            'errors': len(errors), 'common_errors': len(errors & reference_errors),
            'reference_wrong_candidate_correct': len(reference_errors - errors),
            'reference_correct_candidate_wrong': len(errors - reference_errors)}


def matched_diagnostics(variants):
    comparisons = []
    for variant in variants:
        if not (experiment.RUNS[variant] / 'result.json').exists():
            continue
        for epoch in (10, 20, 34, 40):
            for kind in ('raw', 'ema'):
                reference_run = ROOT / 'runs/AM1R1_FR_ferretnet_S_median3_native512_J0_s17' if variant == 'F1' else shared.RUNS['E0']
                relative = f'dev/epoch{epoch:03d}.csv' if variant == 'F1' else f'dev/{kind}/epoch{epoch:03d}.csv'
                reference = shared.numeric(experiment.read_csv(reference_run / relative))
                row = error_overlap(variant, kind, epoch, reference)
                row['reference'] = 'FR_original_raw' if variant == 'F1' else f'E0_{kind}'
                row['reference_kind'] = 'raw' if variant == 'F1' else kind
                row['pure_normalization_comparison'] = variant == 'F1' and kind == 'raw'
                comparisons.append(row)
    if comparisons:
        experiment.table(STATE / 'matched_error_comparison.csv', comparisons)
    return comparisons


def heldout_responses(variant):
    require(variant.startswith('R'), 'Response model required')
    destination = STATE / f'response_diagnostics/{variant}/verification.json'
    if destination.exists():
        return bridge.load_json(destination)
    completed = bridge.load_json(STATE / f'delivery/{variant}/verification.json')
    selected = [candidate for candidate in completed['candidates'] if any(role in ('raw_native_BCE_best', 'EMA_native_BCE_best') for role in candidate['roles'])]
    development, panel = bridge.panels()
    requests = [(row, 'raw') for row in panel]
    summary, original_count = [], 0
    for candidate in selected:
        saved = torch.load(ROOT / candidate['checkpoint'], map_location='cpu', weights_only=False)
        model = experiment.model_for(variant).cuda().eval()
        model.load_state_dict(saved['model'])
        for quality in (80, 85, 90):
            loader = DataLoader(QualityPairs(requests, quality), batch_size=8, num_workers=0,
                                collate_fn=bridge.history.collate, pin_memory=True)
            rows = runtime.predict(model, loader, forward_batch=4)
            experiment.table(STATE / f'response_diagnostics/{variant}/{candidate["kind"]}_epoch{candidate["epoch"]:03d}_quality{quality}.csv', rows)
            summary.append({'variant': variant, 'kind': candidate['kind'], 'epoch': candidate['epoch'],
                            'paired_quality': quality, 'condition': 'aligned', 'images': len(rows),
                            **shared.independent_metrics(rows)})
            original_count += len(rows)
            if variant == 'R1' and quality == 85:
                model.variant = 'R2'
                disrupted = runtime.predict(model, loader, forward_batch=4)
                model.variant = 'R1'
                experiment.table(STATE / f'response_diagnostics/{variant}/{candidate["kind"]}_epoch{candidate["epoch"]:03d}_misaligned.csv', disrupted)
                summary.append({'variant': variant, 'kind': candidate['kind'], 'epoch': candidate['epoch'],
                                'paired_quality': quality, 'condition': 'same_weight_misaligned', 'images': len(disrupted),
                                **shared.independent_metrics(disrupted)})
                original_count += len(disrupted)
        del model, saved
        torch.cuda.empty_cache()
    experiment.table(STATE / f'response_diagnostics/{variant}/summary.csv', summary)
    receipt = {'passed': True, 'variant': variant, 'diagnostic_originals': original_count,
               'diagnostic_view_images': original_count * 2, 'new_training_updates': 0,
               'fit_or_test_training': False, 'test_images_used': 0,
               'repeated_development_evidence': True, 'same_weight_disruption_is_not_independent_ablation': True,
               'analysis_source_sha256': runtime.file_sha256(Path(__file__))}
    experiment.save_json(destination, receipt)
    return receipt


def review_conditions():
    evidence = {}
    if (experiment.RUNS['M1'] / 'result.json').exists():
        reference = shared.numeric(experiment.read_csv(shared.RUNS['E0'] / 'dev/raw/epoch034.csv'))
        evidence['M1_raw34'] = error_overlap('M1', 'raw', 34, reference)
        reference = shared.numeric(experiment.read_csv(shared.RUNS['E0'] / 'dev/ema/epoch034.csv'))
        evidence['M1_ema34'] = error_overlap('M1', 'ema', 34, reference)
    for variant in ('R0', 'R1'):
        if (experiment.RUNS[variant] / 'result.json').exists():
            for kind in ('raw', 'ema'):
                records = bridge.read_metrics(experiment.RUNS[variant] / 'metrics.jsonl')
                best = min(records[5:] if kind == 'ema' else records, key=lambda row: row['weights'][kind]['dev']['bce'])
                evidence[f'{variant}_{kind}_native_best'] = {'epoch': best['epoch'], **best['weights'][kind]['dev']}
    experiment.save_json(STATE / 'conditional_evidence.json', {'evidence': evidence, 'automatic_training_decision': False,
                         'test_labels_available': False, 'requires_reasoned_review': True})
    print(evidence, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('evidence', 'post'))
    parser.add_argument('--variants', nargs='+', default=list(experiment.CORE), choices=experiment.VARIANTS)
    arguments = parser.parse_args()
    if arguments.command == 'post':
        state = bridge.load_json(STATE / 'status.json')
        require(state['phase'] in ('core_completed', 'requested_batch_completed'), 'Formal GPU queue still active or failed')
        for variant in arguments.variants:
            require((STATE / f'independent/{variant}/verification.json').exists(), 'Saved-state verification incomplete')
            if variant.startswith('R'):
                heldout_responses(variant)
        matched_diagnostics(arguments.variants)
    review_conditions()


if __name__ == '__main__':
    main()

import gc
import json
from pathlib import Path
import types

import torch

import methods_v5 as runtime


def main():
    runtime.bridge.current.setup()
    development, panel = runtime.bridge.panels()
    requests = [(row, condition) for condition in ('raw', *runtime.shared.BOUNDARIES) for row in panel]
    batches = runtime.shared.loader(runtime.shared.LabeledEvaluation(requests))
    comparisons, records = [], []
    interventions = {
        'T1': ('native', 'relation_off', 'random_groups', 'swap_groups'),
        'C1': ('native', 'content_off', 'global_content', 'misaligned_content'),
    }
    for variant, modes in interventions.items():
        source = runtime.RUNS[variant] / 'checkpoints/raw/epoch034.pt'
        saved = torch.load(source, map_location='cpu', weights_only=False)
        for intervention in modes:
            model = runtime.MethodDetector(variant).cuda()
            model.load_state_dict(saved['model'])
            hook = None
            if intervention == 'relation_off':
                model.variant = 'T0'
            elif intervention == 'random_groups':
                model.variant = 'T2'
            elif intervention == 'swap_groups':
                original_groups = model.groups

                def swapped(self, scores, original=original_groups):
                    low, high = original(scores)
                    return high, low

                model.groups = types.MethodType(swapped, model)
            elif intervention == 'content_off':
                hook = model.content_projection.register_forward_hook(lambda module, inputs, output: torch.zeros_like(output))
            elif intervention == 'global_content':
                model.variant = 'C0'
            elif intervention == 'misaligned_content':
                model.variant = 'C2'
            model.last_captured_batches = []
            rows = runtime.predict(model, batches, capture=True)
            for condition in ('raw', *runtime.shared.BOUNDARIES):
                subset = [row for row in rows if row['condition'] == condition]
                metrics = runtime.shared.independent_metrics(subset)
                comparisons.append({'variant': variant, 'kind': 'raw', 'epoch': 34, 'intervention': intervention,
                                    'condition': condition, 'images': len(subset), **metrics})
            runtime.table(runtime.STATE / f'mechanisms/{variant}_{intervention}_predictions.csv', rows)
            runtime.save_json(runtime.STATE / f'mechanisms/{variant}_{intervention}_trace.json', model.last_captured_batches)
            if hook is not None:
                hook.remove()
            del model
            torch.cuda.empty_cache()
        del saved
    for variant in runtime.VARIANTS:
        candidates = runtime.bridge.load_json(runtime.STATE / f'delivery/{variant}/verification.json')['candidates']
        primary = next(candidate for candidate in candidates if 'raw_native_BCE_best' in candidate['roles'])
        saved = torch.load(runtime.ROOT / primary['checkpoint'], map_location='cpu', weights_only=False)
        model = runtime.MethodDetector(variant).cuda()
        model.load_state_dict(saved['model'])
        audit = [row for row in runtime.read_csv(runtime.bridge.current.MANIFEST) if row['split'] == 'audit']
        audit_loader = runtime.shared.loader(runtime.shared.LabeledEvaluation([(row, 'raw') for row in audit]))
        rows = runtime.predict(model, audit_loader)
        runtime.table(runtime.STATE / f'historical_audit/{variant}_raw_epoch{primary["epoch"]:03d}.csv', rows)
        records.append({'variant': variant, 'kind': 'raw', 'epoch': primary['epoch'], 'images': len(rows),
                        'is_independent_external_test': False, **runtime.shared.independent_metrics(rows)})
        del model, saved, audit_loader
        gc.collect()
        torch.cuda.empty_cache()
    runtime.table(runtime.STATE / 'mechanisms/fixed_weight_interventions.csv', comparisons)
    runtime.table(runtime.STATE / 'historical_audit/summary.csv', records)
    runtime.save_json(runtime.STATE / 'mechanisms/verification.json',
                      {'completed': True, 'same_weight_interventions': True, 'independent_training_ablation': False,
                       'test_labels_or_test_training': False, 'historical_audit_is_reused_development': True,
                       'training_updates': 0, 'fixed_checkpoint': 'raw34'})
    print(json.dumps({'mechanism_conditions': len(comparisons), 'historical_audit_models': len(records), 'training_updates': 0}))


if __name__ == '__main__':
    main()

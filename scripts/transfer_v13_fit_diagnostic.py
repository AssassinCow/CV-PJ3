import gc
import os
from pathlib import Path

os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import torch

import transfer_v13_common as common
from transfer_v13_models import model_for
from transfer_v13 import group_metrics


def main():
    folder = common.STATE / 'post_core_diagnostics'
    protocol = common.load(folder / 'protocol.json')
    completion = common.load(common.STATE / 'completion.json')
    common.require(completion['completed'], 'Finish the GPU core queue before this diagnostic')
    specifications = [('B0', 'raw', 40), ('B0', 'ema', 40)]
    for variant in completion['completed_variants']:
        selected = common.load(common.STATE / f'delivery/{variant}/selection_freeze.json')['candidates']
        for role in ('raw_dev_BCE_best', 'EMA_dev_BCE_best'):
            item = next(row for row in selected if role in row['roles'])
            specifications.append((variant, item['kind'], item['block']))
    output, receipts = [], []
    dev_mapping = {row['image_id']: row for row in common.roles()['dev1200']}
    for variant, kind, block in specifications:
        destination = folder / f'{variant}/{kind}_block{block:03d}'
        proof = destination / 'verification.json'
        if proof.exists():
            output.extend(common.read_rows(destination / 'fit_vs_dev_groups.csv'))
            receipts.append(common.load(proof))
            continue
        panel_name = 'fit5946' if variant == 'D1' else 'fit6800'
        panel = protocol['panels'][panel_name]
        common.require(common.digest(common.ROOT / panel['path']) == panel['sha256'], 'Frozen fit panel changed')
        rows = common.read_rows(common.ROOT / panel['path'])
        fit_mapping = {row['image_id']: row for row in rows}
        run = common.parent.RUNS['B0'] if variant == 'B0' else common.RUNS[variant]
        checkpoint = run / f'checkpoints/{kind}/epoch{block:03d}.pt'
        expected = common.load(run / f'verification/{kind}/epoch{block:03d}.json')['checkpoint_sha256']
        common.require(common.digest(checkpoint) == expected, 'Fit diagnostic checkpoint differs')
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        model = model_for(variant).cuda().eval().requires_grad_(False)
        model.load_state_dict(state['model'], strict=True)
        initial_hash = common.bridge.legacy.state_hash(model)
        loader = common.shared.loader(common.EvaluationImages(rows), batch_size=8)
        fit = common.predict(model, loader)
        dev = common.numeric(common.read_rows(run / f'dev/{kind}/epoch{block:03d}.csv'))
        fit_groups = {(row['label'], row['historical_group']): row for row in group_metrics(fit, fit_mapping)}
        dev_groups = group_metrics(dev, dev_mapping)
        summary = []
        for record in dev_groups:
            fitted = fit_groups.get((record['label'], record['historical_group']))
            summary.append({'variant': variant, 'kind': kind, 'block': block, 'label': record['label'],
                            'historical_group': record['historical_group'], 'fit_images': fitted['images'] if fitted else 0,
                            'fit_class_recall': fitted['accuracy'] if fitted else None, 'fit_BCE': fitted['bce'] if fitted else None,
                            'dev_images': record['images'], 'dev_class_recall': record['accuracy'], 'dev_BCE': record['bce'],
                            'dev_minus_fit_recall': record['accuracy'] - fitted['accuracy'] if fitted else None,
                            'fit_group_absent_by_design': fitted is None and variant == 'D1',
                            'panel_not_population_training_accuracy': True})
        common.require(initial_hash == common.bridge.legacy.state_hash(model), 'Fit inference changed parameters')
        common.table(destination / 'fit_predictions.csv', fit)
        common.table(destination / 'fit_vs_dev_groups.csv', summary)
        receipt = {'passed': True, 'variant': variant, 'kind': kind, 'block': block, 'fit_images': len(fit),
                   'checkpoint_sha256': expected, 'fit_panel_sha256': panel['sha256'], 'new_training_updates': 0,
                   'used_for_selection_or_combination': False, 'test_images_evaluated': 0}
        common.save(proof, receipt)
        output.extend(summary); receipts.append(receipt)
        common.event('post_core_fit_diagnostic_completed', variant=variant, kind=kind, block=block)
        del model, state, loader
        gc.collect(); torch.cuda.empty_cache()
    common.table(folder / 'fit_vs_dev_groups.csv', output)
    common.save(folder / 'verification.json', {'passed': True, 'states': len(receipts),
                'fit_forward_images': sum(row['fit_images'] for row in receipts), 'new_optimizer_updates': 0,
                'test_labels_or_statistics_used': False, 'panels_selected_without_predictions': True,
                'protocol_sha256': common.digest(folder / 'protocol.json'), 'script_sha256': common.digest(Path(__file__))})


if __name__ == '__main__':
    main()

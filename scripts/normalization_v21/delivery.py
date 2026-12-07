import gc
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import numpy as np
import torch

from normalization_v21 import common as shared
from normalization_v21.analysis import reference
from normalization_v21.data import EvaluationImages, clear, loader, normalized

def group_trajectories(attempts):
    metadata = {row['image_id']: row for row in shared.role('select600')}
    rows = []
    for attempt in attempts:
        name = attempt['name']
        for path in sorted((shared.run_path(name) / 'select/native').glob('block*.csv')):
            values = shared.numeric(shared.read_rows(path))
            block = int(path.stem.removeprefix('block'))
            for size in ('128x128', '256x256', '512x512', '1024x1024'):
                subset = [row for row in values if row['label'] == 1 and metadata[row['image_id']]['historical_size'] == size]
                rows.append({'name': name, 'block': block, 'historical_AI_size': size, 'AI_images': len(subset), 'AI_recall': float(np.mean([row['prediction'] for row in subset])) if subset else None})
    shared.table(shared.STATE / 'synthesis/historical_size_AI_recall_all_blocks.csv', rows)
    return rows

def energy_components(attempts):
    marker = shared.STATE / 'diagnostics/energy_components_complete.json'
    if marker.exists():
        return shared.load(marker)
    records, summaries = [], []
    for attempt in attempts:
        name = attempt['name']
        config = shared.configuration(name)
        if config['tail'] or config['seed'] != 17 or not config['energy']:
            continue
        fold = config['fold']
        role = 'select600' if fold == 'F0' else 'holdout_' + fold + '_600'
        model, origin = reference(name, 40)
        with torch.inference_mode():
            for batch in loader(EvaluationImages(shared.role(role), ('A_raw', 'U6'))):
                images = normalized(torch.stack(batch['images']).cuda())
                description = model.describe(images)
                for index, identity in enumerate(batch['image_ids']):
                    row = {'name': name, 'block': 40, 'role': role, 'condition': batch['condition'][index], 'image_id': identity, 'label': int(batch['labels'][index]), 'logit': float(description['logits'][index]), 'prediction': int(description['logits'][index] >= 0), 'jointly_trained_base_logit': float(description['gn_logit'][index]), 'energy_delta': float(description['energy_logit'][index])}
                    row.update({'energy_' + str(channel): float(description['energy'][index, channel]) for channel in range(3)})
                    records.append(row)
        selected = [row for row in records if row['name'] == name]
        for condition in ('A_raw', 'U6'):
            subset = [row for row in selected if row['condition'] == condition]
            base = [{**row, 'logit': row['jointly_trained_base_logit'], 'prediction': int(row['jointly_trained_base_logit'] >= 0)} for row in subset]
            final_metrics, base_metrics = shared.metrics(subset), shared.metrics(base)
            summaries.append({'name': name, 'block': 40, 'role': role, 'condition': condition, 'combined_AUC': final_metrics['auc'], 'jointly_trained_base_AUC': base_metrics['auc'], 'combined_BA': final_metrics['balanced_accuracy'], 'jointly_trained_base_BA': base_metrics['balanced_accuracy'], 'energy_delta_mean': float(np.mean([row['energy_delta'] for row in subset])), 'energy_delta_std': float(np.std([row['energy_delta'] for row in subset])), 'delta_is_test_fitted_calibration': False, 'base_is_independent_GN_training': False})
        del model
        clear()
        gc.collect()
        torch.cuda.empty_cache()
        shared.status('delivery_energy_audit', name=name)
    shared.table(shared.STATE / 'diagnostics/energy_components.csv', records)
    shared.table(shared.STATE / 'diagnostics/energy_components_summary.csv', summaries)
    receipt = {'completed': True, 'new_training': False, 'test_images_used': False, 'scope': 'within jointly trained model readout ablation; not an independently trained GN control', 'rows': len(records)}
    shared.save(marker, receipt)
    return receipt

def mechanism_supplement():
    source = shared.read_rows(shared.STATE / 'diagnostics/mechanism_probe.csv')
    grouped = {}
    for row in source:
        key = (row['role'], row['condition'], int(row['label']), row['historical_size'] if int(row['label']) == 1 else 'Real_all_sizes')
        grouped.setdefault(key, []).append(np.mean([float(row['RMS_' + str(channel)]) for channel in range(3)]))
    summaries = [{'role': key[0], 'condition': key[1], 'label': key[2], 'historical_size': key[3], 'images': len(values), 'RGB_RMS_mean': float(np.mean(values)), 'RGB_RMS_median': float(np.median(values)), 'RGB_RMS_q10': float(np.quantile(values, .1)), 'RGB_RMS_q90': float(np.quantile(values, .9))} for key, values in grouped.items()]
    shared.table(shared.STATE / 'diagnostics/residual_energy_group_summary.csv', summaries)
    destination = shared.STATE / 'diagnostics/GN_F128_epsilon_probe.csv'
    if destination.exists():
        return
    members = shared.role('probe_F128_256')
    model, unused = reference('GN_F128', 40)
    norms = [(name, module) for name, module in model.named_modules() if isinstance(module, torch.nn.GroupNorm)]
    records = []
    context = {}
    def capture(name, module, inputs):
        values = inputs[0].float()
        grouped_values = values.reshape(values.shape[0], module.num_groups, -1)
        variance = grouped_values.var(-1, correction=0)
        fraction = module.eps / (variance + module.eps)
        for index, identity in enumerate(context['IDs']):
            records.append({'image_id': identity, 'label': int(context['labels'][index]), 'module': name, 'gain': context['gain'], 'group_count': module.num_groups, 'mean_group_variance': float(variance[index].mean()), 'epsilon_share_mean': float(fraction[index].mean()), 'epsilon_share_max': float(fraction[index].max()), 'group_fraction_variance_below_epsilon': float((variance[index] < module.eps).float().mean())})
    handles = [module.register_forward_pre_hook(lambda layer, inputs, name=name: capture(name, layer, inputs)) for name, module in norms]
    with torch.inference_mode():
        for gain in (.25, .5, 1., 2., 4.):
            for batch in loader(EvaluationImages(members, ('A_raw',))):
                context.update(IDs=batch['image_ids'], labels=batch['labels'], gain=gain)
                images = normalized(torch.stack(batch['images']).cuda())
                residual = (images - model.lpd(images)) * gain
                model.feature(model.cbr2(model.cbr1(residual)))
    for handle in handles:
        handle.remove()
    shared.table(destination, records)
    shared.save(destination.with_suffix('.json'), {'diagnostic_only': True, 'same_registered_residual_gains': True, 'model': 'GN_F128', 'block': 40, 'images_per_gain': 256, 'test_used': False, 'purpose': 'measure the registered epsilon-relative diagnostic; do not select a deployment gain', 'checkpoint_sha256': shared.digest(unused)})
    del model
    gc.collect()
    torch.cuda.empty_cache()

def main():
    shared.require(shared.load(shared.STATE / 'completion.json')['completed_and_delivered'], 'Main V21 queue incomplete')
    from normalization_v21.initialization import activate
    activate()
    shared.verify()
    attempts = shared.load(shared.STATE / 'budget.json')['attempts']
    groups = group_trajectories(attempts)
    energy = energy_components(attempts)
    mechanism_supplement()
    resources, resume = [], []
    for attempt in attempts:
        name = attempt['name']
        config = shared.configuration(name)
        folder = shared.run_path(name)
        history = shared.load(folder / 'history.json')
        result = shared.load(folder / 'result.json')
        resources.append({'name': name, 'marginal_optimizer_updates': result['updates'], 'marginal_original_exposures': result['original_exposures'], 'deployed40_path_updates': 7000, 'shared_parent_prefix_updates': 6125 if config['tail'] else 0, 'training_select_seconds': sum(row['seconds'] for row in history), 'data_wait_seconds': sum(row['data_wait_seconds'] for row in history), 'data_wait_fraction': sum(row['data_wait_seconds'] for row in history) / sum(row['seconds'] for row in history), 'peak_cuda_bytes': max(row['peak_cuda_bytes'] for row in history), 'expected_parameters': 126330 if config['energy'] else 126289})
        for block in ((39, 40) if config['tail'] else (35, 39, 40)):
            path = folder / ('checkpoints/resume/block%03d.pt' % block)
            saved = torch.load(path, map_location='cpu', weights_only=False)
            shared.require(set(('model', 'optimizer', 'rng', 'loader_rng', 'sampler', 'block', 'global_step')) <= set(saved), 'Incomplete resume checkpoint')
            shared.require(saved['block'] == block and saved['global_step'] == 175 * block, 'Resume checkpoint step mismatch')
            resume.append({'name': name, 'block': block, 'sha256': shared.digest(path), 'complete_optimizer_rng_loader_sampler': True})
        shared.require(not (folder / 'checkpoints/ema').exists() and not (folder / 'checkpoints/swa').exists(), 'Forbidden new averaged state')
    shared.table(shared.STATE / 'synthesis/resource_ledger.csv', resources)
    shared.table(shared.STATE / 'checks/complete_resume_inventory.csv', resume)
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot
    for attempt in attempts:
        name = attempt['name']
        figure, axis = pyplot.subplots(figsize=(8, 4), layout='constrained')
        for size, style, marker in (('128x128', '-', 'o'), ('256x256', '--', 's'), ('512x512', '-.', '^'), ('1024x1024', ':', 'D')):
            subset = [row for row in groups if row['name'] == name and row['historical_AI_size'] == size]
            if subset:
                axis.plot([row['block'] for row in subset], [row['AI_recall'] for row in subset], linestyle=style, marker=marker, markevery=max(len(subset) // 8, 1), markersize=3, label=size + ' (n=' + str(subset[0]['AI_images']) + ')')
        axis.set(xlabel='175-update block; ordinary; unsmoothed', ylabel='AI recall at threshold0.5', ylim=(0, 1), title=name + '; select600 subgroups, not official test')
        axis.grid(alpha=.2)
        axis.legend(fontsize=8)
        figure.savefig(shared.STATE / 'figures' / (name + '_size_recall.png'), dpi=160)
        figure.savefig(shared.STATE / 'figures' / (name + '_size_recall.pdf'))
        pyplot.close(figure)
    shared.save(shared.STATE / 'delivery/finalized.json', {'completed': True, 'at': shared.timestamp(), 'runs': len(attempts), 'formal_updates': sum(row['marginal_optimizer_updates'] for row in resources), 'complete_resume_states': len(resume), 'energy_diagnostics': energy, 'all_block_size_recall_rows': len(groups), 'training_sources_unchanged': True, 'new_training_in_this_delivery': False, 'script_sha256': shared.digest(Path(__file__))})
    shared.status('completed_and_delivered', additional_delivery_audit=True)
    print(json.dumps(shared.load(shared.STATE / 'delivery/finalized.json'), ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()

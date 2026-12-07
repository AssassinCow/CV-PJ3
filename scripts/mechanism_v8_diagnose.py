from pathlib import Path
import time

import numpy as np
import torch

import mechanism_v8 as experiment


def extract(variant, kind, block, selected, role):
    pool = experiment.pool
    source = pool.RUNS[variant] / f'checkpoints/{kind}/epoch{block:03d}.pt'
    saved = torch.load(source, map_location='cpu', weights_only=False)
    model = pool.model_for(variant).cuda().eval()
    model.load_state_dict(saved['model'])
    head = model.logit[1] if variant == 'F1' else model.fc1
    model.probe_features = None

    def capture(module, arguments):
        model.probe_features = arguments[0].detach().float().cpu()

    hook = head.register_forward_pre_hook(capture)
    batches = experiment.loader(experiment.ProbeImages(selected))
    identities, labels, features, logits = experiment.collect_features(model, batches)
    weight = head.weight.detach().float().cpu().numpy().reshape(-1)
    bias = float(head.bias.detach().cpu())
    reconstructed = features.astype(np.float64) @ weight.astype(np.float64) + bias
    difference = float(np.max(np.abs(reconstructed - logits)))
    experiment.require(difference <= 1e-4, 'D0 linear reconstruction differs')
    np.savez_compressed(experiment.STATE / f'D0/{variant}_{kind}_block{block:03d}_{role}.npz',
                        identities=np.asarray(identities), labels=labels, features=features, logits=logits,
                        weight=weight, bias=bias, checkpoint_sha256=experiment.runtime.file_sha256(source))
    hook.remove()
    del model, saved, batches
    torch.cuda.empty_cache()
    return identities, labels, features.astype(np.float64), logits, weight.astype(np.float64), bias, difference


def main():
    destination = experiment.STATE / 'D0/verification.json'
    if destination.exists():
        experiment.require(experiment.bridge.load_json(destination)['passed'], 'D0 previous attempt failed')
        return
    (experiment.STATE / 'D0').mkdir(parents=True, exist_ok=True)
    experiment.bridge.current.setup()
    started = time.monotonic()
    adjacent = []
    for variant in ('B0', 'M1', 'F1'):
        rows = experiment.read_csv(experiment.pool.RUNS[variant] / 'test_epoch_distribution.csv')
        for row in rows:
            if int(row['epoch']) >= 31:
                adjacent.append({key: value for key, value in row.items() if key in (
                    'variant', 'kind', 'epoch', 'predicted_real', 'predicted_AI', 'dev_accuracy', 'dev_bce',
                    'adjacent_flips', 'adjacent_real_to_AI', 'adjacent_AI_to_real', 'adjacent_mean_logit_change',
                    'adjacent_mean_abs_logit_change', 'adjacent_spearman')})
    experiment.table(experiment.STATE / 'D0/all_late_adjacent_test.csv', adjacent)
    fit = experiment.subset(experiment.fit_rows(), 128)
    development, panel = experiment.bridge.panels()
    experiment.save_json(experiment.STATE / 'D0/probe_IDs.json', {
        'fit': [row['image_id'] for row in fit], 'dev': [row['image_id'] for row in panel],
        'test_feature_extraction': False})
    summaries, originals = [], 0
    for variant, kind, first, second in [('B0', 'raw', 30, 31), ('M1', 'raw', 33, 34),
                                          ('F1', 'raw', 34, 35), ('F1', 'ema', 34, 35)]:
        for role, selected in [('fit', fit), ('dev', panel)]:
            experiment.status('D0_feature_decomposition', variant=variant, kind=kind, first=first, second=second, role=role)
            before = extract(variant, kind, first, selected, role)
            after = extract(variant, kind, second, selected, role)
            identities, labels, first_features, first_logits, first_weight, first_bias, first_error = before
            next_ids, next_labels, second_features, second_logits, second_weight, second_bias, second_error = after
            experiment.require(identities == next_ids and np.array_equal(labels, next_labels), 'D0 identity changed')
            bias_change = second_bias - first_bias
            weight_change = 0.5 * (first_features + second_features) @ (second_weight - first_weight)
            feature_change = 0.5 * (second_features - first_features) @ (first_weight + second_weight)
            delta = second_logits - first_logits
            reconstruction = bias_change + weight_change + feature_change
            error = float(np.max(np.abs(delta - reconstruction)))
            experiment.require(error <= 2e-4, 'D0 signed decomposition identity failed')
            first_norm = np.linalg.norm(first_features, axis=1)
            second_norm = np.linalg.norm(second_features, axis=1)
            first_cos = (first_features @ first_weight) / np.maximum(first_norm * np.linalg.norm(first_weight), 1e-12)
            second_cos = (second_features @ second_weight) / np.maximum(second_norm * np.linalg.norm(second_weight), 1e-12)
            rows = [{'image_id': identity, 'label': int(labels[index]), 'first_logit': float(first_logits[index]),
                     'second_logit': float(second_logits[index]), 'logit_change': float(delta[index]),
                     'bias_change': bias_change, 'classifier_weight_term': float(weight_change[index]),
                     'feature_term': float(feature_change[index]), 'first_feature_norm': float(first_norm[index]),
                     'second_feature_norm': float(second_norm[index]), 'first_cosine': float(first_cos[index]),
                     'second_cosine': float(second_cos[index])} for index, identity in enumerate(identities)]
            experiment.table(experiment.STATE / f'D0/{variant}_{kind}_{first:03d}_{second:03d}_{role}.csv', rows)
            means = [float(delta[labels == label].mean()) for label in (0, 1)]
            summaries.append({'variant': variant, 'kind': kind, 'first_block': first, 'second_block': second,
                              'role': role, 'images': len(rows), 'mean_logit_change': float(delta.mean()),
                              'bias_change': bias_change, 'mean_weight_term': float(weight_change.mean()),
                              'mean_feature_term': float(feature_change.mean()), 'real_mean_change': means[0],
                              'AI_mean_change': means[1], 'common_drift': sum(means) / 2,
                              'class_separation_change': means[1] - means[0],
                              'first_feature_norm_mean': float(first_norm.mean()),
                              'second_feature_norm_mean': float(second_norm.mean()),
                              'first_weight_norm': float(np.linalg.norm(first_weight)),
                              'second_weight_norm': float(np.linalg.norm(second_weight)),
                              'mean_cosine_change': float((second_cos - first_cos).mean()),
                              'maximum_decomposition_error': error})
            originals += len(rows) * 2
            experiment.table(experiment.STATE / 'D0/decomposition_summary.csv', summaries)
            experiment.event('D0_pair_checked', variant=variant, kind=kind, role=role, maximum_error=error)
    experiment.save_json(destination, {'passed': True, 'pairs': len(summaries), 'diagnostic_originals': originals,
                         'new_training_updates': 0, 'new_test_inference': 0,
                         'wall_seconds': time.monotonic() - started,
                         'source_sha256': experiment.runtime.file_sha256(Path(__file__)),
                         'repeated_development_evidence': True, 'algebra_is_not_causal_identification': True})
    experiment.status('D0_completed', new_training_updates=0)
    experiment.event('D0_completed', pairs=len(summaries), diagnostic_originals=originals)


if __name__ == '__main__':
    main()

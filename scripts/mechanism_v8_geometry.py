from pathlib import Path

import numpy as np
import torch

import mechanism_v8 as experiment


def main():
    state = experiment.bridge.load_json(experiment.STATE / 'status.json')
    experiment.require(state['phase'] == 'requested_batch_completed', 'Finish the formal GPU queue before geometry diagnostics')
    fit = experiment.subset(experiment.fit_rows(), 128)
    development, panel = experiment.bridge.panels()
    selected = fit + panel
    batches = experiment.loader(experiment.ProbeImages(selected))
    summaries, checked = [], 0
    for variant in experiment.VARIANTS:
        source = experiment.STATE / f'primary_pairs/{variant}/selection_freeze.json'
        if not source.exists():
            continue
        points = {(candidate['kind'], candidate['evaluation_block']) for candidate in experiment.bridge.load_json(source)['candidates']}
        points.update((kind, block) for kind in ('raw', 'ema') for block in (34, 40))
        for kind, block in sorted(points):
            experiment.status('geometry_diagnostics', variant=variant, kind=kind, evaluation_block=block)
            checkpoint = experiment.RUNS[variant] / f'checkpoints/{kind}/epoch{block:03d}.pt'
            saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
            model = experiment.model_for(variant).cuda().eval()
            model.load_state_dict(saved['model'])
            identities, labels, features, logits = experiment.collect_features(model, batches)
            head = experiment.final_head(model)
            weights = head.weight.detach().float().cpu().numpy().reshape(-1).astype(np.float64)
            features = features.astype(np.float64)
            norms = np.linalg.norm(features, axis=1)
            weight_norm = float(np.linalg.norm(weights))
            cosine = features @ weights / np.maximum(norms * weight_norm, 1e-12)
            effective_features = features if model.norm_mode == 'linear' else float(model.feature_radius) * features / np.maximum(norms[:, None], 1e-6)
            effective_weights = weights if model.norm_mode != 'angle' else float(model.weight_radius) * weights / max(weight_norm, 1e-6)
            reconstructed = effective_features @ effective_weights + float(head.bias.detach().cpu())
            maximum = float(np.max(np.abs(logits - reconstructed)))
            experiment.require(maximum <= 1e-4, 'Normalized-head geometry reconstruction failed')
            rows = [{'image_id': identity, 'role': 'fit' if index < len(fit) else 'dev', 'label': int(labels[index]),
                     'raw_feature_norm': float(norms[index]), 'effective_feature_norm': float(np.linalg.norm(effective_features[index])),
                     'raw_classifier_weight_norm': weight_norm, 'effective_classifier_weight_norm': float(np.linalg.norm(effective_weights)),
                     'cosine': float(cosine[index]), 'logit': float(logits[index])} for index, identity in enumerate(identities)]
            experiment.table(experiment.STATE / f'geometry/{variant}_{kind}_block{block:03d}.csv', rows)
            for role in ('fit', 'dev'):
                for label in (0, 1):
                    selection = [row for row in rows if row['role'] == role and row['label'] == label]
                    summaries.append({'variant': variant, 'kind': kind, 'block': block, 'role': role, 'label': label,
                                      'images': len(selection), 'raw_feature_norm_mean': float(np.mean([row['raw_feature_norm'] for row in selection])),
                                      'raw_feature_norm_std': float(np.std([row['raw_feature_norm'] for row in selection])),
                                      'effective_feature_norm_mean': float(np.mean([row['effective_feature_norm'] for row in selection])),
                                      'raw_classifier_weight_norm': weight_norm,
                                      'effective_classifier_weight_norm': float(np.linalg.norm(effective_weights)),
                                      'mean_cosine': float(np.mean([row['cosine'] for row in selection])),
                                      'mean_logit': float(np.mean([row['logit'] for row in selection])),
                                      'maximum_reconstruction_error': maximum})
            checked += len(rows)
            del model, saved
            torch.cuda.empty_cache()
    experiment.table(experiment.STATE / 'geometry/summary.csv', summaries)
    experiment.save_json(experiment.STATE / 'geometry/verification.json', {'passed': True, 'diagnostic_originals': checked,
                         'new_training_updates': 0, 'new_test_inference': 0,
                         'source_sha256': experiment.runtime.file_sha256(Path(__file__))})
    experiment.status('requested_batch_completed', geometry_checked=True)


if __name__ == '__main__':
    main()

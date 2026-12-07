import json

import numpy as np
import torch

import content_condition_v1 as experiment
from analyze_cc1_feedback import OUT, read_csv


core = experiment.core


def main():
    target = OUT / 'branch_decomposition.json'
    core.require(not target.exists(), 'Component diagnosis already exists')
    core.reject_other_gpu_jobs()
    with core.run_lock(experiment.ROOT / 'research/gpu_operation'):
        core.setup(17)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        path, checkpoint, model = experiment.read_checkpoint(experiment.RUN)
        before = core.legacy.state_hash(model)
        rows = core.split_rows('dev', checkpoint['config'])
        loader, _ = core.evaluation_loader(rows, checkpoint['config'], ('identity',))
        predictions = []
        max_decomposition_error = 0.0
        with torch.inference_mode():
            for batch in loader:
                images = experiment.normalize(batch['images'].cuda(non_blocking=True))
                components = []
                for start in range(0, len(images), 64):
                    detail, content = model.extract(images[start:start + 64])
                    gain, bias = model.modulation(content).chunk(2, dim=1)
                    base = model.classify(detail, None)
                    interaction = (model.backbone.fc1.weight * detail * (0.1 * torch.tanh(gain))).sum(1)
                    content_only = (model.backbone.fc1.weight * (0.1 * torch.tanh(bias))).sum(1)
                    direct = model.classify(detail, content)
                    reconstructed = base + interaction + content_only
                    max_decomposition_error = max(max_decomposition_error, float((direct - reconstructed).abs().max()))
                    components.append(torch.stack([base, interaction, content_only, direct], dim=1).cpu())
                matrix = torch.cat(components)
                offset = 0
                for index, count in enumerate(batch['counts'].tolist()):
                    values = matrix[offset:offset + count].mean(0).tolist()
                    offset += count
                    predictions.append({'image_id': batch['image_ids'][index], 'label': int(batch['labels'][index]),
                                        'detail_logit': values[0], 'interaction_logit': values[1],
                                        'content_only_logit': values[2], 'full_logit': values[3], 'view_count': count})
        core.require(before == core.legacy.state_hash(model), 'Diagnosis changed weights')
        core.require(max_decomposition_error < 1e-4, 'Algebraic decomposition failed')
        saved = {row['image_id']: row for row in read_csv(experiment.OUT / 'final/candidate_dev_fp32.csv') if row['condition'] == 'identity'}
        core.require(len(predictions) == len(saved) == 1200, 'Development coverage differs')
        max_replay_error = max(abs(row['full_logit'] - float(saved[row['image_id']]['logit'])) for row in predictions)
        core.require(max_replay_error < 1e-4, 'Candidate development replay differs')
        labels = [row['label'] for row in predictions]
        modes = {'detail_only': lambda row: row['detail_logit'],
                 'detail_plus_interaction': lambda row: row['detail_logit'] + row['interaction_logit'],
                 'detail_plus_content_bias': lambda row: row['detail_logit'] + row['content_only_logit'],
                 'full': lambda row: row['full_logit']}
        metrics = {name: core.legacy.metric_values(labels, [get_logit(row) for row in predictions]) for name, get_logit in modes.items()}
        contributions = {}
        for label in (0, 1):
            group = [row for row in predictions if row['label'] == label]
            contributions[str(label)] = {field: {'mean': float(np.mean([row[field] for row in group])),
                                                'mean_absolute': float(np.mean([abs(row[field]) for row in group]))}
                                         for field in ('detail_logit', 'interaction_logit', 'content_only_logit')}
        result = {'development_only': True, 'condition': 'identity with whole-image Q75 entry', 'images': len(predictions),
                  'checkpoint_sha256': core.file_sha256(path), 'maximum_algebra_error': max_decomposition_error,
                  'maximum_saved_prediction_difference': max_replay_error, 'metrics': metrics, 'contributions_by_class': contributions,
                  'test_images_used': False, 'weights_or_threshold_changed': False,
                  'limits': 'Fixed-weight path interventions on a co-trained model; not independently trained capacity-matched baselines. Content-only bias still depends on context, but is additive rather than a detail-context interaction.'}
        experiment.csv_write(OUT / 'branch_decomposition_dev.csv', list(predictions[0]), predictions)
        core.immutable_json(target, result)
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

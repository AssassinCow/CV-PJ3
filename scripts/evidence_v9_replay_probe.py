import torch
from torch.utils.data import DataLoader

import evidence_v9_common as common
import evidence_v9_delivery as delivery
from evidence_v9_cache import Views
import mechanism_v8 as base


def main():
    base.bridge.current.setup()
    selected = common.role_rows('dev')
    model, path = delivery.model_for('LMR', 'raw', 40)
    expected = {row['image_id']: float(row['logit']) for row in common.read_rows(delivery.RUN / 'dev/raw/epoch040.csv')}
    native = base.predict(model, base.loader(base.shared.LabeledEvaluation([(row, 'raw') for row in selected]), batch_size=16), forward_batch=8)
    results = {'original_loader_max_error': max(abs(row['logit'] - expected[row['image_id']]) for row in native)}
    batches = DataLoader(Views(selected, ('raw',), probes=False), batch_size=8, num_workers=1, persistent_workers=True)
    differences = {'GPU_division': [], 'CPU_division': []}
    mismatches = {name: 0 for name in differences}
    maximum_pixel_error = 0.
    with base.bridge.inference_settings(), torch.inference_mode():
        for indices, pixels in batches:
            cpu_pixels = pixels[:, 0].float().div_(255).cuda()
            gpu_pixels = pixels[:, 0].cuda().float() / 255
            maximum_pixel_error = max(maximum_pixel_error, float((cpu_pixels - gpu_pixels).abs().max()))
            for name, images in (('GPU_division', gpu_pixels), ('CPU_division', cpu_pixels)):
                logits = model(base.normalized(images)).flatten().cpu().tolist()
                for index, logit in zip(indices.tolist(), logits):
                    previous = expected[selected[index]['image_id']]
                    differences[name].append(abs(logit - previous))
                    mismatches[name] += int((logit >= 0) != (previous >= 0))
    results.update({name: {'maximum_logit_error': max(values), 'decision_differences': mismatches[name]} for name, values in differences.items()})
    results.update(maximum_input_pixel_error=maximum_pixel_error, checkpoint_sha256=common.digest(path), new_training_updates=0)
    common.save(common.STATE / 'implementation_repairs/replay_probe.json', results)
    print(results, flush=True)


if __name__ == '__main__':
    main()

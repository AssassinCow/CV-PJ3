import hashlib
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from architecture_methods_models_v1 import MaskMedianValues
from src.data import RGB_MEAN, RGB_STD


def npr_residual(images):
    reference = images[:, :, 0::2, 0::2].repeat_interleave(2, -2).repeat_interleave(2, -1)
    return images - reference


def main():
    mean = torch.tensor(RGB_MEAN, dtype=torch.float64).reshape(1, 3, 1, 1)
    std = torch.tensor(RGB_STD, dtype=torch.float64).reshape(1, 3, 1, 1)
    original = mean.expand(1, 3, 4, 4).clone()
    positions = ((0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2))
    offsets = (-0.4, -0.3, -0.2, -0.1, 0.1, 0.2, 0.3, 0.4)
    for (vertical, horizontal), offset in zip(positions, offsets):
        original[:, :, vertical, horizontal] += offset
    original[:, :, 1, 1] += 0.1
    shifted = original + 0.1
    if not (original.min() >= 0 and shifted.max() <= 1):
        raise ValueError('Probe must not introduce clipping')
    median = MaskMedianValues().eval()
    normalized = [(image - mean) / std for image in (original, shifted)]
    npr = [npr_residual(image)[0, :, 1, 1] for image in normalized]
    masked = [(image - median(image))[0, :, 1, 1] for image in normalized]
    reference_errors, excluded = [], []
    for image, observed in zip((original, shifted), masked):
        neighbors = torch.stack([image[0, :, vertical, horizontal] for vertical, horizontal in positions], dim=1)
        with_mean_reference = torch.cat((neighbors, mean.reshape(3, 1)), dim=1).median(dim=1).values
        expected = (image[0, :, 1, 1] - with_mean_reference) / std.reshape(3)
        reference_errors.append(float((expected - observed).abs().max()))
        excluded.append((image[0, :, 1, 1] - neighbors.median(dim=1).values) / std.reshape(3))
    npr_error = float((npr[0] - npr[1]).abs().max())
    excluded_error = float((excluded[0] - excluded[1]).abs().max())
    masked_change = float((masked[0] - masked[1]).abs().max())
    if max(reference_errors) > 1e-12 or npr_error > 1e-12 or excluded_error > 1e-12 or masked_change <= 0.1:
        raise ValueError('Operator property check failed')
    result = {'passed': True, 'probe': 'synthetic_4_by_4_numeric_tensor_CPU_only', 'RGB_MEAN': list(RGB_MEAN),
              'RGB_STD': list(RGB_STD), 'RGB_brightness_shift': 0.1, 'clipping_applied': False,
              'NPR_residual_before': npr[0].tolist(), 'NPR_residual_after': npr[1].tolist(),
              'NPR_additive_shift_max_difference': npr_error,
              'masked_median_residual_before': masked[0].tolist(), 'masked_median_residual_after': masked[1].tolist(),
              'masked_median_additive_shift_max_difference': masked_change,
              'exclude_center_median_shift_max_difference': excluded_error,
              'raw_RGB_normalization_mean_reference_identity_max_error': max(reference_errors),
              'classification_effect_measured': False, 'dataset_images_read': 0, 'model_training_updates': 0,
              'test_images_or_labels_used': False, 'new_submissions': 0,
              'masked_median_implementation_sha256': hashlib.sha256((ROOT / 'scripts/architecture_methods_models_v1.py').read_bytes()).hexdigest(),
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    output = ROOT / 'research/competition_feedback_20261129/operator_affine_probe.json'
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()

"""CPU-only synthetic checks. No real data, optimizer, optimizer step, or GPU use."""
import contextlib
import io
import json
from pathlib import Path

import torch
from torch.nn import functional as F
import numpy as np

from fs_rgb_v27.models import make_model, make_pair


def run(output=None):
    torch.set_num_threads(2)
    torch.random.default_generator.manual_seed(27017)
    control, candidate = make_pair()
    original = {k: v.clone() for k, v in control.trunk.state_dict().items()}
    assert all(torch.equal(v, candidate.trunk.state_dict()[k]) for k, v in original.items())
    assert sum(p.numel() for p in control.parameters()) == 126289
    assert sum(p.numel() for p in candidate.parameters()) == 127009
    assert candidate.trunk.cbr1[0].out_channels == 16
    assert candidate.rgb_stem[0].out_channels == 16
    assert torch.count_nonzero(candidate.rgb_projection.weight) == 0
    x = torch.rand(2, 3, 64, 64)
    control.eval()
    candidate.eval()
    with torch.inference_mode():
        baseline = control(x)
        added = candidate(x)
    error = float((baseline - added).abs().max())
    assert error == 0., error
    # Verify normalization and legacy MaskMedian are preserved exactly.
    with torch.inference_mode():
        norm, residual = candidate.input_and_residual(x)
        expected = (x - candidate.mean) / candidate.std
        assert torch.equal(norm, expected)
        assert torch.equal(residual, expected - candidate.trunk.lpd(expected))
    control.train()
    candidate.train()
    rng = torch.random.get_rng_state()
    a = control(x)
    torch.random.set_rng_state(rng)
    b = candidate(x)
    train_error = float((a.detach() - b.detach()).abs().max())
    assert train_error == 0., train_error
    assert all(torch.equal(v, candidate.trunk.state_dict()[k]) for k, v in control.trunk.state_dict().items())
    # At zero projection: projection learns first; upstream RGB stem has zero first-pass gradient by design.
    candidate.zero_grad(set_to_none=True)
    F.binary_cross_entropy_with_logits(b, torch.tensor([0., 1.])).backward()
    projection_grad = float(candidate.rgb_projection.weight.grad.norm())
    stem_zero_grad = float(candidate.rgb_stem[0].weight.grad.norm())
    assert projection_grad > 0 and stem_zero_grad == 0.
    assert all(torch.equal(v, candidate.trunk.state_dict()[k]) for k, v in control.trunk.state_dict().items())
    # A separate disposable probe manually sets a projection; no optimization is performed.
    probe = make_model('rgb')
    with torch.no_grad():
        probe.rgb_projection.weight.copy_(torch.eye(16).reshape(16, 16, 1, 1) * .01)
    probe.eval()
    probe.zero_grad(set_to_none=True)
    F.binary_cross_entropy_with_logits(probe(x), torch.tensor([0., 1.])).backward()
    unlocked_grad = float(probe.rgb_stem[0].weight.grad.norm())
    assert unlocked_grad > 0.
    # Checkpoint compatibility using RAM only; never save synthetic model weights to disk.
    buffer = io.BytesIO()
    torch.save(probe.state_dict(), buffer)
    buffer.seek(0)
    reloaded = make_model('rgb').eval()
    reloaded.load_state_dict(torch.load(buffer, weights_only=True), strict=True)
    with torch.inference_mode():
        assert torch.equal(probe(x), reloaded(x))
    full = torch.rand(1, 3, 512, 512)
    reloaded.capture_stats = True
    captured = {}
    hook = reloaded.trunk.feature.register_forward_hook(lambda m, args, y: captured.update(features=list(y.shape)))
    with torch.inference_mode():
        full_output = reloaded(full)
    hook.remove()
    assert full_output.shape == (1,) and torch.isfinite(full_output).all()
    assert captured['features'] == [1, 128, 64, 64]
    with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16):
        reloaded(x)
    assert reloaded.last_stats['normalized_dtype'] == reloaded.last_stats['residual_dtype'] == 'torch.float32'
    # Creating the RGB branch must not change the common base initialized with the same seed.
    separate_control, separate_rgb = make_model('control'), make_model('rgb')
    assert all(torch.equal(v, separate_rgb.trunk.state_dict()[k]) for k, v in separate_control.trunk.state_dict().items())
    pair_again = make_pair()[1]
    assert all(torch.equal(v, pair_again.state_dict()[k]) for k, v in separate_rgb.state_dict().items())
    from fs_rgb_v27.entry import main
    blocked = []
    for phase in ('train', 'finish'):
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                main([phase])
            except SystemExit as exc:
                assert exc.code == 2
                blocked.append(phase)
            else:
                raise AssertionError('Training/inference authorization guard did not block ' + phase)
    from fs_rgb_v27.data import full_frame_pixels, source
    synthetic = (np.arange(512 * 512 * 3, dtype=np.uint32) % 251).astype(np.uint8).reshape(512, 512, 3)
    pixels_a, params_a = full_frame_pixels(synthetic, 123, 5)
    pixels_b, params_b = full_frame_pixels(synthetic, 123, 5)
    assert pixels_a.shape == (512, 512, 3) and np.array_equal(pixels_a, pixels_b)
    assert params_a == params_b and 'coordinates_yx' not in params_a
    assert np.array_equal(pixels_a, source.transform(synthetic, source.ticket(123, 5)))
    from fs_rgb_v27.runner import validate_config, rate, predict
    config = json.loads((Path(__file__).resolve().parents[2] / 'configs/fs_rgb_v27.json').read_text(encoding='utf8'))
    validate_config(config)
    assert abs(rate(399, config) - 3e-4) < 1e-12 and abs(rate(11999, config) - 2e-5) < 1e-12
    class DirectionalProbe(torch.nn.Module):
        def forward(self, inputs):
            return inputs[:, 0, 0, 0] * 4 - 2
    small = torch.rand(3, 3, 8, 8)
    fake = DirectionalProbe()
    with torch.inference_mode():
        actual = torch.sigmoid(predict(fake, small, tta=True))
        views = []
        for index in range(8):
            view = torch.rot90(small, index % 4, (-2, -1))
            if index >= 4:
                view = view.flip(-1)
            views.append(torch.sigmoid(fake(view).double()))
        expected_tta = torch.stack(views).mean(0)
    tta_error = float((actual - expected_tta).abs().max())
    assert tta_error < 1e-12
    receipt = {'passed': True, 'control_parameters': 126289, 'rgb_parameters': 127009,
        'added_parameters': 720, 'relative_parameter_increase_percent': 720 / 126289 * 100,
        'original_16_residual_channels_preserved': True, 'additional_RGB_channels': 16,
        'shared_trunk_initial_tensors_identical': True, 'zero_projection_eval_output_max_error': error,
        'zero_projection_train_output_max_error_with_matched_rng': train_error,
        'projection_first_backward_gradient_norm': projection_grad,
        'RGB_stem_first_backward_gradient_norm': stem_zero_grad,
        'RGB_stem_gradient_after_manual_nonzero_projection': unlocked_grad,
        'manual_projection_is_disposable_synthetic_probe_not_optimizer_update': True,
        'RAM_only_checkpoint_roundtrip_exact': True, 'full512_feature_shape': captured['features'],
        'FP32_normalization_and_MaskMedian_under_BF16_autocast': True,
        'synthetic_full_frame_matches_V26_processing_without_cropping': True,
        'configuration_and_schedule_checked': True, 'D4_probability_mean_max_error': tta_error,
        'blocked_commands_without_start_training_flag': blocked,
        'real_dataset_opened': False, 'historical_checkpoint_loaded': False, 'GPU_used': False,
        'optimizer_created': False, 'optimizer_steps': 0, 'PPT_modified': False}
    if output is not None:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf8')
    return receipt

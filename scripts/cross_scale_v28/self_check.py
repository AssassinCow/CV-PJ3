"""Synthetic CPU architecture/gradient checks; no optimizer or image dataset."""
import io
import json
from pathlib import Path

import torch
from torch import nn

from scripts.architecture_methods_models_v1 import Ferret
from scripts.cross_scale_v28.models import CSRConv, build_model, parameter_report
from scripts.cross_scale_v28.selection import select, cma_preferred, bn_choice


def main():
    torch.set_num_threads(2)
    torch.manual_seed(17)
    original = Ferret().eval()
    base_state = {k: t.clone() for k, t in original.state_dict().items()}
    post_original_rng = torch.get_rng_state().clone()
    model = build_model(17).eval()
    assert torch.equal(torch.get_rng_state(), post_original_rng)
    state = model.state_dict()
    assert all(torch.equal(t, state[k]) for k, t in base_state.items())
    report = parameter_report(model)
    assert report['parameters'] == 141649
    assert report['relation_parameters'] == 15360
    assert report['BN_count'] == 12 and report['relation_blocks'] == 4
    assert all(m.momentum == .1 and m.eps == 1e-5 for m in model.modules() if isinstance(m, nn.BatchNorm2d))
    synthetic = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        ref, actual = original(synthetic), model(synthetic)
    assert torch.equal(ref, actual), (ref-actual).abs().max().item()
    shapes, handles = {}, []
    for si, bi in ((0, 0), (0, 1), (1, 0), (1, 1)):
        key = f'{si}.{bi}'
        handles.append(model.feature[si][bi].register_forward_hook(
            lambda module, inputs, output, key=key: shapes.update({key: list(output.shape)})))
    with torch.no_grad():
        model(synthetic)
    for h in handles:
        h.remove()
    assert shapes == {'0.0': [2, 64, 16, 16], '0.1': [2, 64, 16, 16],
                      '1.0': [2, 128, 8, 8], '1.1': [2, 128, 8, 8]}
    # A backward probe is not training: no optimizer, parameter updates or BN updates.
    model.zero_grad(set_to_none=True)
    model(synthetic).sum().backward()
    blocks = [m for m in model.modules() if isinstance(m, CSRConv)]
    assert all(m.relation_out.weight.grad.abs().sum() > 0 for m in blocks)
    assert all(m.relation_q.weight.grad.abs().sum() == 0 for m in blocks)
    # Nonzero initialization probe on the disposable CPU model checks upstream gradient paths.
    with torch.no_grad():
        for m in blocks:
            nn.init.normal_(m.relation_out.weight, std=.01)
    model.zero_grad(set_to_none=True)
    model(synthetic).sum().backward()
    assert all(m.relation_q.weight.grad.abs().sum() > 0 for m in blocks)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    rebuilt = build_model(17).eval()
    rebuilt.load_state_dict(torch.load(buffer, map_location='cpu', weights_only=True), strict=True)
    with torch.no_grad():
        assert torch.equal(model(synthetic), rebuilt(synthetic))
    from scripts.cross_scale_v28 import common as c
    config = c.configuration()
    assert isinstance(config['training_enabled'], bool) and not config['automatic_test_export']
    def summary(bce, raw_ba, g_ba, g_auc):
        return {'raw': {'BCE': bce, 'BA': raw_ba}, 'G': {'BA': g_ba, 'AUC': g_auc}}
    toy = [{'block': 10, 'summary': summary(.04, .95, .80, .90)},
           {'block': 21, 'summary': summary(.05, .96, .82, .91)},
           {'block': 40, 'summary': summary(.07, .93, .79, .89)}]
    selection = select(toy)
    assert selection['roles']['RAW_BCE']['block'] == 10
    assert selection['primary_block'] == 21
    assert cma_preferred(toy[1]['summary'], summary(.049, .961, .82, .91))
    assert not cma_preferred(toy[1]['summary'], summary(.045, .96, .82, .90))
    risk = bn_choice(summary(.09942, .9583, .736, .9249), summary(.10825, .9633, .827, .9428))
    assert risk['state'] == 'CMA' and risk['reason'] == 'processing_risk_guard'
    assert bn_choice(summary(.1, .96, .8, .94), summary(.11, .95, .85, .94))['state'] == 'raw'
    assert bn_choice(summary(.1, .96, .8, .94), summary(.11, .96, .85, .93))['state'] == 'raw'
    for layer in blocks:
        layer.capture_diagnostics = True
    with torch.no_grad():
        model(synthetic)
    assert all('relation_to_base_RMS' in layer.last_diagnostics for layer in blocks)
    assert all(all(__import__('math').isfinite(v) for v in layer.last_diagnostics.values()) for layer in blocks)
    # Test the closed entry before its runner/GPU path is imported.
    import sys
    from scripts.cross_scale_v28.entry import main as entry
    saved_argv = sys.argv
    try:
        sys.argv = ['entry', 'train']
        try:
            entry()
            raise AssertionError('Disabled training was accepted')
        except RuntimeError as error:
            assert 'Training disabled' in str(error)
    finally:
        sys.argv = saved_argv
    assert not torch.cuda.is_initialized()
    root = Path(__file__).resolve().parents[2]
    output = root / 'research/fs_architecture_review_20261210/v28_model_CPU_checks.json'
    receipt = {**report, 'status': 'PASS_SYNTHETIC_CPU_ONLY',
               'shared_initial_state_exact': True, 'shared_CPU_rng_preserved': True,
               'zero_projection_output_exact': True, 'gradient_paths_checked': True,
               'strict_state_roundtrip_exact': True, 'synthetic_block_shapes': shapes,
               'selection_and_BN_tradeoff_checks': True, 'closed_train_entry_checked': True,
               'CUDA_initialized': False,
               'training_updates': 0, 'real_image_inference': False,
               'GPU_memory_and_throughput_checked': False, 'effectiveness': 'UNVERIFIED'}
    output.write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    print(json.dumps({k: receipt[k] for k in ('status', 'parameters', 'relation_parameters',
                     'BN_count', 'relation_blocks', 'training_updates')}, ensure_ascii=False))


if __name__ == '__main__':
    main()

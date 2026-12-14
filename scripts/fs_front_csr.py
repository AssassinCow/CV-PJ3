"""Compose the V35-B front end with the V28 CSR backbone."""

import csv
from pathlib import Path

import torch

from scripts.architecture_methods_models_v1 import Ferret
from scripts.cross_scale_v28.models import CSRConv, build_model as build_cr
from mscr_ferret.model import FrontDualFerret, build_model


@torch.inference_mode()
def self_check():
    """Verify structure and identity reductions on an even synthetic input."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        baseline = Ferret(dim=32).eval()
        torch.random.default_generator.manual_seed(17)
        front_only = FrontDualFerret().eval()
        cr_only = build_cr().eval()
        combined = build_model().eval()
        images = torch.randn(2, 3, 32, 32)

    table = Path(__file__).resolve().parents[1] / 'results/report_results.csv'
    with table.open(encoding='utf-8-sig', newline='') as stream:
        expected = {r['model_id']: int(r['parameter_count']) for r in csv.DictReader(stream)
                    if r['comparison'] == 'architecture'}
    models = {'FS': baseline, 'MS': front_only, 'CR': cr_only, 'MSCR': combined}
    counts = {k: sum(p.numel() for p in m.parameters() if p.requires_grad) for k, m in models.items()}
    assert counts == expected, (counts, expected)
    for model in (cr_only, combined):
        blocks = [m for m in model.modules() if isinstance(m, CSRConv)]
        assert len(blocks) == 4 and all(torch.count_nonzero(m.relation_out.weight) == 0 for m in blocks)
    torch.testing.assert_close(cr_only(images), baseline(images), rtol=0, atol=0)
    torch.testing.assert_close(combined(images), front_only(images), rtol=0, atol=0)
    combined.intervention = 'off'
    torch.testing.assert_close(combined(images), baseline(images), rtol=0, atol=0)
    combined.intervention = 'normal'
    logits = combined(torch.zeros(1, 3, 512, 512))
    assert logits.shape == (1, 1) and torch.isfinite(logits).all()
    print('OK:', counts, 'four CSR blocks, exact initialization reductions, finite 512x512 output')


if __name__ == '__main__':
    self_check()

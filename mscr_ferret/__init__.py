"""Inference API for MSCR-Ferret."""

def build_model(seed=17):
    """Build an untrained MSCR-Ferret for normalized NCHW RGB input."""
    from .model import build_model as build_mscr

    return build_mscr(seed)

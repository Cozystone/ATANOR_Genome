"""Fold a fixed orthogonal sensor frame into a nonadaptive ATCU."""
from copy import deepcopy
import torch


@torch.no_grad()
def sensory_cell(cell, frame):
    """Caller supplies orthogonal R. Recompile after any slow change."""
    if cell.adaptive:
        raise ValueError("state-conditioned action vectors require a separate derivation")
    out = deepcopy(cell).eval().requires_grad_(False)
    for bank in (out.u, out.v, out.w):
        bank.copy_(bank @ frame.mT)
    return out

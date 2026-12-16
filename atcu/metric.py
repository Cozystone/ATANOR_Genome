"""Causal synaptic statistic and a learned spectral response."""
import torch as t
from torch import nn


class MetricRule(nn.Module):
    def __init__(self, mode="direction"):
        super().__init__()
        self.mode = mode
        if mode not in ("direction", "rate", "inverse", "delta", "diagonal"):
            raise ValueError(mode)
        self.power = nn.Parameter(t.tensor(-1. if mode == "inverse" else 0., dtype=t.double),
                                  requires_grad=mode in ("direction", "rate", "diagonal"))

    @staticmethod
    def blank(x):
        return t.zeros_like(x), x.new_zeros(len(x), x.size(-1), x.size(-1))

    def observe(self, state, x, y):
        w, c = state
        # An uncentered second moment of inputs. No outcomes or sample list in c.
        c = c + x.unsqueeze(-1)*x.unsqueeze(-2)
        if self.mode == "diagonal":
            c = t.diag_embed(c.diagonal(dim1=-2, dim2=-1))
        lam, u = t.linalg.eigh(c)
        tol = t.finfo(x.dtype).eps*x.size(-1)*lam[:, -1:]
        keep = lam > tol
        logs = t.where(keep, lam, 1.).log()
        scale = (self.power*logs).exp()*keep
        proj = (x[:, None] @ u).squeeze(1)
        direction = (u @ (proj*scale).unsqueeze(-1)).squeeze(-1)
        gain = (direction*x).sum(-1, keepdim=True)
        if self.mode == "rate":
            direction = x*gain/x.square().sum(-1, keepdim=True).clamp_min(t.finfo(x.dtype).eps)
        else:
            direction = direction/gain.clamp_min(t.finfo(x.dtype).eps)
        error = y-(w*x).sum(-1)
        return w+direction*error[:, None], c

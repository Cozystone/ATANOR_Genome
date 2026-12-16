"""An action-conditioned latent transition, with no sensor or task semantics."""
import torch
from torch import nn


def dot(x, y):
    return (x * y).sum(dim=-1, keepdim=True)


def transition(h, u, v, w):
    """Apply a plane Cayley transform and a nonexpansive rank-one factor."""
    def skew(x):
        return dot(x, u) * v - dot(x, v) * u

    k = skew(h)
    area2 = (dot(u, u) * dot(v, v) - dot(u, v).square()).clamp_min(0)
    z = h + 2 * (k + skew(k)) / (1 + area2)
    return z - 2 * dot(z, w) * w / (1 + dot(w, w))


class ATCU(nn.Module):
    """Map state [..., width] and a long action tensor [...] to the next state.

    The optional adaptive variant modulates all three directions by the state.
    A surrounding model must supply the initial observation and any corrections.
    """

    def __init__(self, actions: int, width: int, *, adaptive: bool = False):
        super().__init__()
        if actions < 1 or width < 2:
            raise ValueError("Need at least one action and two state dimensions")
        self.adaptive = adaptive
        self.u = nn.Parameter(torch.empty(actions, width))
        nn.init.orthogonal_(self.u)
        self.v = nn.Parameter(torch.zeros_like(self.u))
        self.w = nn.Parameter(torch.randn_like(self.u) / width**0.5)

    def forward(self, h, action):
        if h.shape[:-1] != action.shape or h.shape[-1] != self.u.shape[-1]:
            raise ValueError("Expected state [..., width] and action [...]")
        if action.dtype != torch.long:
            raise TypeError("Action indices must be torch.long")
        u, v, w = (torch.nn.functional.embedding(action, bank)
                   for bank in (self.u, self.v, self.w))
        if self.adaptive:
            gain = 1 + h.tanh()
            u, v, w = u * gain, v * gain, w * gain
        return transition(h, u, v, w)

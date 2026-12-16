"""Research-only fast synapse. The slow rule is trained across fresh streams."""
import torch
from torch import nn


class PlasticReadout(nn.Module):
    """One fast weight per input. State is explicit and local to each stream."""

    def __init__(self, mode):
        super().__init__()
        if mode not in ("frozen", "delta", "rate", "joint"):
            raise ValueError(mode)
        self.mode = mode
        if mode in ("rate", "joint"):
            self.rule = nn.Sequential(nn.Linear(3, 16), nn.Tanh(), nn.Linear(16, 2))

    def forward(self, w, x):
        return (w * x).sum(-1)

    def observe(self, w, x, y):
        """Call only after the outcome y becomes available. Unit inputs assumed."""
        if self.mode == "frozen":
            return w
        p = self(w, x)
        e = y - p
        if self.mode == "delta":
            return w + e[:, None] * x
        features = torch.stack([p * y, e.square(), w.square().sum(-1)], -1)
        alpha, beta = self.rule(features).unbind(-1)
        if self.mode == "rate":
            return w + alpha[:, None] * e[:, None] * x
        # The learned coefficients can adjust the old component perpendicular to x.
        perpendicular = w - p[:, None] * x
        return w + alpha[:, None] * e[:, None] * x + beta.tanh()[:, None] * perpendicular

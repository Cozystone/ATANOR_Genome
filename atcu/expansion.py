"""E03-B: learn a feature map, then use plain delta in that feature space."""
import torch as t
from torch import nn
from torch.nn.functional import normalize, relu


class Expansion(nn.Module):
    def __init__(self, kind, width=64):
        super().__init__()
        self.kind = kind
        self.bank = nn.Parameter(t.randn(8, width), requires_grad=kind != "frozen")
        self.log_scale = nn.Parameter(t.zeros(()), requires_grad=kind in ("wave", "sparse"))
        self.threshold = nn.Parameter(t.zeros(()), requires_grad=kind in ("rectify", "sparse"))

    def forward(self, x):
        z = x @ self.bank
        if self.kind in ("sparse", "wave", "frozen"):
            z = (self.log_scale.exp()*z).sin()
        if self.kind in ("sparse", "rectify"):
            # Positive and negative neurons share a threshold, initialized at zero.
            z = relu(z-self.threshold) - relu(-z-self.threshold)
        return normalize(z, dim=-1)

"""Identity-initialized neural modulation, shared by every sensory transition."""

import torch as t
from torch import nn


class Modulated(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base.requires_grad_(False)
        d = base.hidden_size
        self.gain = nn.Sequential(
            nn.Linear(2 * d + base.input_size, d), nn.SiLU(), nn.Linear(d, 1)
        ).to(base.weight_ih_l0)
        nn.init.zeros_(self.gain[-1].weight)
        nn.init.zeros_(self.gain[-1].bias)

    def forward(self, x, h=None):
        if h is None:
            h = x.new_zeros(1, len(x), self.base.hidden_size)
        out = []
        for part in x.split(1, dim=1):
            _, proposal = self.base(part, h)
            gain = self.gain(t.cat([h, proposal, part.transpose(0, 1)], -1))
            h = proposal * (1 + gain.tanh()).clamp(max=1)
            out.append(h[0])
        return t.stack(out, 1), h

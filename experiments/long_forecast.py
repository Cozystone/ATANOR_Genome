"""A shared cost-dependent predictor for the long component only."""

import torch as t
from torch import nn
from .rest_motor import alphabet
from .free_contact import WIDTH, DRAIN


class LongForecast(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.register_buffer("cost", t.tensor(list(map(len, alphabet()))) * DRAIN)
        self.delta = nn.Sequential(
            nn.Linear(WIDTH + 11, 48), nn.SiLU(), nn.Linear(48, 1)
        )
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, x):
        y = self.base(x)
        if x.size(-2) != len(self.cost):
            # A single command is read only for its original near prediction.
            return y
        z = t.cat([x, y, self.cost.expand_as(y[..., 0])[..., None]], -1)
        return t.stack([y[..., 0], y[..., 1] + self.delta(z).squeeze(-1)], -1)

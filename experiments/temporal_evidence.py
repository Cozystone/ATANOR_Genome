"""Retrospective scoring only. No scoring state reaches the agent."""

import torch as t
from .motor_copy import trial, recall


class Evidence:
    def __init__(self, seed):
        self.rows = []
        self.g = t.Generator().manual_seed(505000 + seed)

    def __call__(self, m, core, state, e, h, obs, ctx, f):
        proposal, _ = m.update(core.cell, state, e, h, obs, ctx, True)
        forecast = m.monitor(h).squeeze(-1)
        err = (forecast * obs[:, :1] - obs[:, 1:4].sum(1, True)).square()
        drift = (forecast - m.monitor(recall(proposal, e)).squeeze(-1)).square()
        sign = 1 - 2 * f
        gap = (err[:, 1] - err[:, 0]) * sign
        random = 1 - 2 * t.randint(2, f.shape, generator=self.g)
        self.rows.append(
            t.stack([gap, (drift[:, 1] - drift[:, 0]) * sign, gap * random])
        )


if __name__ == "__main__":
    for seed in (1, 2):
        evidence = Evidence(seed)
        trial(seed, False, evidence)
        gaps = t.stack(evidence.rows)
        print(
            seed,
            (0.5 + 0.5 * t.cat([gaps.sum(0), gaps[-1, :1]]).sign().mean(1)).tolist(),
        )

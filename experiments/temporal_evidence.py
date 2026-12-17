"""Retrospective scoring only. No scoring state reaches the agent."""

import torch as t
from .motor_copy import trial, recall, command


class Evidence:
    def __init__(self, seed):
        self.rows = []
        self.metrics = []
        self.errors = []
        self.g = t.Generator().manual_seed(505000 + seed)

    def __call__(self, m, core, state, e, h, obs, ctx, f):
        proposal, _ = m.update(core.cell, state, e, h, obs, ctx, True)
        forecast = m.monitor(h).squeeze(-1)
        err = (forecast * obs[:, :1] - obs[:, 1:4].sum(1, True)).square()
        drift = (forecast - m.monitor(recall(proposal, e)).squeeze(-1)).square()
        sign = 1 - 2 * f
        gap = (err[:, 1] - err[:, 0]) * sign
        random = 1 - 2 * t.randint(2, f.shape, generator=self.g)
        if len(self.rows) == 63:
            lower = t.stack(self.errors).sum(0).argmin(1)
            prior = t.stack(self.rows)[:, 0].sum(0)
            w = m.weights(ctx)

            def compare(weights, evidence):
                share = weights.gather(1, f[:, None]).squeeze(1)
                return [
                    float(x.mean())
                    for x in (
                        share,
                        0.5 + 0.5 * (share - 0.5).sign(),
                        0.5 + 0.5 * evidence.sign(),
                    )
                ]

            self.metrics.append(compare(w, prior))
            natural = command(core.first((h * w.unsqueeze(-1)).sum(1)))
            alternative = command(core.first(h[t.arange(len(f)), lower]))
            self.changed = float(
                ((natural != alternative).flatten() & (prior != 0)).float().mean()
            )
            _, after = m.update(core.cell, state, e, h, obs, ctx)
            self.metrics.append(compare(m.weights(after), prior + gap))
        self.errors.append(err)
        self.rows.append(
            t.stack([gap, (drift[:, 1] - drift[:, 0]) * sign, gap * random])
        )


if __name__ == "__main__":
    for seed in (1, 2):
        evidence = Evidence(seed)
        trial(seed, False, evidence)
        print(evidence.metrics, evidence.changed)
        gaps = t.stack(evidence.rows)
        print(
            seed,
            (0.5 + 0.5 * t.cat([gaps.sum(0), gaps[-1, :1]]).sign().mean(1)).tolist(),
        )

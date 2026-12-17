"""Predict directional error moments. No action direction is prescribed."""

import json
import sys
from pathlib import Path

import torch as t
from torch import nn
from torch.nn.functional import normalize

from .self_monitor import D, Loop, advance, batch, dot, learn, stats


class Moments(Loop):
    def __init__(self, quadratic):
        super().__init__()
        self.quadratic = quadratic
        self.monitor[-1] = nn.Linear(64, D + D * D)
        self.motor[0] = nn.Linear(32 + D + D * D, 64)

    def estimate(self, h, w):
        z = super().estimate(h, w)
        a = z[:, D:].reshape(-1, D, D)
        sym = (a + a.transpose(1, 2)) / 2
        return t.cat((z[:, :D], sym.flatten(1) * self.quadratic), 1)


def fit(i, enabled):
    t.manual_seed(i)
    m = Moments(enabled)
    opt = t.optim.Adam(m.parameters())
    for j in range(3000):
        law, w, h = batch(m, 128, zero=bool(j % 2))
        loss = 0
        for _ in range(2):
            q = normalize(t.randn_like(w), dim=-1)
            e = m.estimate(h, w.detach())
            diff = dot(law, q) - dot(w.detach(), q)
            loss = loss + (dot(e[:, :D], q) - diff).square().mean()
            if enabled:
                moment = dot(e[:, D:], (q[:, :, None] * q[:, None, :]).flatten(1))
                loss = loss + (moment - diff.square()).square().mean()
            w, h, _ = advance(m, law, w, h, e)
            v = normalize(t.randn_like(w), dim=-1)
            loss = loss + dot(w - law, v).square().mean()
            w = w.detach()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return m


@t.no_grad()
def test(models, i, zero):
    out = {}
    errors = []
    for name, m in models.items():
        t.manual_seed(910000 + i)
        law, w, h = batch(m, 4096, zero=zero)

        def err(x,law=law):
            return (x - law).square().mean(1)

        rnd = normalize(t.randn_like(w), dim=-1)
        base = err(learn(w, rnd, dot(law, rnd)))
        e = m.estimate(h, w)
        a, h1, _ = advance(m, law, w, h, e)
        b, _, _ = advance(m, law, w, h, e.reshape(4096, 2, -1).flip(1).reshape_as(e))
        c, _, _ = advance(m, law, a, h1, m.estimate(h1, a))
        d, _, _ = advance(m, law, a, h1, e)
        errors.append(err(a))
        out[name] = {
            "first": err(a).mean().item(),
            "second": err(c).mean().item(),
            "random": base.mean().item(),
            "gain": stats(base - err(a)),
            "refresh": stats(err(d) - err(c)),
            "swap": stats(err(b) - err(a)),
        }
    out["moment_gain"] = stats(errors[0] - errors[1])
    return out


if __name__ == "__main__":
    t.set_num_threads(1)
    i = int(sys.argv[1])
    models = {name: fit(i, j) for j, name in enumerate(("signed", "both"))}
    results = {str(z): test(models, i, z) for z in (False, True)}
    Path(f"results/self_monitor/moments_{i}.json").write_text(
        json.dumps(results, indent=2)
    )
    print(i, results["True"])
    for name, m in models.items():
        t.save(m.state_dict(), f"runs/moments_{name}_{i}.pt")

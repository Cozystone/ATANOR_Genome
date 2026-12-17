"""Matched external histories, private synapses. Only sensory supervision."""

import json
import sys
from pathlib import Path

import torch as t
from torch import nn
from torch.nn.functional import normalize

D = 6


def dot(a, b):
    return (a * b).sum(-1, keepdim=True)


def learn(w, a, y):
    # One SGD step on half squared error for a unit-norm stimulus.
    return w + a * (y - dot(w, a))


class Loop(nn.Module):
    def __init__(self):
        super().__init__()
        self.history = nn.GRUCell(D + 1, 32)
        self.monitor = nn.Sequential(nn.Linear(32 + D, 64), nn.SiLU(), nn.Linear(64, D))
        self.motor = nn.Sequential(nn.Linear(32 + D, 64), nn.SiLU(), nn.Linear(64, D))

    def see(self, h, a, y):
        return self.history(t.cat((a, y), -1), h)

    def estimate(self, h, w):
        return self.monitor(t.cat((h, w), -1))

    def act(self, h, e):
        if not getattr(self, "direct", False):
            h, e = h.detach(), e.detach()
        return normalize(self.motor(t.cat((h, e), -1)), dim=-1)


def batch(model, n, rotated=False, identical=False, zero=False):
    # Adjacent pairs have identical plant and input tapes.
    law = t.randn(n, D).repeat_interleave(2, 0)
    w = t.randn(2 * n, D)
    if zero:
        w.zero_()
    if identical:
        w = w[::2].repeat_interleave(2, 0)
    h = w.new_zeros(2 * n, 32)
    tape = normalize(t.randn(n, 4, D), dim=-1)
    if rotated:
        tape = t.linalg.qr(t.randn(n, D, D)).Q[:, :4]
    for a in tape.repeat_interleave(2, 0).unbind(1):
        y = dot(law, a)
        w = learn(w, a, y)
        h = model.see(h, a, y)
    return law, w, h


def advance(model, law, w, h, e):
    a = model.act(h, e)
    y = dot(law, a)
    return learn(w, a, y), model.see(h, a.detach(), y.detach()), a


def train(seed, direct=False):
    t.manual_seed(seed)
    m = Loop()
    m.direct = direct
    opt = t.optim.Adam(m.parameters())
    for i in range(3000):
        law, w, h = batch(m, 128)
        loss = 0
        for _ in range(2):
            e = m.estimate(h, w.detach())
            query = normalize(t.randn_like(w), dim=-1)
            loss = (
                loss
                + (not direct)
                * (dot(e, query) - (dot(law, query) - dot(w.detach(), query)))
                .square()
                .mean()
            )

            w, h, _ = advance(m, law, w, h, e)
            test = normalize(t.randn_like(w), dim=-1)
            loss = loss + (dot(w, test) - dot(law, test)).square().mean()
            w = w.detach()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 1000 == 0:
            print(seed, i, loss.item(), flush=True)
    return m


def swap(x):
    return x.reshape(-1, 2, D).flip(1).reshape_as(x)


def stats(x):
    means = x.reshape(-1, 2).mean(1)
    return [
        means.mean().item(),
        (means.mean() - 1.96 * means.std() / len(means) ** 0.5).item(),
    ]


@t.no_grad()
def test(m, seed, rotated=False, identical=False, zero=False):
    t.manual_seed(880000 + seed)
    law, w, h = batch(m, 4096, rotated, identical)
    assert t.equal(h[::2], h[1::2])
    e = m.estimate(h, w)
    own, h1, a = advance(m, law, w, h, e)
    other, _, b = advance(m, law, w, h, swap(e))
    new = m.estimate(h1, own)
    fresh, _, _ = advance(m, law, own, h1, new)
    stale, _, _ = advance(m, law, own, h1, e)

    # Exact expected MSE over isotropic unit test inputs. Evaluation only.
    def err(x):
        return (x - law).square().mean(1)

    return {
        "before": err(w).mean().item(),
        "own": err(own).mean().item(),
        "other": err(other).mean().item(),
        "second": err(fresh).mean().item(),
        "stale": err(stale).mean().item(),
        "own_gain": stats(err(w) - err(own)),
        "swap_cost": stats(err(other) - err(own)),
        "monitor_swap_cost": stats(err(w + swap(e)) - err(w + e)),
        "refresh_gain": stats(err(stale) - err(fresh)),
        "move_change": (a - b).norm(dim=-1).mean().item(),
    }


if __name__ == "__main__":
    t.set_num_threads(1)
    i = int(sys.argv[1])
    m = train(i)
    root = Path("results/self_monitor")
    root.mkdir(exist_ok=True)
    data = {
        "base": test(m, i),
        "orthogonal": test(m, i, True),
        "identical": test(m, i, identical=True),
    }
    print(data["base"])
    (root / f"{i}.json").write_text(json.dumps(data, indent=2))
    t.save(m.state_dict(), f"runs/self_monitor_{i}.pt")

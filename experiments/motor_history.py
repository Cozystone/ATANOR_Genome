"""Predict terminal contact using the history of completed motions."""

import numpy as np
import torch as t
from torch import nn
from .terminal import Terminal, P, F, frames, grid, delayed_grid


class History(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = nn.GRU(6, 16, batch_first=True)
        self.read = nn.Linear(16, 2)

    def forward(self, history, state=None):
        y, state = self.cell(history, state)
        return self.read(y).sigmoid(), state


def expert(seed, name):
    m = Terminal(seed, "extend", "causal_")
    m.load_state_dict(t.load(f"runs/{name}_{seed}.pt", weights_only=True))
    return m.requires_grad_(False)


def train(seed, audit=False):
    a, b = [expert(seed, name).cuda() for name in ("curved", "mixed")]
    t.manual_seed(975000 + seed)
    nets = [History().cuda() for _ in range(2)]
    nets[1].load_state_dict(nets[0].state_dict())
    opts = [t.optim.Adam(m.parameters()) for m in nets]
    basis = t.tensor(
        np.array(grid() + list(delayed_grid())), device="cuda", dtype=t.float
    )
    n, l = 32, 16
    count = n * l

    def rand(*shape):
        return t.rand(*shape, device="cuda")

    def sample(menu):
        return t.tensor(menu, device="cuda", dtype=t.float)[
            t.randint(len(menu), (count,), device="cuda")
        ]

    if audit:
        t.manual_seed(981500 + seed)
        totals = t.zeros(2, 5, device="cuda")
    for i in range(128 if audit else 4000):
        ids = t.randint(4, (n,), device="cuda")
        q = basis[ids].repeat_interleave(l, 0)
        curve = (rand(n) * 2 - 0.5).repeat_interleave(l)
        sign = (rand(count) > 0.5).float() * 2 - 1
        g = rand(count) * 2 - 1
        f = nn.functional.normalize(t.randn(count, 16, device="cuda"))
        h = a.eye(nn.functional.avg_pool2d(frames(f, g, False), 8))
        u = t.stack([sample(P), sample(P), sample(F)], 1)
        force = (
            sign[:, None]
            * u
            * (1 + curve[:, None])
            / (1 + curve[:, None] * u.abs() / float(P[-1]))
        )
        pos = (force[:, :, None] * q[:, :, [2, 5, 13]]).sum(1)
        z = t.diff(pos, dim=1, prepend=t.zeros_like(pos[:, :1]))
        history = t.stack([u, z], 2).flatten(1)
        target = (2 * ((g - pos[:, 2]) / 2).sin().abs() <= 0.21).float()

        def scores(m):
            return t.stack([m.scores(h, j, history[:, : 2 * j + 1]) for j in (1, 2)], 1)

        left, right = scores(a), scores(b)
        if audit:
            losses = t.cat(
                [
                    nn.functional.binary_cross_entropy_with_logits(
                        logits, target[:, None].expand(-1, 2), reduction="none"
                    )
                    for logits in (left, right)
                ],
                1,
            )
            for k in (0, 1):
                mask = (ids // 2 == k).repeat_interleave(l)
                totals[k, :4] += losses[mask].sum(0)
                totals[k, 4] += mask.sum()
            continue
        past = nn.functional.pad(history.view(n, l, 6)[:, :-1], (0, 0, 1, 0))
        for k, (net, opt) in enumerate(zip(nets, opts)):
            weight = net(past if not k else past.roll(1, 0))[0].reshape(count, 2)
            loss = nn.functional.binary_cross_entropy_with_logits(
                t.lerp(left, right, weight), target[:, None].expand(-1, 2)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            if i % 1000 == 0:
                print(seed, k, i, loss.item(), flush=True)
    if audit:
        print(seed, (totals[:, :4] / totals[:, 4:]).cpu().numpy())
        return
    for k, m in enumerate(nets):
        t.save(m.cpu().state_dict(), f"runs/history{k}_{seed}.pt")


if __name__ == "__main__":
    for seed in (1, 2):
        import sys

        train(seed, "--audit" in sys.argv)


class Blend:
    def __init__(self, seed, first, count, shuffled):
        self.first = first
        self.second = expert(seed, "mixed")
        self.net = History()
        self.net.load_state_dict(
            t.load(f"runs/history{int(shuffled)}_{seed}.pt", weights_only=True)
        )
        self.state = None
        self.observe(t.zeros(count, 6))

    def observe(self, history):
        w, self.state = self.net(history[:, None], self.state)
        self.weight = w[:, 0]

    def scores(self, h, j, history):
        a = self.first.scores(h, j, history)
        if j == 0:
            return a
        return t.lerp(a, self.second.scores(h, j, history), self.weight[:, j - 1 : j])

"""Three self-selected motor commands under limited final authority."""

import json
import sys
import numpy as np
import torch as t
from torch import nn
from .reach import Reach, Motion
from .reach_world import world, dynamics, trials, hit, LIVE

P = np.linspace(-0.52, 0.52, 9)
F = np.arange(-1, 2) / 18


def check():
    for b in range(2):
        q = dynamics(world(b), np.eye(3)[:, :2], np.eye(3)[:, 2])[:, -1]
        g, _ = trials(256, 61800 + b)
        end = np.stack(np.meshgrid(P, P, F, indexing="ij"), -1) @ q
        y = hit(g[:, None, None, None], end)
        print(
            b,
            "oracle, best fixed first, fixed pair, no sight",
            y.any((1, 2, 3)).mean(),
            y.any((2, 3)).mean(0).max(),
            y.any(3).mean(0).max(),
            y.mean(0).max(),
        )


def scene(g):
    x = t.zeros(len(g), 3, 19)
    x[:, 0, :17] = t.tensor(np.exp(-32 * (g[:, None] - np.linspace(-1, 1, 17)) ** 2))
    return x


def sense(x, m, p, step=dynamics):
    path = step(m, p, np.zeros(len(p)))
    x[:, 1:, 17] = t.tensor(p)
    x[:, 1:, 18] = t.tensor(np.diff(path[:, [2, 5]], axis=1, prepend=0))


def load(seed, order):
    n = Reach(False)
    n.motion = Motion(True)
    n.load_state_dict(
        t.load(LIVE.parent / f"reach_{seed}_mixed_{order}_1.pt", weights_only=True)
    )
    return n.requires_grad_(False)


@t.no_grad()
def attempt(n, head, b, mode="own", live=False, model=None, step=dynamics, start=62800):
    m = world(b) if model is None else model
    g, _ = trials(256, start + b)
    x = scene(g)
    if mode == "blind":
        x.zero_()
    rand = np.random.default_rng(63600 + b).choice(P, (len(g), 2))
    p = np.zeros_like(rand)
    for j in range(2):
        if j:
            sense(x, m, p, step)
            if mode == "shuffle":
                x[:, 1, 18] = x[:, 1, 18].roll(1)
        h = n.core(x[:, : j + 1])[1][0]
        inp = t.cat(
            [
                h[:, None].expand(-1, len(P), -1),
                t.tensor(P).float()[None, :, None].expand(len(g), -1, -1),
            ],
            -1,
        )
        p[:, j] = P[head(inp).squeeze(-1).argmax(1).numpy()]
        if mode in ("both", str(j)):
            p[:, j] = rand[:, j]
        if mode == "fixed" and j == 0:
            p[:, j] = 0
    sense(x, m, p, step)
    if mode == "shuffle":
        x[:, 1:, 18] = x[:, 1:, 18].roll(1, 0)
    a = F[n(x, t.tensor(F).float().expand(len(g), -1))[0].argmax(1).numpy()]
    if live:
        i = live % len(g)
        LIVE.write_text(
            json.dumps(
                [
                    float(m.actuator_gear[0, 0]),
                    g[i],
                    [*p[i], a[i]],
                    float(m.opt.gravity[0]),
                ]
            )
        )
    return hit(g, step(m, p, a)[:, -1]).mean()


def make_head():
    return nn.Sequential(
        nn.Linear(33, 64), nn.Tanh(), nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 1)
    )


def train(seed, order):
    n = load(seed, order)
    before = {k: v.clone() for k, v in n.state_dict().items()}
    t.manual_seed(seed)
    head = make_head()
    opt = t.optim.Adam(head.parameters())
    rng = np.random.default_rng(70000 + seed)
    models = [world(0), world(1)]
    for i in range(3000):
        m = models[rng.integers(2)]
        g = rng.uniform(-1, 1, 128)
        p = rng.choice(P, (128, 2))
        a = rng.choice(F, 128)
        x = scene(g)
        sense(x, m, p)
        h = n.core(x[:, :2])[0]
        y = t.tensor(hit(g, dynamics(m, p, a)[:, -1])).float()
        pred = head(t.cat([h, t.tensor(p).float()[:, :, None]], 2)).squeeze(-1)
        loss = (pred - y[:, None]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if seed == 1 and i % 100 == 0:
            attempt(n, head, (i // 100) % 2, live=i // 100 + 1)
    scores = [
        {
            mode: attempt(n, head, b, mode)
            for mode in ["own", "both", "0", "1", "blind", "fixed", "shuffle"]
        }
        for b in range(2)
    ]
    assert all(t.equal(before[k], v) for k, v in n.state_dict().items())
    t.save(head.state_dict(), LIVE.parent / f"free_{seed}_{order}.pt")
    print(json.dumps(dict(seed=seed, order=order, scores=scores)), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        check()
    else:
        for order in range(2):
            train(int(sys.argv[1]), order)

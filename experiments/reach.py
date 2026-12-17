"""Run from repo root with python -m experiments.reach SEED."""

import sys
import time
import json
import numpy as np
import torch as t
from torch import nn
from weave.plastic import Plastic
from .reach_world import ACTIONS, LIVE, trials, world, dynamics, hit

t.set_num_threads(1)


class Reach(nn.Module):
    def __init__(self, fast):
        super().__init__()
        self.core = nn.GRU(19, 32, batch_first=True)
        self.keys = nn.Sequential(nn.Linear(33, 32), nn.Tanh())
        self.read = nn.Linear(32, 1)
        self.mode = "full" if fast else "plain"
        self.register_buffer("gram", t.eye(32, dtype=t.double))
        self.register_buffer("fast", t.zeros(32, dtype=t.double))

    adapt = Plastic.adapt

    def forward(self, x, a):
        h = self.core(x)[1][0]
        k = self.keys(t.cat((h[:, None].expand(-1, a.size(1), -1), a[:, :, None]), 2))
        return self.read(k).squeeze(-1) + k @ self.fast.float(), k


def batch(model, n, seed, mode="normal"):
    g, p = trials(n, seed)
    path = dynamics(model, p, np.zeros(n))
    x = np.zeros((n, 3, 19), dtype="f")
    if mode != "blind":
        x[:, 0, :17] = np.exp(-32 * (g[:, None] - np.linspace(-1, 1, 17)) ** 2)
    x[:, 1:, 17] = p
    x[:, 1:, 18] = np.diff(path[:, [2, 5]], axis=1, prepend=0)
    if mode == "shuffle":
        x[:, 1:] = np.roll(x[:, 1:], 1, axis=0)
    return t.from_numpy(x), g, p


@t.no_grad()
def test(net, b, mode="normal"):
    m = world(b)
    x, g, p = batch(m, 256, 9100 + b, mode)
    a = ACTIONS[
        net(x, t.tensor(ACTIONS).float().expand(len(g), -1))[0].argmax(1).numpy()
    ]
    ok = hit(g, dynamics(m, p, a)[:, -1])
    return ok.mean()


def run(seed, first, fast, varied):
    t.manual_seed(seed)
    net = Reach(fast)
    opt = t.optim.Adam(net.parameters())
    rng = np.random.default_rng(30000 + seed)
    results = []
    for stage, b in enumerate([first, 1 - first]):
        m = world(b)
        drive = np.random.default_rng(40000 + seed + 100 * stage)
        start = time.perf_counter()
        for i in range(1500):
            if varied:
                m.actuator_gear[0, 0] = [5.0, 7.5][b] + drive.uniform(-1.25, 1.25)
            x, g, p = batch(m, 128, 1000000 + seed * 10000 + stage * 1500 + i)
            a = rng.choice(ACTIONS, len(g))
            y = t.from_numpy(hit(g, dynamics(m, p, a)[:, -1])).float()
            pred, k = net(x, t.tensor(a).float()[:, None])
            err = y - pred[:, 0]
            opt.zero_grad()
            err.square().mean().backward()
            opt.step()
            net.adapt(k, err)
            if seed in (0, 1) and i % 40 == 0:
                with t.no_grad():
                    idx = net(x[:1], t.tensor(ACTIONS).float()[None])[0].argmax().item()
                try:
                    LIVE.write_text(
                        json.dumps(
                            [float(m.actuator_gear[0, 0]), g[0], [*p[0], ACTIONS[idx]]]
                        )
                    )
                except OSError:
                    pass
        results.append(
            dict(
                seconds=time.perf_counter() - start,
                trained=test(net, b),
                other=test(net, 1 - b),
                blind=test(net, b, "blind"),
                shuffle=test(net, b, "shuffle"),
            )
        )
    print(
        json.dumps(
            dict(varied=varied, seed=seed, first=first, fast=fast, stages=results)
        ),
        flush=True,
    )


if __name__ == "__main__":
    LIVE.parent.mkdir(exist_ok=True)
    seed = int(sys.argv[1])
    for first in range(2):
        for fast in [False, True]:
            run(seed, first, fast, "--varied" in sys.argv)

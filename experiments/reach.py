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


class Motion(nn.Module):
    """Online sensory prediction using executed action feedback only."""

    def __init__(self, unit=False):
        self.unit = unit
        super().__init__()
        self.mode = "full"
        self.register_buffer("gram", t.eye(6, dtype=t.double))
        self.register_buffer("fast", t.zeros(6, dtype=t.double))

    adapt = Plastic.adapt

    def forward(self, x, a):
        u, z = x[:, 1:, 17], x[:, 1:, 18]
        interaction = (u[:, :, None] * z[:, None, :]).flatten(1)
        if self.unit:
            energy = u.square().sum(1, keepdim=True)
            interaction = interaction / energy.masked_fill(energy == 0, 1)
        k = t.cat(
            [
                z[:, None].expand(-1, a.size(1), -1),
                interaction[:, None] * a[:, :, None],
            ],
            -1,
        )
        return k @ self.fast.float(), k


class Reach(nn.Module):
    def __init__(self, fast, coupled=False):
        super().__init__()
        self.core = nn.GRU(19, 32, batch_first=True)
        self.keys = nn.Sequential(nn.Linear(33, 32), nn.Tanh())
        self.read = nn.Linear(32, 1)
        self.drive = nn.Bilinear(2, 2, 1, bias=False) if coupled else None
        self.mode = "full" if fast else "plain"
        self.register_buffer("gram", t.eye(32, dtype=t.double))
        self.register_buffer("fast", t.zeros(32, dtype=t.double))

    adapt = Plastic.adapt

    def forward(self, x, a):
        h = self.core(x)[1][0]
        if hasattr(self, "motion"):
            a, _ = self.motion(x, a)
        if self.drive is not None:
            a = a * self.drive(x[:, 1:, 17], x[:, 1:, 18])
        k = self.keys(t.cat((h[:, None].expand(-1, a.size(1), -1), a[:, :, None]), 2))
        return self.read(k).squeeze(-1) + k @ self.fast.float(), k


def batch(model, n, seed, mode="normal"):

    g, p = trials(n, seed)
    if mode == "mixed":
        p = np.sign(p) * np.random.default_rng(seed + 3000000).uniform(
            0.25, 0.65, p.shape
        )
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
    x, g, p = batch(m, 256, (19100 + net.offset if net.dev else 9100) + b, mode)
    a = ACTIONS[
        net(x, t.tensor(ACTIONS).float().expand(len(g), -1))[0].argmax(1).numpy()
    ]
    ok = hit(g, dynamics(m, p, a)[:, -1])
    return ok.mean()


def run(seed, first, fast, varied, dev=None):
    t.manual_seed(seed)
    net = Reach(fast, dev == "coupled")
    if dev in ("motion", "frozen", "unit", "mixed"):
        net.motion = Motion(dev in ("unit", "mixed"))
    net.offset = 10000 if seed >= 11 else 0
    net.dev = dev
    opt = t.optim.Adam(net.parameters())
    rng = np.random.default_rng(30000 + seed)
    results = []
    stages = [first, 1 - first]
    if dev:
        stages.insert(0, None)
    for index, b in enumerate(stages):
        stage = index - int(bool(dev))
        m = world(b or 0)
        drive = np.random.default_rng(40000 + seed + 100 * stage)
        start = time.perf_counter()
        for i in range(3000 if b is None else 1500):
            if b is None:
                m.actuator_gear[0, 0] = (
                    drive.choice([4.0, 6.25, 8.5])
                    if dev in ("many", "coupled", "motion", "frozen", "unit", "mixed")
                    else 6.25
                )
            if varied:
                m.actuator_gear[0, 0] = [5.0, 7.5][b] + drive.uniform(-1.25, 1.25)
            x, g, p = batch(
                m,
                128,
                (2000000 if b is None else 1000000) + seed * 10000 + stage * 1500 + i,
                "mixed" if b is None and dev == "mixed" else "normal",
            )
            a = rng.choice(ACTIONS, len(g))
            path = dynamics(m, p, a)
            y = t.from_numpy(hit(g, path[:, -1])).float()
            pred, k = net(x, t.tensor(a).float()[:, None])
            err = y - pred[:, 0]
            opt.zero_grad()
            err.square().mean().backward()
            opt.step()
            net.adapt(k, err)
            if hasattr(net, "motion") and (dev != "frozen" or b is None):
                forecast, keys = net.motion(x, t.tensor(a).float()[:, None])
                net.motion.adapt(
                    keys, t.from_numpy(path[:, -1] - path[:, 5]) - forecast[:, 0]
                )
            if seed in (0, 1, 11) and dev != "frozen" and i % 40 == 0:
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
        if b is None:
            t.save(net.state_dict(), LIVE.parent / f"reach_{seed}_{dev}.pt")
            pre = [test(net, 0), test(net, 1), time.perf_counter() - start]
            rng = np.random.default_rng(30000 + seed)
            continue
        if dev:
            t.save(
                net.state_dict(), LIVE.parent / f"reach_{seed}_{dev}_{first}_{stage}.pt"
            )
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
            dict(
                dev=dev,
                pre=pre if dev else None,
                varied=varied,
                seed=seed,
                first=first,
                fast=fast,
                stages=results,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    LIVE.parent.mkdir(exist_ok=True)
    seed = int(sys.argv[1])
    for first in range(2):
        if "--mixed" in sys.argv:
            run(seed, first, False, False, "mixed")
            continue
        if "--unit" in sys.argv:
            run(seed, first, False, False, "unit")
            continue
        if "--frozen" in sys.argv:
            run(seed, first, False, False, "frozen")
            continue
        if "--motion" in sys.argv:
            run(seed, first, False, False, "motion")
            continue
        if "--coupled" in sys.argv:
            run(seed, first, False, False, "coupled")
            continue
        if "--develop" in sys.argv:
            for dev in ["many", "one"]:
                run(seed, first, False, False, dev)
            continue
        for fast in [False, True]:
            run(seed, first, fast, "--varied" in sys.argv)

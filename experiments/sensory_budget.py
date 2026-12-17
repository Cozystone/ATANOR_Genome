"""Choose one extra pair using only preliminary readings."""

import torch as t
from torch import nn


def expected_error(x, target, prob, read, write):
    """Exact marginalization for gates independent of prior state, stationary scene."""
    mean = t.zeros_like(x[0, 0])
    second = t.zeros_like(mean)
    costs = []
    for j in range(target.shape[0]):
        r = read[j, :, :, None]
        w = write[j, :, :, None]
        p = prob[j, :, :, None]
        a = x[0, j, :, None, :]
        b = x[1, j, :, None, :]
        diff = (1 - r) * a - target[j, :, None, :]
        costs.append(
            (
                p
                * (
                    diff.square()
                    + 2 * diff * r * mean[:, None]
                    + r.square() * second[:, None]
                )
            ).sum(1)
        )
        keep = 1 - w
        second = (
            p
            * (
                keep.square() * second[:, None]
                + 2 * keep * w * b * mean[:, None]
                + w.square() * b.square()
            )
        ).sum(1)
        mean = (p * (keep * mean[:, None] + w * b)).sum(1)
    return t.stack(costs).mean()


class Selector(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 2))

    def forward(self, read, write):
        return self.net(t.cat([read, write], -1))

    def loss(self, x, y, extra, target, two, four):
        r, w = two(x, y)
        rr, ww = four(x, y, extra)
        prob = self(r, w).softmax(-1)
        return expected_error(x, target, prob, t.cat([rr, r], -1), t.cat([w, ww], -1))


def frozen(seed):
    from .visual_timing import Gates

    models = []
    for label in ("visual_timing", "four"):
        gate = Gates().requires_grad_(False)
        gate.load_state_dict(t.load(f"runs/{label}_{seed}.pt", weights_only=True))
        models.append(gate)
    return models


from .visual_timing import Timed
from .scale_eye import frames
import numpy as np


def requests(chosen, seed):
    random = t.randint(2, chosen.shape, generator=t.Generator().manual_seed(seed))
    return t.stack(
        [random, chosen, t.zeros_like(chosen), t.ones_like(chosen), chosen.roll(2)]
    )


def acquire(eye, texture, offset, stable, choice, seed):
    """Render a single channel per life, with paired noise across policies."""
    n = len(choice)
    row = t.arange(n)
    same = stable[choice, row]
    with t.random.fork_rng(devices=[0]):
        t.cuda.default_generators[0].manual_seed(seed)
        looks = []
        for shift in (2, 3):
            idx = t.where(same, row, (row - shift) % n)
            img = frames(texture[choice, idx].cuda(), offset[choice, idx].cuda(), True)
            looks.append(eye(nn.functional.avg_pool2d(img, 8)).cpu())
    return (looks[0] - looks[1]).abs()


class Budget(Timed):
    def __init__(self, seed, code, n, spring, selected=False):
        super().__init__(seed, code, n, spring)
        with t.random.fork_rng(devices=[]):
            self.selector = Selector()
            self.full = frozen(seed)[1]
        label = "selected" if selected else "budget"
        self.selector.load_state_dict(
            t.load(f"runs/{label}_{seed}.pt", weights_only=True)
        )

    def sense(self, i, start, eye, h, g, f):
        origin, preview, seed, texture, offset, x, y, stable = self.scene(
            i, start, eye, h, g, f
        )
        r, w = self.gates(x, y)
        chosen = self.selector(r, w).argmax(-1)
        policies = requests(chosen, seed)
        tex = t.stack([f, texture])
        pos = t.tensor(np.stack([g, offset]))
        motor = h.view(6, self.n, 17)
        self.diagnostics.append(policies.sum(1).tolist())
        for lane, choice in enumerate(policies):
            extra = acquire(eye, tex, pos, stable, choice, seed + 800)
            z = self.full.net(((x - y).abs()[choice, t.arange(self.n)] + extra) / 2)
            read = t.where(choice[:, None] == 0, z[:, :1], r)
            write = t.where(choice[:, None] == 1, z[:, 1:], w)
            motor[lane] = t.lerp(motor[lane], self.codebook[lane], read)
            self.codebook[lane] = t.lerp(self.codebook[lane], x[1], write)
        goals = np.tile(g, (6, 1))
        goals[:5, self.hidden] = (self.goal - origin)[:5, self.hidden]
        return goals.flatten()

    def move(self, z):
        d = z.reshape(6, self.n, 1)
        self.codebook[:5] = self.single(self.codebook[:5], -d[:5])

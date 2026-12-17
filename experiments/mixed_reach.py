"""Scheduled location previews in six independently evolving physical lanes."""

import numpy as np
import torch as t
from .visual_remap import Remap
from .hidden_reach import Transport
from .scale_eye import frames
from .rotor import hit


def schedule(n, seed):
    assert n % 8 == 0 and n >= 16
    rng = np.random.default_rng(seed)
    phase = np.empty(n, int)
    donor = np.empty(n, int)
    for parity in range(2):
        groups = rng.permutation(np.arange(parity, n, 2)).reshape(4, -1)
        phase[groups] = np.arange(4)[:, None]
        donor[groups] = np.roll(groups, 1, axis=1)
    return phase, donor


class Mixed:
    def __init__(self, seed, code, n, spring):
        self.n = n
        self.spring = spring
        self.code = code
        self.phase, self.donor = schedule(n, code)
        self.last = np.zeros(n, bool)
        self.rows = []
        self.goal = np.zeros((6, n))
        self.texture = t.zeros(n, 16)
        self.codebook = t.zeros(6, n, 17)
        with t.random.fork_rng(devices=[]):
            self.single = Remap()
            self.net = Transport()
        for model, label in ((self.single, "remap"), (self.net, "hidden_reach")):
            model.load_state_dict(t.load(f"runs/{label}_{seed}.pt", weights_only=True))

    def sense(self, i, start, eye, h, g):
        n = self.n
        origin = (start[:, 1:3].sum(1) if self.spring else start[:, 1]).reshape(6, n)
        preview = self.phase == i % 4
        self.hidden = (self.phase == (i - 2) % 4) & (i >= 2)
        self.active = preview | ((self.phase == (i - 1) % 4) & (i >= 1))
        seed = self.code * 1000 + i
        rng = np.random.default_rng(seed)
        f = t.nn.functional.normalize(
            t.tensor(rng.normal(size=(n, 16)), dtype=t.float32)
        )
        offset = rng.uniform(-1, 1, n)
        self.goal[:, preview] = origin[:, preview] + offset[preview]
        self.texture[preview] = f[preview]
        relative = self.goal - origin
        with t.random.fork_rng(devices=[0]):
            t.cuda.default_generators[0].manual_seed(seed + 500)
            x = frames(
                t.cat([f, self.texture]).cuda(),
                t.tensor(np.r_[offset, relative[3]], device="cuda"),
                True,
            )
            shown, current = eye(t.nn.functional.avg_pool2d(x, 8)).cpu().chunk(2)
        self.codebook[:, preview] = shown[preview]
        self.codebook[3, self.hidden] = current[self.hidden]
        h.view(6, n, -1)[:5, self.hidden] = self.codebook[:5, self.hidden]
        goals = np.tile(g, (6, 1))
        goals[:5, self.hidden] = relative[:5, self.hidden]
        return goals.flatten()

    def move(self, z):
        d = z.reshape(6, self.n, 1)
        a = self.active
        for lane in (1, 2):
            dz = d[lane] if lane == 1 else d[lane, self.donor]
            self.codebook[lane, a] = self.single(self.codebook[lane, a], -dz[a])
        self.codebook[4, a] = self.net(self.codebook[4, a], d[4, a])

    def score(self, ok, possible):
        assert (possible | ~ok).all()
        self.rows.append(
            [
                [
                    int(mask.sum()),
                    *ok[:, mask].sum(1).tolist(),
                    *possible[:, mask].sum(1).tolist(),
                ]
                for mask in (self.hidden, ~self.hidden, self.last)
            ]
        )
        self.last = self.hidden


def reachable(ceiling, offset, start, c, signs, spring):
    if spring:
        return ceiling.possible(offset, start, c, signs)
    # Large offsets can wrap around the rotor. Enumerate the original menu.
    target = (offset - ceiling.inertia * start[:, 2]) * signs
    ok = np.zeros(len(offset), bool)
    for coeff, pos in ceiling.positions.items():
        mask = c == coeff
        ok[mask] = hit(target[mask, None], pos).any(1)
    return ok

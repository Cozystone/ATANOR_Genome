"""Does the first movement acquire information used by the second?"""

import json
from pathlib import Path
import numpy as np
import torch as t
from torch import nn
from .rotor import Rotor
from .reach_world import dynamics, world, LIVE, hit
from .strip import Strip, frames


def grid():
    result = []
    for b in (0, 1):
        x = dynamics(world(b), np.eye(3)[:, :2], np.eye(3)[:, 2])
        result.append([x[0, 2], x[0, -1], x[1:, -1].sum()])
    return t.tensor(result, dtype=t.float32)


def scene(eye, q, held):
    n = len(q)
    r = lambda: t.rand(n, 1, device=q.device)
    side = (r() > 0.5).float() * 2 - 1
    sign = (r() > 0.5).float() * 2 - 1
    c = 0.26 * q[:, 2:]
    g = side * (c - 0.19 + r() * ((c + 0.19).clamp_max(1) - c + 0.19))
    f = nn.functional.normalize(t.randn(n, 16, device=q.device))
    h = eye(nn.functional.avg_pool2d(frames(f, g.flatten(), held), 8))
    prior = (r() > 0.5).float() * 2 - 1
    return h, g, sign, t.cat([prior, prior * sign * q[:, :1]], 1)


def net(d):
    return nn.Sequential(
        nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 3)
    )


def command(scores):
    return scores.argmax(-1, keepdim=True).float() - 1


class Pool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.project = nn.Linear(2, 32)
        self.read = net(d - 4 + 16)

    def forward(self, x):
        a, b = self.project(x[:, 17:21].reshape(-1, 2, 2)).chunk(2, -1)
        return self.read(t.cat([x[:, :17], (a * b).mean(1), x[:, 21:]], 1))


def histories(q, s):
    commands = (t.rand(len(q), 2, device=q.device) > 0.5).float() * 2 - 1
    noise = 1 - 2 * (t.rand_like(commands) < 0.125).float()
    return t.stack([commands, commands * s * q[:, :1] * noise], -1).flatten(1)


def remaining(u):
    return 0.26 - abs(u) * (0.13 * 3 / 11)


def blind(x):
    return t.cat([t.zeros_like(x[:, :17]), x[:, 17:]], 1)


def train(seed, paired=False, pool=False, late=False):
    t.manual_seed((468000 if late else 465000 if paired else 463000) + seed)
    eye = Strip()
    state = t.load(f"runs/seq_varied_{seed}.pt", weights_only=True)
    eye.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("eye.")})
    eye.cuda().requires_grad_(False)
    d = 21 if paired else 19
    make = Pool if pool else net
    first, second = make(d).cuda(), make(d + 2).cuda()
    basis = grid().cuda()
    for phase, model in enumerate([second, first]):
        opt = t.optim.Adam(model.parameters())
        for _ in range(2000):

            def draw(n):
                return t.randint(n, (512, 1), device="cuda")

            q = basis[draw(2).flatten()]
            h, g, s, prev = scene(eye, q, False)
            x = t.cat([h, histories(q, s) if paired else prev * draw(2)], 1)
            u = draw(3).float() - 1
            y = t.cat([x, u, u * s * q[:, :1]], 1)
            if phase:
                with t.no_grad():
                    v = command(second(y))
                pred = first(blind(x) if late else x)
                action = u
            else:
                v = draw(3).float() - 1
                pred = second(y)
                action = v
            displacement = s * (
                u * 0.13 * q[:, 1:2] + v * (remaining(u) if late else 0.26) * q[:, 2:]
            )
            touch = (2 * ((g - displacement) / 2).sin().abs() <= 0.21).float()
            loss = nn.functional.binary_cross_entropy_with_logits(
                pred.gather(1, action.long() + 1), touch
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(seed, phase, loss.item(), flush=True)
    tag = (
        "late_motion"
        if late
        else "pooled_motion"
        if pool
        else "paired_motion"
        if paired
        else "self_motion"
    )
    t.save((first.state_dict(), second.state_dict()), f"runs/{tag}_{seed}.pt")


if __name__ == "__main__":
    for seed in (1, 2):
        import sys

        late = "--late" in sys.argv
        pool = late or "--pool" in sys.argv
        train(seed, pool or "--paired" in sys.argv, pool, late)

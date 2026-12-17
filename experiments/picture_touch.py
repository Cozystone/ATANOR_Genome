"""Predict the same terminal touch from each motor prefix."""

import sys
from .response import Response
import torch as t
from torch import nn
from .strip import Strip
from .scale_eye import frames
from .temporal import grid
from .free_reach import P, F


class Touch(nn.Module):
    def __init__(self):
        super().__init__()
        self.eye = Strip()
        self.heads = nn.ModuleList(
            nn.Sequential(
                nn.Linear(17 + d, 64),
                nn.SiLU(),
                nn.Linear(64, 64),
                nn.SiLU(),
                nn.Linear(64, 1),
            )
            for d in [2, 3, 5]
        )

    def scores(self, h, j, history):
        return self.heads[j](t.cat([h, history], -1)).squeeze(-1)


class Shared(nn.Module):
    def __init__(self):
        super().__init__()
        self.eye = Strip()
        self.motion = nn.ModuleList(
            nn.Sequential(nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, 1))
            for d in [2, 3, 5]
        )
        self.contact = nn.Sequential(
            nn.Linear(18, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1)
        )

    def scores(self, h, j, history):
        return self.contact(t.cat([h, self.motion[j](history)], -1)).squeeze(-1)


def train(seed):
    t.manual_seed(90500 + seed)
    n = 512
    shared = "--shared" in sys.argv
    model = (Shared() if shared else Touch()).cuda()
    if shared:
        t.manual_seed(190500 + seed)
    opt = t.optim.Adam(model.parameters())
    q = t.tensor(grid(), device="cuda", dtype=t.float32)
    p = t.tensor(P, device="cuda", dtype=t.float32)
    a = t.tensor(F, device="cuda", dtype=t.float32)
    causal = "--causal" in sys.argv
    for i in range(4000):
        f = t.nn.functional.normalize(t.randn(n, 16, device="cuda"))
        g = t.rand(n, device="cuda") * 2 - 1
        img = t.nn.functional.avg_pool2d(frames(f, g, False), 8)
        h = model.eye(img)
        sample = q[t.randint(2, (n,), device="cuda")] * (
            2 * t.randint(2, (n, 1, 1), device="cuda") - 1
        )
        if not causal or i % 16 == 0:
            drive = sample
            if causal:
                estimate = Response(n, "cuda")
        forecast = estimate.predict() if causal else drive[:, 0, 2]
        u, v = p[t.randint(len(p), (2, n), device="cuda")]
        w = a[t.randint(len(a), (n,), device="cuda")]
        x = t.stack([u, v, w], 1)
        traj = (x[:, :, None] * drive).sum(1)
        z = traj[:, 2]
        if causal:
            estimate.observe(u, z)
        dz = traj[:, 5] - z
        touch = (2 * ((g - traj[:, -1]) / 2).sin().abs() <= 0.21).float()
        contexts = [[forecast, u], [u, z, v], [u, z, v, dz, w]]
        loss = sum(
            nn.functional.binary_cross_entropy_with_logits(
                model.scores(h, j, t.stack(c, 1)), touch
            )
            for j, c in enumerate(contexts)
        )
        if shared:
            loss = loss + sum(
                (model.motion[j](t.stack(c, 1)).squeeze(-1) - traj[:, -1])
                .square()
                .mean()
                for j, c in enumerate(contexts)
            )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 1000 == 0:
            print(seed, i, loss.item(), flush=True)
    name = "shared" if shared else "touch"
    if causal:
        name = "causal_" + name
    t.save(model.cpu().state_dict(), f"runs/{name}_motor_{seed}.pt")


if __name__ == "__main__":
    for seed in (1, 2):
        train(seed)

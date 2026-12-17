"""Predict prior frozen visual activity from the new frame and measured tip travel."""

import numpy as np
import torch as t
from torch import nn
from .strip import Strip
from .scale_eye import frames
from .rigid_family import family
from .rotor import P


class Remap(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(18, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 17),
        )

    def forward(self, x, travel):
        return x + self.net(t.cat([x, travel], -1))


def train(seed):
    t.manual_seed(180000 + seed)
    state = t.load(f"runs/seq_varied_{seed}.pt", weights_only=True)
    eye = Strip().cuda().requires_grad_(False)
    eye.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("eye.")})
    model = Remap().cuda()
    opt = t.optim.Adam(model.parameters())
    basis = t.tensor(
        np.array(list(family()))[:, :, 0, 2], device="cuda", dtype=t.float32
    ).flatten()
    actions = t.tensor(P, device="cuda", dtype=t.float32)
    n = 256
    for i in range(2000):
        f = nn.functional.normalize(t.randn(n, 16, device="cuda"))
        g = t.rand(n, device="cuda") * 2 - 1
        u = actions[t.randint(len(P), (n,), device="cuda")]
        c = t.rand_like(u) * 2 - 0.5
        dz = (
            u
            * (1 + c)
            / (1 + c * u.abs() / actions[-1])
            * basis[t.randint(len(basis), (n,), device="cuda")]
        )
        pair = frames(f.repeat(2, 1), t.cat([g, g - dz]), False)
        before, after = eye(nn.functional.avg_pool2d(pair, 8)).chunk(2)
        loss = (model(after, dz[:, None]) - before).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 1000 == 0:
            print(seed, i, loss.item(), flush=True)
    t.save(model.cpu().state_dict(), f"runs/remap_{seed}.pt")


if __name__ == "__main__":
    for seed in (1, 2):
        train(seed)

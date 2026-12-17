"""Use only already executed commands and proprioception."""

import copy, sys
import numpy as np
import torch as t
from torch import nn
from .response_net import ResponseNet
from .actuator import P, F, grid


class MotionNet(ResponseNet):
    def __init__(self, full):
        super().__init__(True)
        self.encoder = nn.Sequential(nn.Linear(6, 16), nn.SiLU())
        self.full = full

    def evidence(self, cmd, dz):
        x = t.stack([cmd, dz.abs()], -1)
        if not self.full:
            x = x * t.tensor([1.0, 0.0, 0.0], device=x.device)[:, None]
        return x.flatten(-2)


def train(seed):
    t.manual_seed(250000 + seed)
    net = MotionNet(True).cuda()
    whole = "--whole" in sys.argv
    if whole:
        rng = t.get_rng_state()
        aux = nn.Sequential(nn.Linear(19, 32), nn.SiLU(), nn.Linear(32, 2)).cuda()
        t.set_rng_state(rng)
        models = [net]
        opt = t.optim.Adam([*net.parameters(), *aux.parameters()])
    else:
        control = copy.deepcopy(net)
        control.full = False
        control.cell.flatten_parameters()
        models = [net, control]
        opt = t.optim.Adam([*net.parameters(), *control.parameters()])
    q = t.tensor(np.array(grid())[:, :, [2, 5, 13]], device="cuda", dtype=t.float32)
    p = t.tensor(P, device="cuda", dtype=t.float32)
    w = t.tensor(F, device="cuda", dtype=t.float32)
    n, L = 256, 48
    for i in range(4000):
        arm = q[t.randint(2, (n,), device="cuda")]
        u = p[t.randint(len(p), (n, L, 3), device="cuda")]
        u[:, :, 2] = w[t.randint(len(w), (n, L), device="cuda")]
        index = t.arange(L, device="cuda") * (t.rand(n, L, device="cuda") < 1 / 16)
        c = (
            (2 * t.rand(n, L, device="cuda") - 0.5)
            .gather(1, index.cummax(1).values)
            .unsqueeze(2)
        )
        pos = t.bmm(u * (1 + c) / (1 + c * u.abs() / float(P[-1])), arm)
        dz = t.diff(pos, dim=2, prepend=t.zeros_like(pos[:, :, :1]))
        losses = []
        for m in models:
            h = m.advance(m.evidence(u, dz))[0]
            pred = m.measure(
                nn.functional.pad(h[:, :-1], (0, 0, 1, 0)), u[:, :, :1].abs()
            )
            if whole:
                future = aux(t.cat([nn.functional.pad(h[:, :-1], (0, 0, 1, 0)), u], 2))
                pred = t.cat([pred, future], 2)
            losses.append((pred - dz[:, :, : pred.size(2)].abs()).square().mean())
        opt.zero_grad()
        sum(losses).backward()
        opt.step()
        if i % 1000 == 0:
            print(seed, i, *[l.item() for l in losses], flush=True)
    for m, name in zip(models, ["whole"] if whole else ["allmotion", "firstmotion"]):
        t.save(m.cpu().state_dict(), f"runs/{name}_{seed}.pt")


if __name__ == "__main__":
    for seed in [1, 2]:
        train(seed)

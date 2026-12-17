"""Learn a sensor connection from past sights, scored on subsequent sights."""

import torch as t
from torch import nn
from .visual_remap import Remap, Strip, frames, family, P
import numpy as np


class Update(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature = nn.Linear(17, 16, bias=False)
        self.net = nn.Sequential(nn.Linear(18, 32), nn.SiLU(), nn.Linear(32, 2))

    def forward(self, w, x, y, z):
        signal = t.cat([w, z.square(), self.feature(y - x) * z], -1)
        keep, change = self.net(signal).chunk(2, -1)
        return w * keep.sigmoid() + change.tanh()


@t.no_grad()
def sights(eye, d, held):
    n = d.numel()
    f = nn.functional.normalize(t.randn(n, 16, device=d.device))
    g = t.rand(n, device=d.device) * 2 - 1
    pair = frames(f.repeat(2, 1), t.cat([g, g - d.flatten()]), held)
    return eye(nn.functional.avg_pool2d(pair, 8)).reshape(2, *d.shape[:-1], 17)


def train(seed):
    t.manual_seed(398000 + seed)
    eye = Strip()
    state = t.load(f"runs/seq_varied_{seed}.pt", weights_only=True)
    eye.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("eye.")})
    remap = Remap()
    remap.load_state_dict(t.load(f"runs/remap_{seed}.pt", weights_only=True))
    eye.cuda().requires_grad_(False)
    remap.cuda().requires_grad_(False)
    rule = Update().cuda()
    opt = t.optim.Adam(rule.parameters())
    basis = t.tensor(
        np.array(list(family()))[:, :, 0, 2], device="cuda", dtype=t.float32
    ).flatten()
    actions = t.tensor(P, device="cuda", dtype=t.float32)
    for i in range(1000):
        shape = (12, 32, 1)
        d = (
            actions[t.randint(len(P), shape, device="cuda")]
            * basis[t.randint(len(basis), shape, device="cuda")]
        )
        sign = t.randint(2, (32, 1), device="cuda") * 2 - 1
        before, after = sights(eye, d, False)
        w = t.ones_like(d[0])
        weights = []
        for x, y, z in zip(before, after, d * sign):
            weights.append(w)
            w = rule(w, x, y, z)
        estimate = t.stack(weights) * d * sign
        loss = (remap(after, estimate) - before).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 250 == 0:
            print(
                seed, i, loss.item(), (w * sign > 0).float().mean().item(), flush=True
            )
    t.save(rule.state_dict(), f"runs/polarity_{seed}.pt")


if __name__ == "__main__":
    for seed in (1, 2):
        train(seed)

from .contact_timing import ContactTiming


class VisualPolarity(ContactTiming):
    cross = True

    def __init__(self, seed, code, n, spring):
        super().__init__(seed, code, n, spring)
        self.uniform_gate = self.twins[0]
        with t.random.fork_rng(devices=[]):
            self.rule = Update()
        self.rule.load_state_dict(
            t.load(f"runs/polarity_{seed}.pt", map_location="cpu", weights_only=True)
        )
        rng = np.random.default_rng(398000 + code)
        sign = np.ones(n)
        for parity in range(2):
            sign[rng.permutation(np.arange(parity, n, 2))[: n // 4]] = -1
        self.sign = t.tensor(sign, dtype=t.float32)[:, None]
        self.weight = t.ones(3, n, 1)
        self.audit = []
        self.moves = 0

    def sense(self, i, start, eye, h, g, f):
        self.eye = eye
        return super().sense(i, start, eye, h, g, f)

    def move(self, z):
        d = z.view(6, self.n, 1)
        sign = self.sign * (-1 if 192 <= self.moves < 384 else 1)
        sensor = d[:5] * sign
        lanes = [1, 3, 4]
        self.weight[1].fill_(1)
        estimate = sensor.clone()
        estimate[0] = d[0]
        estimate[lanes] *= self.weight
        self.codebook[:5] = self.single(self.codebook[:5], -estimate)
        self.audit.append((self.weight * sign > 0).float().mean(1).flatten().tolist())
        with t.random.fork_rng(devices=[0]):
            t.cuda.default_generators[0].manual_seed(
                1000 * self.code + self.moves + 100000000
            )
            x, y = sights(self.eye, d[lanes].cuda(), True).cpu()
        y[2] = y[2].roll(1, 0)
        self.weight = self.rule(self.weight, x, y, sensor[lanes])
        self.moves += 1

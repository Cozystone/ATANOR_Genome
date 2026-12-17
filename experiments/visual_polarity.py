"""Learn a sensor connection from past sights, scored on subsequent sights."""

import sys
import torch as t
from torch import nn
from copy import deepcopy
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


class Products(nn.Module):
    width = 16

    def __init__(self, channels=1):
        super().__init__()
        self.project = nn.Linear(17 + channels, 2 * self.width, bias=False)
        self.keep = nn.Parameter(t.zeros(self.width))
        self.read = nn.Linear(self.width, channels, bias=False)

    def forward(self, state, x, y, z):
        a, b = self.project(t.cat([y - x, z], -1)).chunk(2, -1)
        return self.keep.sigmoid() * state + a * b

    def slope(self, state):
        return self.read(nn.functional.normalize(state, dim=-1))


class Evidence(nn.Module):
    width = 2

    def __init__(self):
        super().__init__()
        self.visual = nn.Linear(17, 1, bias=False)
        self.keep = nn.Parameter(t.zeros(()))

    def forward(self, state, x, y, z):
        return self.keep.sigmoid() * state + t.cat(
            [self.visual(y - x) * z, z.square()], -1
        )

    @staticmethod
    def slope(state):
        a, b = state.chunk(2, -1)
        return t.where(b > 0, a / b.clamp_min(t.finfo(b.dtype).tiny), t.ones_like(b))


def train(seed, gain=False, evidence=False, products=False):
    if products and not (gain and evidence):
        raise ValueError("products needs gain and evidence")
    rng = np.random.default_rng(399000 + seed)
    t.manual_seed(398000 + seed)
    eye = Strip()
    state = t.load(f"runs/seq_varied_{seed}.pt", weights_only=True)
    eye.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("eye.")})
    remap = Remap()
    remap.load_state_dict(t.load(f"runs/remap_{seed}.pt", weights_only=True))
    eye.cuda().requires_grad_(False)
    remap.cuda().requires_grad_(False)
    rule = (Products() if products else Evidence() if evidence else Update()).cuda()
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
        if gain:
            sign = sign * t.tensor(
                rng.choice([0.5, 1.0, 2.0], (32, 1)), device="cuda", dtype=t.float32
            )
        before, after = sights(eye, d, False)
        w = t.ones_like(d[0])
        stats = t.zeros(32, getattr(rule, "width", 2), device="cuda")
        weights = []
        for x, y, z in zip(before, after, d * sign):
            weights.append(w)
            if evidence:
                stats = rule(stats, x, y, z)
                w = rule.slope(stats)
            else:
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
    key = "evidence" if evidence else ("gain" if gain else "polarity")
    if products:
        key = "products"
    t.save(rule.state_dict(), f"runs/{key}_{seed}.pt")


from .contact_timing import ContactTiming


class VisualPolarity(ContactTiming):
    cross = True

    def __init__(
        self, seed, code, n, spring, gain=False, evidence=False, products=False
    ):
        if products and not (gain and evidence):
            raise ValueError("products needs gain and evidence")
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
        self.gain = gain
        self.evidence = evidence
        if gain:
            self.sign_only = deepcopy(self.rule)
            self.rule.load_state_dict(
                t.load(f"runs/gain_{seed}.pt", map_location="cpu", weights_only=True)
            )
            if evidence:
                with t.random.fork_rng(devices=[]):
                    self.rule = Products() if products else Evidence()
                self.rule.load_state_dict(
                    t.load(
                        (
                            f"runs/products_{seed}.pt"
                            if products
                            else f"runs/evidence_{seed}.pt"
                        ),
                        map_location="cpu",
                        weights_only=True,
                    )
                )
                self.stats = t.zeros(3, n, self.rule.width)
            self.scale = balanced_scale(sign, rng)
            self.errors = []

    def sense(self, i, start, eye, h, g, f):
        self.eye = eye
        return super().sense(i, start, eye, h, g, f)

    def move(self, z):
        d = z.view(6, self.n, 1)
        sign = self.sign * (-1 if 192 <= self.moves < 384 else 1)
        if self.gain:
            sign = sign * (
                self.scale.reciprocal() if 192 <= self.moves < 384 else self.scale
            )
            self.errors.append(
                (self.weight * sign - 1).abs().mean(1).flatten().tolist()
            )
        sensor = d[:5] * sign
        lanes = [1, 3, 4]
        if not self.gain:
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
            if self.gain:
                pairs = []
                for lane in lanes:
                    t.cuda.default_generators[0].manual_seed(
                        1000 * self.code + self.moves + 100000000
                    )
                    pairs.append(sights(self.eye, d[lane].cuda(), True))
                x, y = t.stack(pairs, 1).cpu()
            else:
                x, y = sights(self.eye, d[lanes].cuda(), True).cpu()
        y[2] = y[2].roll(1, 0)
        if self.evidence:
            self.stats = self.rule(self.stats, x, y, sensor[lanes])
            updated = self.rule.slope(self.stats)
        else:
            updated = self.rule(self.weight, x, y, sensor[lanes])
        if self.gain:
            updated[1] = self.sign_only(self.weight[1], x[1], y[1], sensor[3])
        self.weight = updated
        self.moves += 1


def balanced_scale(sign, rng):
    scale = np.full(len(sign), 1.6)
    for parity in range(2):
        for direction in (-1, 1):
            ids = np.flatnonzero(
                (sign == direction) & (np.arange(len(sign)) % 2 == parity)
            )
            assert len(ids) % 2 == 0
            scale[rng.permutation(ids)[: len(ids) // 2]] = 0.625
    return t.tensor(scale, dtype=t.float32)[:, None]


if __name__ == "__main__":
    if "--evidence" in sys.argv and "--gain" not in sys.argv:
        raise ValueError("evidence needs gain")
    for seed in (1, 2):
        train(
            seed,
            "--gain" in sys.argv,
            "--evidence" in sys.argv,
            "--products" in sys.argv,
        )

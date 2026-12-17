"""Can learned sensory products separate a changing mixture?"""

import sys
import torch as t
from torch import nn
import numpy as np
from .visual_polarity import Products, Strip, Remap, family, P, sights, ContactTiming


def mix(d, noise, angle):
    c, s = angle.cos(), angle.sin()
    return t.cat([d * c - noise * s, d * s + noise * c], -1)


def sample(basis, actions, shape, generator=None):
    def draw(n):
        return t.randint(n, shape, device=basis.device, generator=generator)

    return actions[draw(len(actions))] * basis[draw(len(basis))]


def sources(device):
    return (
        t.tensor(
            np.array(list(family()))[:, :, 0, 2], device=device, dtype=t.float32
        ).flatten(),
        t.tensor(P, device=device, dtype=t.float32),
    )


def checkpoint(seed, varied, continued):
    name = "varmix" if varied else "mixture"
    return f"runs/{'continued_' if continued else ''}{name}_{seed}.pt"


def train(seed, varied=False, continued=False):
    rng = np.random.default_rng(401000 + seed)
    t.manual_seed(400000 + seed)
    eye = Strip()
    state = t.load(f"runs/seq_varied_{seed}.pt", weights_only=True)
    eye.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("eye.")})
    remap = Remap()
    remap.load_state_dict(t.load(f"runs/remap_{seed}.pt", weights_only=True))
    eye.cuda().requires_grad_(False)
    remap.cuda().requires_grad_(False)
    rule = Products(2).cuda()
    if continued:
        rule.load_state_dict(t.load(checkpoint(seed, False, False), weights_only=True))
        t.manual_seed(402000 + seed)
        rng = np.random.default_rng(403000 + seed)
    opt = t.optim.Adam(rule.parameters())
    src = sources("cuda")
    for i in range(1000):
        d, noise = sample(*src, (2, 12, 32, 1))
        angle = t.randint(8, (32, 1), device="cuda") * (t.pi / 4)
        sensors = mix(d, noise, angle)
        travel = d
        if varied:
            travel = d + noise * t.tensor(
                rng.uniform(-2, 2, (32, 1)), device=d.device, dtype=d.dtype
            )
        before, after = sights(eye, travel, False)
        state = t.zeros(32, rule.width, device="cuda")
        pred = []
        for x, y, z in zip(before, after, sensors):
            pred.append((rule.slope(state) * z).sum(-1, keepdim=True))
            state = rule(state, x, y, z)
        loss = (remap(after, t.stack(pred)) - before).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 250 == 0:
            print(seed, i, loss.item(), flush=True)
    t.save(rule.state_dict(), checkpoint(seed, varied, continued))


if __name__ == "__main__":
    for seed in (1, 2):
        train(seed, "--varmix" in sys.argv, "--continue-mix" in sys.argv)


class Mixture(ContactTiming):
    cross = True

    def __init__(self, seed, code, n, spring, varied=False, continued=False):
        super().__init__(seed, code, n, spring)
        self.uniform_gate = self.twins[0]
        with t.random.fork_rng(devices=[]):
            self.rule = Products(2)
        self.rule.load_state_dict(
            t.load(
                checkpoint(seed, varied, continued),
                map_location="cpu",
                weights_only=True,
            )
        )
        self.rng = t.Generator().manual_seed(400000 + code)
        assert n % 16 == 0
        self.angle = t.empty(n, 1)
        for parity in range(2):
            self.angle[parity::2, 0] = (
                t.randperm(n // 2, generator=self.rng) % 8 + 0.5
            ) * (t.pi / 4)
        self.src = sources("cpu")
        self.stats = t.zeros(2, n, self.rule.width)
        self.snapshots = None
        self.audit = []
        self.joint_stats = []

    def compare_shifts(
        self,
        seed,
        order_test=False,
        consolidate=False,
        horizon=False,
        motor=False,
        prefix=False,
    ):
        if prefix == "retained":
            self.travel_stats = []
        if prefix and (not order_test or consolidate or horizon or motor):
            raise ValueError("incompatible prefix options")
        if motor and (not order_test or consolidate or horizon):
            raise ValueError("incompatible motor options")
        if horizon and (not order_test or consolidate):
            raise ValueError("incompatible horizon options")
        from copy import deepcopy

        self.snapshots = [] if order_test else [self.rule]
        paths = (
            [
                f"runs/order_{name}_{tag}_{seed}.pt"
                for tag in (
                    "raw",
                    (
                        "motor"
                        if motor
                        else "three"
                        if horizon
                        else "learned"
                        if consolidate
                        else "avg"
                    ),
                )
                for name in ("forward", "reverse")
            ]
            if order_test
            else [f"runs/shift_{stage}_{seed}.pt" for stage in (1, 2, 3)]
        )
        if prefix:
            paths[2:] = [f"runs/prefix_{seed}.pt", f"runs/prefix_reverse_{seed}.pt"]
        if prefix == "retained":
            paths[2:] = [
                f"runs/retained_{order}_{seed}.pt" for order in ("forward", "reverse")
            ]
        for path in paths:
            if prefix and len(self.snapshots) >= 2:
                from .prefix_geometry import Online, Retained

                with t.random.fork_rng(devices=[]):
                    rule = Retained() if prefix == "retained" else Online()
            else:
                rule = deepcopy(self.rule)
            rule.load_state_dict(
                t.load(
                    path,
                    map_location="cpu",
                    weights_only=True,
                )
            )
            self.snapshots.append(rule)
        self.stats = t.zeros(4, self.n, self.rule.width)

    def sense(self, i, start, eye, h, g, f):
        self.eye = eye
        return super().sense(i, start, eye, h, g, f)

    def move(self, z, joints=None):
        j = len(self.audit)
        d = z.view(6, self.n, 1)
        angle = self.angle + (
            t.pi / 2
            if 192 <= j < 384 and not getattr(self, "fixed_wiring", False)
            else 0
        )
        if joints is None:
            sensor = mix(d, sample(*self.src, (self.n, 1), self.rng), angle)
        else:
            u, v = joints.reshape(6, self.n, 2).split(1, -1)
            t.testing.assert_close(u + v, d)
            sensor = mix(u, v, angle)
        lanes = [1, 4] if self.snapshots is None else [0, 1, 2, 3]
        if self.snapshots is None:
            w = self.rule.slope(self.stats)
        else:
            w = t.stack(
                [model.slope(row) for model, row in zip(self.snapshots, self.stats)]
            )
        estimate = d[:5].clone()
        estimate[lanes] = (w * sensor[lanes]).sum(-1, keepdim=True)
        if self.snapshots is None:
            estimate[2] = sensor[2, :, :1]
            estimate[3] = sensor[3, :, 1:]
        if hasattr(self, "travel_stats"):
            truth, pred = d[:4], estimate[:4]
            self.travel_stats.append(
                t.stack([truth.square(), truth * pred, (truth - pred).square()], -1)
                .sum((1, 2))
                .tolist()
            )
        self.codebook[:5] = self.single(self.codebook[:5], -estimate)
        axis = t.cat([angle.cos(), angle.sin()], -1)
        if joints is not None:
            axis = mix(t.ones_like(angle), t.ones_like(angle), angle)
            self.joint_stats.append(
                t.stack(
                    [
                        u[1].square(),
                        v[1].square(),
                        u[1] * v[1],
                        d[1].square(),
                        (estimate[1] - d[1]).square(),
                        estimate[1].square(),
                    ]
                )
                .mean((1, 2))
                .tolist()
            )
        self.audit.append(
            nn.functional.cosine_similarity(w, axis, dim=-1).mean(1).tolist()
        )
        with t.random.fork_rng(devices=[0]):
            pairs = []
            for lane in lanes:
                t.cuda.default_generators[0].manual_seed(
                    1000 * self.code + j + 100000000
                )
                pairs.append(sights(self.eye, d[lane].cuda(), True))
            x, y = t.stack(pairs, 1).cpu()
        if self.snapshots is None:
            y[1] = y[1].roll(1, 0)
            self.stats = self.rule(self.stats, x, y, sensor[lanes])
        else:
            self.stats = t.stack(
                [
                    model(row, a, b, z)
                    for model, row, a, b, z in zip(
                        self.snapshots, self.stats, x, y, sensor[lanes]
                    )
                ]
            )
        # estimate was computed before either the image pair or the new state.
        if self.snapshots is not None:
            return estimate[:4].reshape(-1, 1)

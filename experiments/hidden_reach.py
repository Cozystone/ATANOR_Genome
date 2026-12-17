"""Roll visual activity through the measured motion of intervening reaches."""

import numpy as np
import torch as t
from torch import nn
from .strip import Strip
from .scale_eye import frames
from .rigid_family import family
from .rotor import P, F


class Transport(nn.Module):
    def __init__(self):
        super().__init__()
        self.flow = nn.Sequential(
            nn.Linear(18, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 17),
        )

    def forward(self, h, path):
        for d in path.split(1, dim=1):
            h = h + d * self.flow(t.cat([h, d], 1))
        return h


def train(seed):
    t.manual_seed(190000 + seed)
    state = t.load(f"runs/seq_varied_{seed}.pt", weights_only=True)
    eye = Strip().cuda().requires_grad_(False)
    eye.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("eye.")})
    model = Transport().cuda()
    opt = t.optim.Adam(model.parameters())
    basis = t.tensor(np.array(list(family())), device="cuda", dtype=t.float32).reshape(
        -1, 3, 14
    )[:, :, [2, 5, 13]]
    n = 256
    for i in range(2000):
        f = nn.functional.normalize(t.randn(n, 16, device="cuda"))
        g = t.rand(n, device="cuda") * 2 - 1
        u = t.stack(
            [
                t.tensor(a, device="cuda", dtype=t.float32)[
                    t.randint(len(a), (n,), device="cuda")
                ]
                for a in (P, P, F)
            ],
            1,
        )
        c = t.rand(n, 1, device="cuda") * 2 - 0.5
        raw = u * (1 + c) / (1 + c * u.abs() / float(P[-1]))
        positions = (
            raw[:, :, None] * basis[t.randint(len(basis), (n,), device="cuda")]
        ).sum(1)
        path = t.diff(positions, dim=1, prepend=t.zeros_like(positions[:, :1]))
        pair = frames(f.repeat(2, 1), t.cat([g, g - positions[:, -1]]), False)
        before, after = eye(nn.functional.avg_pool2d(pair, 8)).chunk(2)
        loss = (model(before, path) - after).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 1000 == 0:
            print(seed, i, loss.item(), flush=True)
    t.save(model.cpu().state_dict(), f"runs/hidden_reach_{seed}.pt")


if __name__ == "__main__":
    for seed in (1, 2):
        train(seed)


class HiddenAudit:
    def __init__(self, seed, b, spring, linear):
        from .spring import Spring
        from .rotor import Rotor
        from .visual_remap import Remap

        self.arm = Spring(b, 1, linear) if spring else Rotor(b, 1)
        self.spring, self.linear = spring, linear
        with t.random.fork_rng(devices=[]):
            self.net = Transport()
            self.single = Remap()
        for model, name in ((self.net, "hidden_reach"), (self.single, "remap")):
            model.load_state_dict(t.load(f"runs/{name}_{seed}.pt", weights_only=True))
        self.history = []
        self.live = []
        self.rows = []
        d = self.arm.state.shape[1]
        self.arm.state = np.eye(d)[1:]
        for length in (3, 3, 8):
            self.arm.advance(np.zeros(d - 1), length)
        self.free = self.tip()
        self.arm.state = np.zeros((3, d))
        for cmd, length in zip(np.eye(3), (3, 3, 8)):
            self.arm.advance(cmd, length)
        self.response = self.tip()

    def tip(self):
        return self.arm.state[:, 1:3].sum(1) if self.spring else self.arm.state[:, 1]

    def record(self, start, hist):
        origin = start[:, 1:3].sum(1) if self.spring else start[:, 1]
        self.history = (self.history + [(origin.copy(), hist[:, 1::2].clone())])[-2:]

    def probe(self, model, start, f, g, h, prefix, c, s, seed):
        from copy import copy
        from .picture_run import choose
        from .spring import contact
        from .asymmetric import drive

        n = len(g)
        origin = start[:, 1:3].sum(1) if self.spring else start[:, 1]
        menu = (
            np.stack(np.meshgrid(P, P, F), -1)
            .reshape(-1, 3)
            .astype(np.float32)
            .astype(float)
        )
        options = (start[:, 1:] @ self.free)[:, None] + s[:, None] * (
            drive(menu[None], c[:, None, None], False) @ self.response
        )
        results = []
        for length in (1, 2):
            if self.live:
                target, f, h, shuffled, single, learned = self.live[-length]
            else:
                target = self.history[-length][0] + g
                path = t.cat([item[1] for item in self.history[-length:]], 1)
                np.testing.assert_allclose(
                    path.sum(1).numpy(), g + origin - target, atol=1e-5
                )
                single = h
                for delta in path.split(1, 1):
                    single = self.single(single, -delta)
                shuffled = self.net(h, path.roll(2, 0))
                learned = self.net(h, path)
            relative = target - origin
            with t.random.fork_rng(devices=[0]):
                t.cuda.default_generators[0].manual_seed(seed)
                img = frames(f.cuda(), t.tensor(relative, device="cuda"), True)
                fresh = model.eye(nn.functional.avg_pool2d(img, 8)).cpu()
            views = t.cat([h, shuffled, fresh, single, learned])
            brain = copy(model)
            brain.context = model.context[n : 2 * n].repeat(5, 1)
            self.arm.state = np.tile(start, (5, 1))
            past = views[:, :0]
            for j, (actions, duration) in enumerate(zip((P, P, F), (3, 3, 8))):
                u = choose(brain, views, j, past if j else prefix.repeat(5, 1), actions)
                raw = drive(
                    u[:, 0].numpy().astype(float), np.tile(c, 5), False
                ) * np.tile(s, 5)
                z = self.arm.advance(raw, duration)
                past = t.cat([past, u, t.tensor(z).float()[:, None]], 1)
            pos = self.tip().reshape(5, n)
            assert np.abs(pos[:, :, None] - options).min(2).max() < 1e-6
            ok = contact(self.linear, target, pos)
            possible = contact(self.linear, target[:, None], options).any(1)
            assert (possible | ~ok).all()
            results.append(
                [
                    [
                        int(mask.sum()),
                        int(possible[mask].sum()),
                        *ok[:, mask].sum(1).tolist(),
                    ]
                    for mask in (np.ones(n, bool), abs(relative) <= 1)
                ]
            )
        self.rows.append(results)

    def preview(self, eye, start, seed):
        origin = start[:, 1:3].sum(1) if self.spring else start[:, 1]
        n = len(start)
        rng = np.random.default_rng(seed)
        f = nn.functional.normalize(t.tensor(rng.normal(size=(n, 16)), dtype=t.float32))
        g = rng.uniform(-1, 1, n)
        with t.random.fork_rng(devices=[0]):
            t.cuda.default_generators[0].manual_seed(seed)
            image = frames(f.cuda(), t.tensor(g, device="cuda"), True)
            h = eye(nn.functional.avg_pool2d(image, 8)).cpu()
        self.live = self.live[-1:] + [(origin + g, f, h, h, h, h)]

    def move(self, d):
        self.live = [
            (
                goal,
                f,
                h,
                self.net(shuffled, d.roll(2, 0)),
                self.single(single, -d),
                self.net(learned, d),
            )
            for goal, f, h, shuffled, single, learned in self.live
        ]

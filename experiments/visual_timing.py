"""Learn two gates from delayed visual prediction without gate supervision."""

import sys
from .mixed_reach import Mixed
import numpy as np
import torch as t
from torch import nn
from .strip import Strip
from .scale_eye import frames


def events(rng, length, n):
    preview = np.zeros((length, n), bool)
    hidden = np.zeros_like(preview)
    for lane in range(n):
        i = rng.integers(3)
        while i < length:
            preview[i, lane] = True
            i += rng.integers(1, 4)
            if i < length:
                hidden[i, lane] = True
            i += rng.integers(1, 4)
    return preview, hidden


class Gates(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(17, 32), nn.SiLU(), nn.Linear(32, 2), nn.Sigmoid()
        )

    def forward(self, x, y, extra=None):
        # Immediate and prospective channels. No event masks enter this layer.
        delta = (x - y).abs()
        if extra is not None:
            delta = (delta + extra) / 2
        z = self.net(delta)
        return z[0, ..., 0:1], z[1, ..., 1:2]

    def step(self, x, y, state, extra=None):
        read, write = self(x, y, extra)
        return t.lerp(x[0], state, read), t.lerp(state, x[1], write)


def second_pair(eye, f, g, stable, held):
    looks = []
    for shift in (2, 3):
        img = frames(f, g, held)
        code = (
            eye(nn.functional.avg_pool2d(img, 8))
            .reshape(*stable.shape, 17)
            .to(stable.device)
        )
        looks.append(t.where(stable[..., None], code, code.roll(shift, -2)))
    return (looks[0] - looks[1]).abs()


def train(seed, four=False, budget=False, selected=False):
    if selected:
        assert budget
    t.manual_seed(212000 + seed)
    rng = np.random.default_rng(212000 + seed)
    eye = Strip().cuda().requires_grad_(False)
    weights = t.load(f"runs/seq_varied_{seed}.pt", weights_only=True)
    eye.load_state_dict({k[4:]: v for k, v in weights.items() if k.startswith("eye.")})
    m = Gates().cuda()
    if budget:
        from .sensory_budget import Selector, frozen

        assert four
        with t.random.fork_rng(devices=[]):
            m = Selector().cuda()
            two, full = [a.cuda() for a in frozen(seed)]
    opt = t.optim.Adam(m.parameters())
    steps, n = 12, 32
    total = 2 * steps * n
    for i in range(1000):
        preview, hidden = events(rng, steps, n)
        # Three independent camera renders per patch. Third is seen only by loss.
        f = nn.functional.normalize(t.randn(total, 16, device="cuda"))
        g = t.rand(total, device="cuda") * 2 - 1
        with t.no_grad():
            views = []
            for _ in range(3):
                img = frames(f, g, False)
                views.append(
                    eye(nn.functional.avg_pool2d(img, 8)).reshape(2, steps, n, 17)
                )
            x, pair, reveal = views
            mask = t.tensor(np.stack([~hidden, preview]), device="cuda")
            y = t.where(mask[..., None], pair, pair.roll(1, 2))
            extra = None
            if four and not selected:
                with t.random.fork_rng(devices=[0]):
                    t.cuda.default_generators[0].manual_seed(311000 + seed * 1000 + i)
                    extra = second_pair(eye, f, g, mask, False)
            idx = np.maximum.accumulate(
                np.where(preview, np.arange(steps)[:, None], 0), axis=0
            )
            target = t.where(
                mask[0, ..., None], reveal[0], reveal[1, idx, np.arange(n)]
            )
        if selected:
            from .omission import selected_loss

            loss = selected_loss(
                m, x, y, target, two, full, eye, f, g, mask, 411000 + seed * 1000 + i
            )
        elif budget:
            loss = m.loss(x, y, extra, target, two, full)
        else:
            state = t.zeros_like(x[0, 0])
            output = []
            for j, (a, b) in enumerate(zip(x.unbind(1), y.unbind(1))):
                pred, state = m.step(
                    a, b, state, None if extra is None else extra[:, j]
                )
                output.append(pred)
            loss = (t.stack(output) - target).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 500 == 0:
            print(seed, i, loss.item(), flush=True)
    label = "four" if four else "visual_timing"
    if budget:
        label = "selected" if selected else "budget"
    t.save(m.cpu().state_dict(), f"runs/{label}_{seed}.pt")


if __name__ == "__main__":
    for seed in (1, 2):
        train(
            seed, "--four" in sys.argv, "--budget" in sys.argv, "--selected" in sys.argv
        )


class Timed(Mixed):
    def __init__(self, seed, code, n, spring, four=False):
        super().__init__(seed, code, n, spring)
        self.show, self.use = events(np.random.default_rng(900000 + code), 192, n)
        self.diagnostics = []
        with t.random.fork_rng(devices=[]):
            self.gates = Gates()
        self.four = four
        label = "four" if four else "visual_timing"
        self.gates.load_state_dict(t.load(f"runs/{label}_{seed}.pt", weights_only=True))

    def scene(self, i, start, eye, h, g, f):
        n = self.n
        origin = (start[:, 1:3].sum(1) if self.spring else start[:, 1]).reshape(6, n)
        preview = self.show[i]
        self.hidden = self.use[i]
        seed = self.code * 1000 + i
        rng = np.random.default_rng(seed)
        texture = nn.functional.normalize(
            t.tensor(rng.normal(size=(n, 16)), dtype=t.float32)
        )
        offset = rng.uniform(-1, 1, n)
        self.goal[:, preview] = origin[:, preview] + offset[preview]
        with t.random.fork_rng(devices=[0]):
            t.cuda.default_generators[0].manual_seed(seed + 500)
            img = frames(
                t.cat([texture, f, texture]).cuda(),
                t.tensor(np.r_[offset, g, offset], device="cuda"),
                True,
            )
            shown, now, marker = eye(nn.functional.avg_pool2d(img, 8)).cpu().chunk(3)
        x = t.stack([h[:n], shown])
        pair = t.stack([now, marker])
        stable = t.tensor(np.stack([~self.hidden, preview]))
        y = t.where(stable[..., None], pair, pair.roll(1, 1))
        return origin, preview, seed, texture, offset, x, y, stable

    def sense(self, i, start, eye, h, g, f):
        n = self.n
        origin, preview, seed, texture, offset, x, y, stable = self.scene(
            i, start, eye, h, g, f
        )
        shown = x[1]
        extra = None
        if self.four:
            with t.random.fork_rng(devices=[0]):
                t.cuda.default_generators[0].manual_seed(seed + 800)
                extra = second_pair(
                    eye,
                    t.cat([f, texture]).cuda(),
                    t.tensor(np.r_[g, offset], device="cuda"),
                    stable,
                    True,
                )
        read, write = self.gates(x, y, extra)
        self.diagnostics.append(
            [
                [int(mask.sum()), float(gate[mask].sum())]
                for gate, mask in (
                    (read, self.hidden),
                    (read, ~self.hidden),
                    (write, preview),
                    (write, ~preview),
                )
            ]
        )
        motor = h.view(6, n, 17)
        for lane in (1, 2, 4):
            motor[lane] = t.lerp(motor[lane], self.codebook[lane], read)
            src = shown.roll(2, 0) if lane == 4 else shown
            self.codebook[lane] = t.lerp(self.codebook[lane], src, write)
        for lane in (0, 3):
            self.codebook[lane, preview] = shown[preview]
            motor[lane, self.hidden] = self.codebook[lane, self.hidden]
        goals = np.tile(g, (6, 1))
        goals[:5, self.hidden] = (self.goal - origin)[:5, self.hidden]
        return goals.flatten()

    def move(self, z):
        d = z.reshape(6, self.n, 1).clone()
        d[2] = d[2].roll(2, 0)
        self.codebook[1:5] = self.single(self.codebook[1:5], -d[1:5])

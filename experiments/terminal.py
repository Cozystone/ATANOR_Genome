"""Paired terminal heads. Each training scene yields just one terminal event."""

import sys
from .response import Response
import numpy as np
import torch as t
from torch import nn
from .picture_touch import Touch, frames, grid, P, F


class Terminal(Touch):
    def __init__(self, seed, mode, prefix=""):
        super().__init__()
        self.load_state_dict(
            t.load(f"runs/{prefix}touch_motor_{seed}.pt", weights_only=True)
        )
        self.requires_grad_(False)
        self.mode = mode
        self.heads[2].requires_grad_(True)
        self.motion = nn.Sequential(nn.Linear(5, 64), nn.SiLU(), nn.Linear(64, 1))
        self.contact = nn.Sequential(
            nn.Linear(18, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1)
        )

    def scores(self, h, j, history):
        if j == 2 and self.mode == "factor":
            return self.contact(t.cat([h, self.motion(history)], -1)).squeeze(-1)
        return super().scores(h, j, history)


class Conditioned(Terminal):
    def enable(self):
        self.cell = nn.GRUCell(6, 16)
        self.modulation = nn.Linear(16, 128)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)
        self.context = None

    def observe(self, history):
        self.context = self.cell(
            history, None if self.context is None else self.context.detach()
        )

    def scores(self, h, j, history):
        if j == 0 or self.context is None:
            return super().scores(h, j, history)
        head = self.heads[j]
        gain = self.modulation(self.context[: len(h)]).chunk(2, 1)[j - 1]
        if h.ndim == 3:
            gain = gain[:, None]
        pre = head[0](t.cat([h, history], -1))
        return head[1:](pre * (1 + gain)).squeeze(-1)


def delayed_grid():
    from .reach_world import world, mj, rollout

    commands = np.repeat(np.eye(3), [3, 3, 7], axis=1)
    commands = np.pad(commands, ((0, 0), (1, 0)))
    for b in (0, 1):
        m = world(b)
        states, _ = rollout.rollout(
            m, mj.MjData(m), np.zeros((3, 3)), commands[..., None]
        )
        yield states[:, :, 1]


def train(seed):
    t.manual_seed(430500 + seed)
    prefix = "causal_" if "--causal" in sys.argv else ""
    conditioned = "--conditioned" in sys.argv
    model = (Conditioned if conditioned else Terminal)(seed, "direct", prefix).cuda()
    extend = "--extend" in sys.argv
    if extend:
        model.load_state_dict(
            t.load(f"runs/{prefix}terminal_{seed}.pt", weights_only=True)
        )
        model.heads[1].requires_grad_(True)
        t.manual_seed(432500 + seed)
    curved = "--curved" in sys.argv
    if curved:
        assert extend and prefix
        model.load_state_dict(
            t.load(f"runs/causal_extend_{seed}.pt", weights_only=True)
        )
        t.manual_seed(830050 + seed)
    if conditioned:
        assert "--mixed" in sys.argv and curved
        with t.random.fork_rng(devices=[]):
            model.enable()
        model.cuda()
    opt = t.optim.Adam([p for p in model.parameters() if p.requires_grad])
    q = t.tensor(np.array(grid()), device="cuda", dtype=t.float32)
    slow = "--delayed-only" in sys.argv
    mixed = slow or "--mixed" in sys.argv
    if mixed:
        assert curved
        qlag = t.tensor(np.array(list(delayed_grid())), device="cuda", dtype=q.dtype)
        rng = t.Generator(device="cuda").manual_seed(712000 + seed)
    n = 512
    a = t.tensor(F, device="cuda", dtype=t.float32)
    p = t.tensor(P, device="cuda", dtype=t.float32).expand(n, -1)

    def choose(j, ctx):
        seq = t.cat([ctx[:, None].expand(-1, len(P), -1), p[:, :, None]], 2)
        score = model.scores(h[:, None].expand(-1, len(P), -1), j, seq)
        return p.gather(1, score.argmax(1, keepdim=True))[:, 0]

    causal = "--causal" in sys.argv
    for i in range(4000):
        f = nn.functional.normalize(t.randn(n, 16, device="cuda"))
        g = t.rand(n, device="cuda") * 2 - 1
        h = model.eye(nn.functional.avg_pool2d(frames(f, g, False), 8))
        body = t.randint(2, (n,), device="cuda")
        basis = q[body]
        if mixed and i % 16 == 0:
            basis = t.where(
                t.rand(n, 1, 1, device="cuda", generator=rng) < 0.5, qlag[body], basis
            )
        if slow:
            basis = qlag[body]
        sample = basis * (t.randint(2, (n, 1, 1), device="cuda") * 2 - 1)
        if not causal or i % 16 == 0:
            drive = sample
            if curved:
                curve = t.rand(n, device="cuda") * 2 - 0.5
            if causal:
                estimate = Response(n, "cuda")
        forecast = estimate.predict() if causal else drive[:, 0, 2]
        u = choose(0, forecast[:, None])

        def motor(a):
            return (
                a * (1 + curve) / (1 + curve * a.abs() / float(P[-1])) if curved else a
            )

        z = motor(u) * drive[:, 0, 2]
        v = choose(1, t.stack([u, z], 1))
        if extend:
            v[: n // 2] = p[0, t.randint(len(P), (n // 2,), device="cuda")]
        if causal:
            estimate.observe(u, z)
        dz = motor(u) * drive[:, 0, 5] + motor(v) * drive[:, 1, 5] - z
        w = a[t.randint(len(a), (n,), device="cuda")]
        if extend:
            hist = t.stack([u, z, v, dz], 1)[: n // 2]
            ctx3 = t.cat(
                [
                    hist[:, None].expand(-1, len(F), -1),
                    a.expand(n // 2, -1)[:, :, None],
                ],
                2,
            )
            w[: n // 2] = a[
                model.scores(h[: n // 2, None].expand(-1, len(F), -1), 2, ctx3).argmax(
                    1
                )
            ]
        pos = (t.stack([motor(u), motor(v), motor(w)], 1) * drive[:, :, -1]).sum(
            1, keepdim=True
        )
        event = (2 * ((g[:, None] - pos) / 2).sin().abs() <= 0.21).float()
        ctx = t.stack([u, z, v, dz, w], 1)
        bce = nn.functional.binary_cross_entropy_with_logits
        loss = bce(model.scores(h, 2, ctx)[:, None], event)
        if extend:
            loss = loss + bce(model.scores(h, 1, ctx[:, :3])[:, None], event)
        else:
            loss = (
                loss
                + bce(model.contact(t.cat([h, pos], 1)), event)
                + (model.motion(ctx) - pos).square().mean()
            )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if conditioned:
            model.observe(t.cat([ctx, pos - (z + dz)[:, None]], 1))
        if i % 1000 == 0:
            print(seed, i, loss.item(), flush=True)
    name = "extend" if extend else "terminal"
    if causal:
        name = "causal_" + name
    if curved:
        name = "slow" if slow else "mixed" if mixed else "curved"
    if conditioned:
        name = "conditioned"
    t.save(model.cpu().state_dict(), f"runs/{name}_{seed}.pt")


if __name__ == "__main__":
    for seed in [int(x) for x in sys.argv[1:] if x.isdigit()] or (1, 2):
        train(seed)

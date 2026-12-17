"""Paired terminal heads. Each training scene yields just one terminal event."""

import sys
import numpy as np
import torch as t
from torch import nn
from .picture_touch import Touch, frames, grid, P, F


class Terminal(Touch):
    def __init__(self, seed, mode):
        super().__init__()
        self.load_state_dict(t.load(f"runs/touch_motor_{seed}.pt", weights_only=True))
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


def train(seed):
    t.manual_seed(430500 + seed)
    model = Terminal(seed, "direct").cuda()
    extend = "--extend" in sys.argv
    if extend:
        model.load_state_dict(t.load(f"runs/terminal_{seed}.pt", weights_only=True))
        model.heads[1].requires_grad_(True)
        t.manual_seed(432500 + seed)
    opt = t.optim.Adam([p for p in model.parameters() if p.requires_grad])
    q = t.tensor(np.array(grid()), device="cuda", dtype=t.float32)
    n = 512
    a = t.tensor(F, device="cuda", dtype=t.float32)
    p = t.tensor(P, device="cuda", dtype=t.float32).expand(n, -1)

    def choose(j, ctx):
        seq = t.cat([ctx[:, None].expand(-1, len(P), -1), p[:, :, None]], 2)
        score = model.scores(h[:, None].expand(-1, len(P), -1), j, seq)
        return p.gather(1, score.argmax(1, keepdim=True))[:, 0]

    for i in range(4000):
        f = nn.functional.normalize(t.randn(n, 16, device="cuda"))
        g = t.rand(n, device="cuda") * 2 - 1
        h = model.eye(nn.functional.avg_pool2d(frames(f, g, False), 8))
        drive = q[t.randint(2, (n,), device="cuda")] * (
            t.randint(2, (n, 1, 1), device="cuda") * 2 - 1
        )
        u = choose(0, drive[:, 0, 2, None])
        z = u * drive[:, 0, 2]
        v = choose(1, t.stack([u, z], 1))
        if extend:
            v[: n // 2] = p[0, t.randint(len(P), (n // 2,), device="cuda")]
        dz = u * drive[:, 0, 5] + v * drive[:, 1, 5] - z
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
        pos = (t.stack([u, v, w], 1) * drive[:, :, -1]).sum(1, keepdim=True)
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
        if i % 1000 == 0:
            print(seed, i, loss.item(), flush=True)
    name = "extend" if extend else "terminal"
    t.save(model.cpu().state_dict(), f"runs/{name}_{seed}.pt")


if __name__ == "__main__":
    for seed in (1, 2):
        train(seed)

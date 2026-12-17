"""Motor prediction through a differentiable ridge fit on grayscale observations."""

import sys

STANDARD = "--standard" in sys.argv
PREFIX = "standard" if STANDARD else "eye"
import torch as t
from torch import nn
from torch.nn.functional import normalize


def render(f, g, held=False):
    n = len(f)
    u = lambda: t.rand(n, 1, device=f.device)
    x = ((g.reshape(n, 1) + 1) * 4).round().long()
    y = (9 * u()).long()
    j = t.arange(16, device=f.device)
    light = (0.45 + 0.2 * u()) if held else (0.8 + 0.4 * u())
    img = 0.25 + 0.45 * u() + 0.01 * t.randn(n, 144, device=f.device)
    return (
        img.scatter_add(1, (y + j // 4) * 12 + x + j % 4, light * f)
        .clamp(0, 1)
        .reshape(n, 1, 12, 12)
    )


class Eye(nn.Module):
    def __init__(self, standard=False):
        super().__init__()
        self.standard = standard
        self.net = nn.Sequential(
            nn.Conv2d(1, 64, 4),
            nn.SiLU(),
            nn.Conv2d(64, 64, 1),
            nn.SiLU(),
            nn.Conv2d(64, 17, 1),
        )

    def forward(self, x):
        if self.standard:
            x = t.nn.functional.layer_norm(x, x.shape[1:])
        y = self.net(x).flatten(2)
        return normalize((y[:, :16] * y[:, 16:].softmax(-1)).sum(-1))


def train(seed, steps=2000, n=128):
    t.manual_seed(seed)
    model = Eye(STANDARD).cuda()
    opt = t.optim.Adam(model.parameters())
    for i in range(steps):
        a = normalize(t.randn(n, 4, 16, device="cuda"))
        v = t.randn_like(a)
        b = 0.8 * a + 0.6 * normalize(v - (a * v).sum(-1, True) * a)
        f = t.cat([a, b], 1).repeat(1, 2, 1).flatten(0, 1)
        g = t.rand(len(f), device="cuda") * 2 - 1
        k, q = model(render(f, g)).reshape(n, 16, 16).chunk(2, 1)
        # Unit pulses. Fit on eight first encounters, predict fresh views.
        s = t.randint(2, (n, 4, 1), device="cuda").float() * 2 - 1
        z = t.cat([s, -s], 1)
        w = t.linalg.solve(k @ k.mT + t.eye(8, device="cuda"), z)
        loss = (q @ k.mT @ w - z).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 500 == 0:
            print(seed, i, loss.item(), flush=True)
    t.save(model.cpu().state_dict(), f"runs/{PREFIX}_{seed}.pt")


if __name__ == "__main__":
    for seed in range(1, 7):
        train(seed)

"""Moving grayscale patches at variable scale. Raw frames only for the retina."""

import sys
import torch as t
from torch import nn
import torch.nn.functional as F
from .creator_eye import retina


def frames(f, g, held):
    n = len(f)
    u = lambda: t.rand(n, 1, device=f.device)
    size = (16 + 33 * u()).floor()
    x = ((g.view(-1, 1) + 1) * 0.5 * (128 - size)).round()
    y = ((128 - size) * u()).round()
    j = t.arange(128, device=f.device)

    def axis(offset):
        return ((j - offset) * 4 / size).floor().long()

    a, b = axis(x), axis(y)
    idx = (a[:, None, :] + 4 * b[:, :, None]).clamp(0, 15)
    vals = f.gather(1, idx.flatten(1))
    keep = ((a >= 0) & (a < 4))[:, None, :] & ((b >= 0) & (b < 4))[:, :, None]
    light = (0.45 + 0.2 * u()) if held else (0.8 + 0.4 * u())
    bg = 0.25 + 0.45 * u()
    img = bg + light * vals * keep.flatten(1) + 0.01 * t.randn_like(vals)
    return img.clamp(0, 1).view(n, 1, 128, 128)


class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 17, 3),
        )

    def forward(self, z):
        n, l = z.shape[:2]
        y = (
            self.net(F.layer_norm(z, (16, 16)).reshape(n * l, 1, 16, 16))
            .reshape(n, l, 17, -1)
            .transpose(1, 2)
            .flatten(2)
        )
        return F.normalize((y[:, :16] * y[:, 16:].softmax(-1)).sum(2))


def crops(img, cx, cy):
    n = len(img)
    out = []
    for d in [16, 32, 64, 128]:
        j = t.arange(d, device=img.device)

        def pos(c):
            return (128 * c[:, None] - d / 2).clamp(0, 128 - d).long() + j

        idx = 128 * pos(cy)[:, :, None] + pos(cx)[:, None, :]
        patch = img.flatten(1).gather(1, idx.flatten(1)).view(n, 1, d, d)
        out.append(F.avg_pool2d(patch, d // 16))
    return t.cat(out, 1)


def train(seed, n=16):
    t.manual_seed(seed)
    model = Fusion().cuda()
    import copy

    nets = [model, copy.deepcopy(model)]
    opt = t.optim.Adam([p for m in nets for p in m.parameters()])
    for i in range(2000):
        a = F.normalize(t.randn(n, 4, 16, device="cuda"), dim=-1)
        v = t.randn_like(a)
        b = 0.8 * a + 0.6 * F.normalize(v - (a * v).sum(-1, True) * a, dim=-1)
        f = t.cat([a, b], 1).repeat(1, 2, 1).flatten(0, 1)
        g = t.rand(len(f), device="cuda") * 2 - 1
        z = crops(frames(f, g, False), *t.rand(2, len(f), device="cuda"))
        s = t.randint(2, (n, 4, 1), device="cuda").float() * 2 - 1
        target = t.cat([s, -s], 1)
        losses = []
        for net, img in zip(nets, [z, z[:, -1:]]):
            k, q = net(img).reshape(n, 16, 16).chunk(2, 1)
            w = t.linalg.solve(k @ k.mT + t.eye(8, device="cuda"), target)
            losses.append((q @ k.mT @ w - target).square().mean())
        opt.zero_grad()
        sum(losses).backward()
        opt.step()
        if i % 500 == 0:
            print(seed, i, *[l.item() for l in losses], flush=True)
    t.save([m.cpu().state_dict() for m in nets], f"runs/scales_{seed}.pt")


if __name__ == "__main__":
    for seed in (1, 2):
        train(seed)

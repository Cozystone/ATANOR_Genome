"""Synthetic actions and first proprioceptive events; no target response labels."""

import torch as t
import torch.nn.functional as F
from .scale_eye import Fusion, frames
from .free_reach import P
from .temporal import grid
from .selective import Reader, features, view
from .motifs_test import Feedback, Moments
from .surface import stream


def move(sign, arm):
    actions = t.as_tensor(P, dtype=t.float32, device=sign.device)
    u = actions[t.randint(len(P), sign.shape, device=sign.device)]
    z = u * sign * arm
    return u, z


def normalized(u, z):
    d = u.abs().masked_fill(u == 0, 1)
    return u / d, z / d


def train(seed):
    t.manual_seed(seed)
    net = Fusion().cuda()
    opt = t.optim.Adam(net.parameters())
    gains = t.tensor([q[0, 2] for q in grid()], dtype=t.float32, device="cuda")
    n = 16
    for i in range(2000):
        a = F.normalize(t.randn(n, 4, 16, device="cuda"), dim=-1)
        v = t.randn_like(a)
        b = 0.8 * a + 0.6 * F.normalize(v - (a * v).sum(-1, True) * a, dim=-1)
        f = t.cat([a, b], 1).repeat(1, 2, 1).flatten(0, 1)
        g = t.rand(len(f), device="cuda") * 2 - 1
        img = F.avg_pool2d(frames(f, g, False), 8)
        s = t.randint(2, (n, 4, 1), device="cuda").float() * 2 - 1
        u, z = normalized(
            *move(
                t.cat([s, -s], 1).repeat(1, 2, 1),
                gains[t.randint(2, (n, 1, 1), device="cuda")],
            )
        )
        k, q = (net(img).reshape(n, 16, 16) * u).chunk(2, 1)
        obs, target = z.chunk(2, 1)
        w = t.linalg.solve(k @ k.mT + t.eye(8, device="cuda"), obs)
        loss = (q @ k.mT @ w - target).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 500 == 0:
            print(seed, i, loss.item(), flush=True)
    t.save(net.cpu().state_dict(), f"runs/free_eye_{seed}.pt")
    train_reader(seed, net.cuda().requires_grad_(False), gains.cpu())


def train_reader(seed, net, gains):
    t.manual_seed(480000 + seed)
    reader = Reader()
    mem, mom = Feedback(64), Moments(64)
    arm = gains[t.randint(2, (64, 1))]
    data = []
    for i, f, s, g in stream(4400 + seed, 64):
        if i == 32:
            break
        keys = t.stack([view(net, f, g, False) for _ in range(3)], 1)
        scale = mom.modal(t.ones(64, 1))
        x = features(keys, mem, scale)
        u, z = move(t.tensor(s).float()[:, None], arm)
        active = (u != 0) & (scale > 0)
        data.append(
            (x[active[:, 0]], (z[active] / (u[active] * scale[active]))[:, None])
        )
        event = t.cat([u, z], 1)
        mem.update(keys[:, 0], mem.read(keys[:, 0]), event, True)
        mom.update(event)
    x, y = [t.cat(v) for v in zip(*data)]
    opt = t.optim.Adam(reader.parameters())
    for _ in range(32):
        for idx in t.randperm(len(x)).split(128):
            a, b = x[idx], y[idx]
            loss = (reader.combine(a) - b).square()
            gain = (a[:, 0, :1] - b).square() - loss.detach()
            opt.zero_grad()
            (loss + (reader.score(a[:, 0]) - gain).square()).mean().backward()
            opt.step()
    reader.cut.copy_(reader.score(x[:, 0]).detach().median())
    t.save(reader.state_dict(), f"runs/free_reader_{seed}.pt")


if __name__ == "__main__":
    for seed in (1, 2):
        train(seed)

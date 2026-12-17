"""Learn which sensory evidence predicts bodily consequences of motor bursts."""

import sys
import torch as t
from torch import nn
from .modulate import load
from .contact_world.world import ContactWorld, CENTRES, TIP, DWELL, SLOW, DRAIN


def torque(a, j):
    return float((a > 16) - (a < 16)) if j < abs(a - 16) else 0.0


def paths():
    w = ContactWorld()
    rows = []
    for a in range(33):
        w.reset(0)
        start = w.data.qpos[0]
        row = []
        for j in range(32):
            s, _, _ = w.step(torque(a, j))
            row.append([w.data.qpos[0] - start, s[67] * 4])
        rows.append(row)
    return t.tensor(rows, dtype=t.float32)


def whole(x):
    return 1 - (1 - x).square()


class Consequence(nn.Module):
    def __init__(self, seed):
        super().__init__()
        core, _ = load(seed)
        self.cell = core.cell.requires_grad_(True)
        self.focus = nn.Parameter(t.randn(33, 32) / 32)
        self.head = nn.Sequential(
            nn.Linear(19, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2)
        )

    def sense(self, retina, a):
        return (retina * self.focus[a].unsqueeze(-2)).sum(-1)

    def predict(self, h, z, store):
        return self.head(t.cat([h, z, store[..., None]], -1))

    def trace(self, z, a, store, delta, light):
        y = t.stack([(a - 16) / 16, store, delta, light], -1)
        joint = t.cat([z, y], -1)
        if hasattr(self, "cross"):
            joint = joint + (z.unsqueeze(-1) * y.unsqueeze(-2)).flatten(-2) @ self.cross
        return joint

    def interactions(self):
        self.cross = nn.Parameter(self.focus.new_zeros(8, 6))


from functools import lru_cache


@lru_cache
def sizes(device):
    return t.tensor([0.16, 0.16, 0.09], device=device), t.tensor(
        [0.105, 0.105, 0.06], device=device
    )


def sample(p, centres, scenes=False):
    n, l = 384, 32

    def rand(*dims):
        return t.rand(n, l, *dims, device=p.device)

    a = (rand() * 33).long()
    pos = (rand(3) * 2 - 1) * t.pi
    # Random circular offsets. Synthetic training allows overlapping objects.
    dist = (pos[..., None] - centres + t.pi) % (2 * t.pi) - t.pi
    width = sizes(p.device)[0]
    bumps = (-0.5 * (dist / width[:, None]).square()).exp()
    retina = t.stack([bumps[:, :, 0] + 0.6 * bumps[:, :, 2], bumps[:, :, 1]], 2)
    light = (rand() > 0.5).float()
    regime = t.randint(3, (n, 1), device=p.device)
    flip = (rand() < 0.5) & (light == 0) & (regime != 0)
    sign = ((flip.long().cumsum(1) + t.randint(2, (n, 1), device=p.device)) % 2) * 2 - 1
    gains = t.stack(
        [
            t.where((sign > 0) | (regime == 2), 0.3, -0.2),
            t.where((sign < 0) | (regime == 2), 0.3, -0.2),
            0.03 * sign,
        ],
        -1,
    )
    store = rand()
    if scenes:
        return retina, pos, store, light, gains
    return outcome(p, retina, pos, a, store, light, gains)


def outcome(p, retina, pos, a, store, light, gains):
    motion = p[a]
    near = (
        2 * ((pos[..., None] - motion[:, :, None, :, 0]) * 0.5).sin().abs()
        <= TIP + sizes(p.device)[1][:, None]
    )
    still = near & (motion[:, :, None, :, 1].abs() < SLOW)
    taken = still.unfold(-1, DWELL, 1).all(-1).any(-1)
    after = (store - 32 * DRAIN + (taken * gains).sum(-1)).clamp(0, 1)
    return retina, a, store, after - store, light, near.any(-1).any(-1).float()


def train(seed, name="consequence"):
    if name not in ("consequence", "body_only", "aligned_body", "contact_cross"):
        raise ValueError(name)
    t.manual_seed(521000 + seed)
    m = Consequence(seed).cuda()
    if name == "contact_cross":
        m.interactions()
    p = paths().cuda()
    centres = t.tensor(CENTRES, dtype=t.float32, device="cuda")
    opt = t.optim.Adam(m.parameters())
    for i in range(4000):
        x, a, s, d, light, touch = sample(p, centres)
        if name != "consequence":
            light = nn.functional.pad(light[:, 1:], (0, 1), value=1.0)
        z = m.sense(x, a)
        out, _ = m.cell(m.trace(z, a, s, d, light))
        h = nn.functional.pad(out[:, :-1], (0, 0, 1, 0))
        y = m.predict(h, z, s)
        body = (y[..., 0] - (whole(s + d) - whole(s))).square().mean()
        tactile = nn.functional.binary_cross_entropy_with_logits(y[..., 1], touch)
        loss = body if name in ("body_only", "contact_cross") else body + tactile
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 500 == 0:
            print(seed, i, body.item(), tactile.item(), flush=True)
    t.save(m.cpu().state_dict(), f"runs/{name}_{seed}.pt")


if __name__ == "__main__":
    train(int(sys.argv[1]), *sys.argv[2:])

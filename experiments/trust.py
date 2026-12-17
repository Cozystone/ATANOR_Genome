"""Learn a causal correction to a fast prediction, preserving its write path."""

import sys
import torch as t
from torch import nn
import torch.nn.functional as F


class Trust(nn.Module):
    def __init__(self):
        super().__init__()
        self.core = nn.GRU(5, 16, batch_first=True)
        self.out = nn.Sequential(nn.Linear(18, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, x, h=None):
        y, h = self.core(x, h)
        return x[:, :, :1] + self.out(t.cat([x[:, :, :2], y], 2)), h


class Bound(Trust):
    def __init__(self):
        super().__init__()
        self.local = nn.GRU(16, 16, batch_first=True)
        self.out = nn.Sequential(nn.Linear(19, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, x, h=None):
        y, h1 = self.core(x[:, :, :5], None if h is None else h[0])
        z, h2 = self.local(x[:, :, 21:], None if h is None else h[1])
        match = (z * x[:, :, 5:21]).sum(2, keepdim=True)
        return x[:, :, :1] + self.out(t.cat([x[:, :, :2], y, match], 2)), (h1, h2)


class Shared(Bound):
    """Visual vector with axis-independent dynamics from the scalar stream."""

    def __init__(self):
        super().__init__()
        self.local = nn.Linear(16, 2)

    def forward(self, x, h=None):
        y, h1 = self.core(x[:, :, :5], None if h is None else h[0])
        decay, gain = self.local(y).chunk(2, -1)
        log = F.logsigmoid(decay).cumsum(1)
        drive = gain * x[:, :, 21:]
        if x.size(1) == 1:
            z = drive
        else:
            weights = (log - log.transpose(1, 2)).clamp_max(0).exp().tril()
            z = weights @ drive
        if h is not None:
            z = z + log.exp() * h[1]
        match = (z * x[:, :, 5:21]).sum(2, keepdim=True)
        return x[:, :, :1] + self.out(t.cat([x[:, :, :2], y, match], 2)), (
            h1,
            z[:, -1:].contiguous(),
        )


def evidence(u, z, p, unit=False):
    err = (z - u * p) * u.sign()
    return err / u.abs().masked_fill(u == 0, 1) if unit else err


def bind(key, u, z, x, unit=False):
    residual = evidence(u, z, x[:, :, 0], unit)
    prev = F.pad((key * residual[:, :, None])[:, :-1], (0, 0, 1, 0))
    return t.cat([x, key, prev], 2)


def sample(n=96, length=96, device="cuda"):
    def rand(*shape):
        return t.rand(*shape, device=device)

    def noise(*shape):
        return t.randn(*shape, device=device)

    a = F.normalize(noise(n, 4, 16), dim=2)
    b = noise(n, 4, 16)
    rho = 0.5 + 0.45 * rand(n, 1, 1)
    b = rho * a + (1 - rho.square()).sqrt() * F.normalize(
        b - a * (a * b).sum(2, True), dim=2
    )
    s = (rand(n, 4) > 0.5).float() * 2 - 1
    flip = (rand(n, 4) < rand(n, 1)).float()
    tick = t.arange(length, device=device)
    start = 12 + rand(n, 1) * 32
    change = (tick >= start) & (tick < start + 12 + rand(n, 1) * 36)
    item = t.randint(4, (n, length), device=device)
    idx = t.arange(n, device=device)[:, None]
    key = F.normalize(
        t.cat([a, b], 1)[idx, item + 4 * change.long()]
        + noise(n, length, 16) * rand(n, 1, 1) * 0.08,
        dim=2,
    )
    sign = s[idx, item] * (1 - 2 * change * flip[idx, item])
    u = t.randint(-4, 5, (n, length), device=device) * 0.13
    curve = (rand(n, 1) * 2 - 0.5) * change
    z = (
        sign * (0.4 + 0.2 * rand(n, 1)) * u * (1 + curve) / (1 + curve * u.abs() / 0.52)
        + noise(n, length) * 0.004
    )
    return key, u, z


def motion(p, u, z, aligned=False):
    direction = u.sign() if aligned else 1
    return t.stack([p * u * direction, z * direction, u.abs()], -1)


def sequence(key, u, z, aligned=False):
    # Prefix sufficient statistics exclude current events.
    def past(x):
        return t.cat([t.zeros_like(x[:, :1]), x[:, :-1]], 1)

    x = key * u.sign().unsqueeze(2)
    y = z / u.abs().masked_fill(u == 0, 1)
    gram = past((x.unsqueeze(3) * x.unsqueeze(2)).cumsum(1)) + t.eye(
        16, device=x.device
    )
    rhs = past((x * y.unsqueeze(2)).cumsum(1))
    v = t.linalg.solve_ex(gram, key.unsqueeze(3))[0].squeeze(3)
    p = (v * rhs).sum(2)
    lev = (v * key).sum(2)
    return t.cat([t.stack([p, lev], 2), past(motion(p, u, z, aligned))], 2)


def train(seed):
    t.manual_seed(540000 + seed)
    unit = "--unit" in sys.argv
    aligned = "--frame" in sys.argv
    shared = aligned or unit or "--shared" in sys.argv
    bound = shared or "--bound" in sys.argv
    name = (
        "frame"
        if aligned
        else "unit" if unit else "shared" if shared else "bound" if bound else "trust"
    )
    m = (Shared() if shared else Bound() if bound else Trust()).cuda()
    opt = t.optim.Adam(m.parameters())
    for i in range(2000):
        key, u, z = sample()
        x = sequence(key, u, z, aligned)
        if bound:
            x = bind(key, u, z, x, unit)
        pred = m(x)[0][:, :, 0]
        loss = (pred * u - z).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 250 == 0:
            print(seed, i, loss.item(), flush=True)
    t.save(m.cpu().state_dict(), f"runs/{name}_{seed}.pt")


if __name__ == "__main__":
    for seed in (1, 2):
        train(seed)

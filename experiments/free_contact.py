"""Learn net bodily changes up to scene disappearance from motor outcomes."""

import sys
import torch as t
from torch import nn
from .contact_horizon import paths, sample, CENTRES, DRAIN
from .contact_world.world import MEAL, HARM, TASTE

WIDTH = 24
PERIOD = 26


class Free(nn.Module):
    def __init__(self, bias=False):
        super().__init__()
        if bias:
            self.bias = nn.Parameter(t.zeros(33, 8))
        self.focus = nn.Parameter(t.randn(33, 4, 32) / 32)
        self.register_buffer("freq", t.randn(8) * 32)
        self.encoder = nn.Sequential(nn.Linear(25, 32), nn.SiLU(), nn.Linear(32, 12))
        self.cell = nn.GRU(12, WIDTH, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(WIDTH + 8, 48),
            nn.SiLU(),
            nn.Linear(48, 48),
            nn.SiLU(),
            nn.Linear(48, 2),
        )
        self.value = nn.Sequential(nn.Linear(WIDTH, 48), nn.SiLU(), nn.Linear(48, 1))

    def vision(self, x):
        return getattr(self, "bias", 0) + (
            (x @ self.focus.flatten(0, 1).T)
            .unflatten(-1, (33, 4))
            .transpose(-3, -2)
            .flatten(-2)
        )

    def trace(self, z, d, l):
        u = d[..., None] * self.freq
        return self.encoder(t.cat([z, u.cos(), u.sin(), l[..., None]], -1))

    def predict(self, h, z):
        return self.head(t.cat([h.unsqueeze(-2).expand(*z.shape[:-1], WIDTH), z], -1))


def train(seed):
    t.manual_seed(seed)
    m = Free().cuda()
    p = paths()[:, :PERIOD].cuda()
    c = t.tensor(CENTRES, device="cuda", dtype=t.float32)
    n, l = 96, 24
    opt = t.optim.Adam(m.parameters(), capturable=True)

    def choose(x, s):
        with t.no_grad():
            best = m.predict(s.new_zeros(n, l, WIDTH), m.vision(x))[..., 0].argmax(-1)
            return t.where(t.rand_like(s) < 0.5, best, t.randint_like(best, 33))

    def step():
        opt.zero_grad(set_to_none=True)
        x, a, _, _, _, _, lights, d = sample(p, c, n, l, True, True, choose)
        z = m.vision(x)
        tracks = m.trace(z, d, lights)
        picked = tracks.gather(2, a[..., None, None].expand(-1, -1, 1, 12)).squeeze(2)
        past, _ = m.cell(picked)
        h = nn.functional.pad(past[:, :-1], (0, 0, 1, 0))
        pred = m.predict(h, z)
        v = m.value(h).squeeze(-1)
        with t.no_grad():
            _, after = m.cell(
                tracks.reshape(-1, 1, 12),
                h[:, :, None].expand(-1, -1, 33, -1).reshape(1, -1, WIDTH).contiguous(),
            )
            # Parallel simulator's terminal transitions hide the scene.
            terminal = (d == MEAL) | (d == -HARM)
            near = d - DRAIN * PERIOD
            target = near + (~terminal) * m.value(after).view_as(d)
            selected = target.gather(-1, pred[..., 1].argmax(-1, keepdim=True)).squeeze(
                -1
            )
        loss = (
            (pred[..., 0] - near).square().mean()
            + (pred[..., 1] - target).square().mean()
            + (v - selected).square().mean()
        )
        loss.backward()
        opt.step()
        return loss

    for i in range(6000):
        loss = step()
        if (i + 1) % 1000 == 0:
            print(seed, i + 1, loss.item(), flush=True)
    t.save(m.state_dict(), f"runs/free_{seed}.pt")


if __name__ == "__main__":
    train(int(sys.argv[1]))

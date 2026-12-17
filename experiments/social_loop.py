"""Social motor prediction. World state is used only for synthetic data and scoring."""

from pathlib import Path
import sys
import torch as t
from torch import nn
from .consequence import paths
from .social_world.world import (
    CENTRES,
    APART,
    SHAPE,
    MEAL,
    HARM,
    TIP,
    RADIUS,
    SLOW,
    DWELL,
    FLIP,
    ABSENT,
    ABLE,
)


class Agent(nn.Module):
    def __init__(self, direct=False):
        super().__init__()
        self.direct = direct
        self.focus = nn.Parameter(t.randn(33, 4, 32) / 32)
        self.eye = nn.Sequential(
            nn.Conv1d(3, 16, 7, padding=3),
            nn.SiLU(),
            nn.Conv1d(16, 16, 5, padding=2),
            nn.SiLU(),
            nn.AdaptiveMaxPool1d(1),
        )
        self.base = nn.Sequential(
            nn.Linear(24, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 1)
        )
        self.cell = nn.GRU(26, 32, batch_first=True)
        self.correction = nn.Sequential(
            nn.Linear(57, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 1)
        )

    def encode(self, x, trace):
        n, l = x.shape[:2]
        z = (
            (x @ self.focus.flatten(0, 1).T)
            .reshape(n, l, 2, 33, 4)
            .transpose(2, 3)
            .flatten(3)
        )
        f = self.eye(trace.flatten(0, 1).transpose(1, 2)).reshape(n, l, 16)
        candidates = t.cat((z, f[:, :, None].expand(-1, -1, 33, -1)), -1)
        return candidates, self.base(candidates).squeeze(-1)

    def read(self, c, b, h):
        return self.correction(
            t.cat((c, b.detach()[..., None], h[:, :, None].expand(-1, -1, 33, -1)), -1)
        ).squeeze(-1)

    def update(self, c, b, a, actual, h=None):
        chosen = c.gather(2, a[..., None, None].expand(-1, -1, 1, 24)).squeeze(2)
        prior = b.detach().gather(2, a[..., None])
        inp = t.cat((chosen, prior, actual[..., None] - prior), -1)
        return self.cell(inp, h)

    def score(self, b, r):
        return r if self.direct else b + r

    def loss(self, x, trace, target):
        c, b = self.encode(x, trace)
        with t.no_grad():
            # One scouting pass, no outcome enters its own command.
            a = b.argmax(-1)
            h = self.update(c, b, a, target.gather(-1, a[..., None]).squeeze(-1))[0]
            a = self.score(
                b, self.read(c, b, nn.functional.pad(h[:, :-1], (0, 0, 1, 0)))
            ).argmax(-1)
        states, _ = self.update(c, b, a, target.gather(-1, a[..., None]).squeeze(-1))
        r = self.read(c, b, nn.functional.pad(states[:, :-1], (0, 0, 1, 0)))
        return (b - target).square().mean() + (
            self.score(b.detach(), r) - target
        ).square().mean()


def sample(p, c, shape, n=32, l=16):
    device = p.device

    def rand(*tail):
        return t.rand(n, l, *tail, device=device)

    regime = t.randint(4, (n, 1), device=device)
    good = ((rand() < FLIP).long().cumsum(1) + t.randint(2, (n, 1), device=device)) % 2
    other = t.where(regime == 2, (rand() < 0.5).long(), good)
    present = (rand() >= ABSENT) & (regime != 3)
    choice = (other + (rand() > t.where(regime == 1, 0.5, ABLE)).long()) % 2
    # Rotation-invariant retinal mass, simulated at every tick.
    tick = t.arange(-89, 1, device=device)
    age = tick + (rand() * 30).long()[..., None] + 52
    elapsed = age - (8 + rand() * 27).long()[..., None]
    visible = (age >= 0) & (age < 48)
    eaten = (elapsed >= 0) & present[..., None]
    glow = 0.4 + 0.5 * rand()
    pulse = shape[(elapsed + 1).clamp(0, len(shape) - 1)]
    amp = (
        glow[..., None] + 0.25 * pulse * (2 * (choice == other).float() - 1)[..., None]
    )
    far = visible[..., None] & ~(
        eaten[..., None] & (choice[..., None, None] == t.arange(2, device=device))
    )
    trace = t.cat((far.float(), (amp * visible * present[..., None])[..., None]), -1)
    trace = trace * (1 + 0.012 * t.randn_like(trace))
    gaps = -rand(3).clamp_min(1e-8).log()
    pos = (
        (APART + (2 * t.pi - 3 * APART) * gaps / gaps.sum(-1, True))
        .cumsum(2)[:, :, :2]
        .gather(2, rand(2).argsort(2))
    )
    x = (
        -0.5 * (((pos[..., None] - c + t.pi) % (2 * t.pi) - t.pi) / 0.16).square()
    ).exp()
    # Previous meal may leave both channels visible in the initial frames.
    trace[..., :2] += 1.6 * (age[..., None] >= 52)
    dist = 2 * ((pos[:, :, None, :, None] - p[:, None, :, 0]) * 0.5).sin().abs()
    hit = (
        ((dist <= TIP + RADIUS) & (p[:, None, :, 1].abs() < SLOW))
        .unfold(-1, DWELL, 1)
        .all(-1)
        .any(-1)
    )
    gains = t.where(good[..., None] == t.arange(2, device=device), MEAL, -HARM)
    target = (hit * gains[:, :, None]).sum(-1)
    # Locations at non-own decision times, with zero bodily change.
    x3 = t.stack((rand(2, 32) * 0, rand(2, 32) * 0, x), 2)
    for j in range(2):
        mass = trace[:, :, j * 30 + 29, :2]
        direction = rand(2) * 2 * t.pi
        x3[:, :, j] = (
            mass[..., None]
            * (
                -0.5
                * (
                    ((direction[..., None] - c + t.pi) % (2 * t.pi) - t.pi) / 0.10
                ).square()
            ).exp()
        )
    return (
        x3.flatten(1, 2),
        trace.reshape(n, 3 * l, 30, 3),
        nn.functional.pad(target[:, :, None], (0, 0, 2, 0)).flatten(1, 2),
    )


def train(seed, direct=False):
    t.manual_seed(810000 + seed)
    m = Agent(direct).cuda()
    opt = t.optim.Adam(m.parameters())
    p = paths()[:, :30].cuda()
    c = t.tensor(CENTRES, device="cuda").float()
    shape = t.tensor([0.0, *SHAPE, 0.0], device="cuda")
    for i in range(4000):
        loss = m.loss(*sample(p, c, shape))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 1000 == 0:
            print(seed, direct, i, loss.item(), flush=True)
    Path("runs").mkdir(exist_ok=True)
    t.save(m.cpu().state_dict(), f"runs/social_{seed}_{int(direct)}.pt")


if __name__ == "__main__":
    train(int(sys.argv[1]), "--direct" in sys.argv)

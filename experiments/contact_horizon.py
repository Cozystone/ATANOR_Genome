"""Predict bodily outcomes one and two decisions away. No action labels."""

import sys
from pathlib import Path
import torch as t
from torch import nn
from .consequence import paths, whole, DRAIN, DWELL, TIP, SLOW, CENTRES
from .modulate import load
from .contact_world.world import APART
from .consequence_eval import life, pool, REGIMES
import json


class Horizon(nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.cell = load(seed)[0].cell.requires_grad_(True)
        self.focus = nn.Parameter(t.randn(33, 4, 32) / 32)
        self.project = nn.Linear(8, 2)
        self.head = nn.Sequential(
            nn.Linear(25, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2)
        )
        self.near = False

    def sense(self, x, a):
        return (x @ self.focus[a].transpose(-1, -2)).flatten(-2)

    def trace(self, z, a, s, d, light):
        return t.cat(
            [self.project(z), t.stack([(a - 16) / 16, s, 32 * d, light], -1)], -1
        )

    def predict(self, h, z, s):
        y = self.head(t.cat([h, z, s[..., None]], -1))
        return y if self.near else y.flip(-1)


def sample(
    p,
    c,
    n=128,
    l=32,
    forks=False,
    temporal=False,
    sampler=None,
    physical=False,
    retained=False,
    actor=None,
    persistence=False,
):
    def rand(*shape):
        return t.rand(n, l, *shape, device=p.device)

    gaps = -rand(4).clamp_min(1e-10).log()
    loc = (APART + (2 * t.pi - 4 * APART) * gaps / gaps.sum(2, True)).cumsum(2)
    pos = loc[:, :, :3].gather(2, rand(3).argsort(2))
    delta = (pos[..., None] - c + t.pi) % (2 * t.pi) - t.pi
    peaks = (-0.5 * (delta / p.new_tensor([0.16, 0.16, 0.09])[:, None]).square()).exp()
    x = t.stack([peaks[:, :, 0] + 0.6 * peaks[:, :, 2], peaks[:, :, 1]], 2)
    a = (rand() * 33).long()
    regime = t.randint(3, (n, 1), device=p.device)
    shade = rand() < 0.5
    coin = rand() < 0.5
    initial = t.randint(2, (n, 1), device=p.device)
    s = rand()
    if hasattr(actor, "generate"):
        return actor.generate(p, c, pos, s, shade, coin, regime, initial)
    if sampler is not None:
        a = sampler(x, s)
    motor = getattr(actor, "motor", False)
    if motor:
        x[:, 0] = 0
    if actor is not None:
        a = actor(x, s, pos, p, shade, coin, regime, initial)
    motion = p[a]
    near = (
        2 * ((pos[..., None] - motion[:, :, None, :, 0]) * 0.5).sin().abs()
        <= TIP + p.new_tensor([0.105, 0.105, 0.06])[:, None]
    )
    still = near & (motion[:, :, None, :, 1].abs() < SLOW)
    taken = still.unfold(-1, DWELL, 1).all(-1).any(-1)
    if motor:
        taken[:, 0] = False
    dark = shade & taken[:, :, :2].any(-1)
    flip = dark & coin & (regime != 0)
    sign = 2 * ((flip.long().cumsum(1) - flip.long() + initial) % 2) - 1
    gain = t.stack(
        [
            t.where((sign > 0) | (regime == 2), 0.3, -0.2),
            t.where((sign < 0) | (regime == 2), 0.3, -0.2),
            0.03 * sign,
        ],
        -1,
    )
    end = (s - 32 * DRAIN + (taken * gain).sum(-1)).clamp(0, 1)
    if forks:
        path = p[None, None, :, None]
        hit = (
            2 * ((pos[:, :, None, :, None] - path[..., 0]) * 0.5).sin().abs()
            <= TIP + p.new_tensor([0.105, 0.105, 0.06])[:, None]
        )
        contact = (
            (hit & (path[..., 1].abs() < SLOW)).unfold(-1, DWELL, 1).all(-1).any(-1)
        )
        if motor:
            contact[:, 0] = False
        outcomes = (
            s[..., None] - 32 * DRAIN + (contact * gain[:, :, None]).sum(-1)
        ).clamp(0, 1)
        lights = ~(shade[..., None] & contact[..., :2].any(-1))
        if motor:
            duration = 16 + (t.arange(33, device=p.device) - 16).abs()
            outcomes = (
                s[..., None] - duration * DRAIN + (contact * gain[:, :, None]).sum(-1)
            ).clamp(0, 1)
            end = outcomes.gather(-1, a[..., None]).squeeze(-1)
        if physical:
            duration = 16 + (t.arange(33, device=p.device) - 16).abs()
            arrival = (hit & (path[..., 1].abs() < SLOW)).any(-2).unfold(
                -1, DWELL, 1
            ).all(-1).float().argmax(-1) + DWELL
            current = s[..., None]
            possible = current > DRAIN * (arrival - 1)
            increment = (contact * gain[:, :, None]).sum(-1)
            sensed = t.minimum(increment, 1 - current + DRAIN * arrival)
            sensed = t.where(possible, sensed, 0.0)
            outcomes = (current - DRAIN * duration + sensed).clamp(0, 1)
            end = outcomes.gather(-1, a[..., None]).squeeze(-1)
            return x, a, s, end, (~dark).float(), outcomes, lights.float(), sensed
        if retained:
            # Second observation from the actual end of the sampled pulse.
            rel = pos - motion[:, :, -1, 0, None]
            angle = (rel[..., None] - c + t.pi) % (2 * t.pi) - t.pi
            peaks = (
                -0.5 * (angle / p.new_tensor([0.16, 0.16, 0.09])[:, None]).square()
            ).exp()
            peaks = peaks * (~taken)[..., None]
            same = t.stack([peaks[:, :, 0] + 0.6 * peaks[:, :, 2], peaks[:, :, 1]], 2)
            dist = 2 * ((rel[:, :, None, :, None] - path[..., 0]) * 0.5).sin().abs()
            touch = (dist <= TIP + p.new_tensor([0.105, 0.105, 0.06])[:, None]) & (
                path[..., 1].abs() < SLOW
            )
            hits = touch.unfold(-1, DWELL, 1).all(-1).any(-1) & (~taken[:, :, None])
            next_gain = (hits * gain[:, :, None]).sum(-1)
            reset = taken[:, :, :2].any(-1)[:, :-1]
            raw = (contact * gain[:, :, None]).sum(-1)
            return (
                x,
                a,
                s,
                end,
                (~dark).float(),
                outcomes,
                lights.float(),
                raw,
                t.where(reset[..., None, None], x[:, 1:], same[:, :-1]),
                t.where(reset[..., None], raw[:, 1:], next_gain[:, :-1]),
            )
        if persistence:
            raw = (contact * gain[:, :, None]).sum(-1)
            same_layout = t.einsum("nlak,njk->nlja", contact.float(), gain)
            changed = (same_layout != raw[:, :, None]).any(-1)
            return x, a, s, end, (~dark).float(), outcomes, lights.float(), raw, changed
        if temporal:
            return (
                x,
                a,
                s,
                end,
                (~dark).float(),
                outcomes,
                lights.float(),
                (contact * gain[:, :, None]).sum(-1),
            )
        return x, a, s, end, (~dark).float(), outcomes, lights.float()
    return x, a, s, end, (~dark).float()


def train(seed):
    t.manual_seed(524000 + seed)
    m = Horizon(seed).cuda()
    opt = t.optim.Adam(m.parameters())
    p = paths().cuda()
    c = t.tensor(CENTRES, dtype=t.float32, device="cuda")
    for i in range(4000):
        x, a, s, end, light = sample(p, c)
        z = m.sense(x, a)
        states, _ = m.cell(m.trace(z, a, s, end - s, light))
        h = nn.functional.pad(states[:, :-1], (0, 0, 1, 0))
        y = m.head(t.cat([h, z, s[..., None]], -1))
        target = whole(end) - whole(s)
        with t.no_grad():
            # All choices on the next observed retina. No hidden state from the environment.
            nxt = x[:, 1:].reshape(-1, 2, 32)
            zs = (
                (nxt @ m.focus.flatten(0, 1).T)
                .reshape(-1, 2, 33, 4)
                .transpose(1, 2)
                .flatten(2)
            )
            ctx = states[:, :-1].reshape(-1, 1, 16).expand(-1, 33, -1)
            store = end[:, :-1].reshape(-1, 1, 1).expand(-1, 33, -1)
            future = (
                m.head(t.cat([ctx, zs, store], -1))[..., 0]
                .amax(1)
                .reshape_as(target[:, :-1])
            )
        loss = (y[..., 0] - target).square().mean() + (
            y[:, :-1, 1] - target[:, :-1] - future
        ).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 500 == 0:
            print(seed, i, loss.item(), flush=True)
    t.save(m.cpu().state_dict(), f"runs/contact_horizon_{seed}.pt")


def evaluate(seed, live):
    m = Horizon(seed)
    m.load_state_dict(t.load(f"runs/contact_horizon_{seed}.pt", weights_only=True))
    root = Path("results/contact_horizon")
    root.mkdir(exist_ok=True)
    results = {}
    for mode in ("two", "near"):
        m.near = mode == "near"
        results[mode] = {}
        for r in REGIMES:
            row = pool(
                [
                    life(
                        m,
                        720000 + i,
                        r,
                        live=live and mode == "two" and i == 0 and r == "volatile",
                    )
                    for i in range(32)
                ]
            )
            results[mode][r] = row
            print(
                seed,
                mode,
                r,
                [
                    row[k]
                    for k in (
                        "died",
                        "good",
                        "bad",
                        "checks",
                        "after_check_good",
                        "after_check",
                    )
                ],
                flush=True,
            )
    (root / f"{seed}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    seed = int(sys.argv[1])
    if "--eval" not in sys.argv:
        train(seed)
    evaluate(seed, "--live" in sys.argv)

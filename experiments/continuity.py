"""Repeated reaches. Only the physical arm is recentered between targets."""

import json
import sys
import numpy as np
import torch as t
from torch import nn
from .polarity import (
    NextMotion,
    experience,
    world,
    load,
    make_head,
    dynamics,
    LIVE,
    scene,
    P,
    F,
    hit,
)


def grid():
    return [dynamics(world(b), np.eye(3)[:, :2], np.eye(3)[:, 2]) for b in range(2)]


def check():
    for b, q in enumerate(grid()):
        g = np.linspace(-1, 1, 1025)
        end = np.stack(np.meshgrid(P, P, F, indexing="ij"), -1) @ q[:, -1]
        y = hit(
            g[:, None, None, None, None], np.array([-1, 1])[:, None, None, None] * end
        )
        best = y.any((3, 4)).mean(1)
        best[:, 4] = y[:, :, 4].any(-1).mean(1).max(1)
        print(
            b,
            "known/unknown far",
            y.any((2, 3, 4)).mean(),
            best[np.abs(g) > 0.55].max(1).mean(),
        )


class Stream(nn.Module):
    def __init__(
        self, cross=False, conditioned=False, predict=False, aware=False, blend=False
    ):
        super().__init__()
        self.aware = aware
        self.cross = cross
        self.cell = nn.GRU(5 if cross else 2, 16, batch_first=True, bias=False)
        if predict:
            self.forecast = nn.Linear(16, 1, bias=False)
        self.conditioned = conditioned
        if conditioned:
            self.features = nn.Sequential(
                nn.Linear(65 + int(aware), 64),
                nn.Tanh(),
                nn.Linear(64, 32),
                nn.Tanh(),
                nn.Linear(32, 1),
            )
            if blend:
                self.gate = nn.Linear(16, 16, bias=False)
            return
        self.features = nn.Sequential(nn.Linear(33, 32), nn.Tanh(), nn.Linear(32, 16))

    def forward(self, h, a, state, original=None):
        if self.conditioned:
            z = state[:, None].expand(-1, a.shape[1], -1)
            pair = t.cat([z, a[:, :, None] * z], -1)
            base = t.cat([h[:, None].expand(-1, a.shape[1], -1), a[:, :, None]], -1)
            if self.aware:
                base = t.cat([base, original[:, :, None]], -1)
            actual = self.features(t.cat([base, pair], -1))
            if hasattr(self, "gate"):
                strength = self.gate(state).square().sum(1, keepdim=True)
                return (actual.squeeze(-1) - original) * (strength / (1 + strength))
            blank = self.features(t.cat([base, t.zeros_like(pair)], -1))
            return (actual - blank).squeeze(-1)
        k = self.features(
            t.cat([h[:, None].expand(-1, a.shape[1], -1), a[:, :, None]], 2)
        )
        return (k * state[:, None]).sum(-1)


def restore(seed, order):
    n = load(seed, order)
    head = make_head()
    head.motion = NextMotion()
    w, head.motion.fast, head.motion.gram = t.load(
        LIVE.parent / f"span_{seed}_{order}.pt", weights_only=True
    )
    head.load_state_dict(w)
    return n, head.requires_grad_(False)


@t.no_grad()
def reach(n, head, stream, state, g, s, q, random=None, observation=None):
    initial = scene(g) if observation is None else observation
    h = n.core(initial[:, :1])[1][0]
    if random is None:
        a = t.tensor(P).float().expand(len(g), -1)
        inp = t.cat([h[:, None].expand(-1, len(P), -1), a[:, :, None]], 2)
        original = head(inp).squeeze(-1)
        scores = original + stream(h, a, state, original)
        u = P[scores.argmax(1).numpy()]
    else:
        u = random
    ok, c, _, _, _ = experience(n, head, g, s, q, "first", u[:, None], observation=initial)
    path = (c @ q[:, [2, 5, 13]]) * s[:, None]
    inputs = t.tensor(np.stack([c, np.diff(path, axis=1, prepend=0)], 2)).float()
    return ok, c, h, inputs


def advance(stream, state, inputs):
    if stream.cross:
        u = inputs[:, :, 0]
        z = inputs[:, :, 1]
        energy = u.square().sum(1, keepdim=True)
        products = (
            u[:, :, None]
            * z[:, None, :]
            / energy.masked_fill(energy == 0, 1)[:, :, None]
        )
        inputs = t.cat([inputs, products], -1)
    return stream.cell(inputs, state[None])[1][0]


@t.no_grad()
def evaluate(n, head, stream, b, q):
    rng = np.random.default_rng(151000 + b)
    g0, g = [np.tile(rng.uniform(-1, 1, 512), 2) for _ in range(2)]
    s = np.repeat([-1, 1], 512)
    zero = t.zeros(len(g), 16)
    _, _, _, inputs = reach(n, head, stream, zero, g0, s, q)
    state = advance(stream, zero, inputs)
    r = {}
    for mode, z in [("own", state), ("erase", zero), ("opposite", state.roll(512, 0))]:
        ok, c, _, _ = reach(n, head, stream, z, g, s, q)
        if mode == "erase":
            old, commands, *_ = experience(n, head, g, s, q, "own")
            assert np.array_equal(commands, c)
        far = np.abs(g) > 0.55
        r[mode] = dict(
            full=ok.mean(),
            pos=ok[s > 0].mean(),
            far=ok[far].mean(),
            neg_far=ok[far & (s < 0)].mean(),
            pos_far=ok[far & (s > 0)].mean(),
            near=ok[~far].mean(),
            near_neg=ok[(s < 0) & ~far].mean(),
            near_pos=ok[(s > 0) & ~far].mean(),
        )
    return r


VARIANTS = ("stream", "linked", "cross", "cond", "predict", "aware", "blend")


def build(prefix):
    index = VARIANTS.index("aware" if prefix == "own" else prefix)
    return Stream(*(index >= i for i in range(2, len(VARIANTS))))


def train(seed, order, prefix):
    n, head = restore(seed, order)
    t.manual_seed(seed)
    stream = build(prefix)
    linked = prefix != "stream"
    predict = hasattr(stream, "forecast")
    opt = t.optim.Adam(stream.parameters())
    rng = np.random.default_rng(152000 + seed)
    qs = grid()
    zero = t.zeros(128, 16)
    flips = np.random.default_rng(162000 + seed)
    prior = zero
    for i in range(3000):
        if not linked or i % 8 == 0:
            b = rng.integers(2)
            q = qs[b]
            s = rng.choice([-1, 1], 128)
            prior = zero
        else:
            s = s * np.where(flips.random(128) < 1 / 16, -1, 1)
        g0, g = rng.uniform(-1, 1, (2, 128))
        _, _, _, inputs = reach(n, head, stream, prior, g0, s, q)
        state = advance(stream, prior, inputs)
        if linked:
            s = s * np.where(flips.random(128) < 1 / 16, -1, 1)
        draw = rng.choice(P, 128)
        ok, c, h, observed = reach(
            n, head, stream, state, g, s, q, None if prefix == "own" else draw
        )
        a = t.tensor(c[:, :1]).float()
        original = head(t.cat([h, a], 1))
        y = original + stream(h, a, state, original)
        loss = (y[:, 0] - t.tensor(ok).float()).square().mean()
        if predict:
            loss = (
                loss
                + (stream.forecast(state) * a - observed[:, 0, 1:2]).square().mean()
            )
        opt.zero_grad()
        loss.backward()
        if linked:
            with t.no_grad():
                prior = advance(stream, state, observed)
        opt.step()
        if seed == 1 and i % 75 == 0:
            _, cmd, _, _ = reach(n, head, stream, state, g, s, q)
            LIVE.write_text(
                json.dumps([float(s[0] * [5, 7.5][b]), g[0], cmd[0].tolist(), 0])
            )
    t.save(stream.state_dict(), LIVE.parent / f"{prefix}_{seed}_{order}.pt")
    print(
        json.dumps(
            dict(
                seed=seed,
                order=order,
                bodies=[evaluate(n, head, stream, b, q) for b, q in enumerate(qs)],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        check()
    else:
        if len(sys.argv) > 3:
            raise SystemExit("Use one variant name after the seed")
        for order in range(2):
            train(
                int(sys.argv[1]), order, sys.argv[2] if len(sys.argv) > 2 else "stream"
            )

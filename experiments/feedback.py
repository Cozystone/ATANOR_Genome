"""One additional feedback boundary, same reach time and action limits."""

import json
import sys
import numpy as np
import torch as t
from torch import nn
import mujoco as mj
from mujoco import rollout
from .continuity import restore, build, scene, world, LIVE, P, F, hit, reach, grid
from .polarity import pick, NextMotion

LENGTHS = [1, 2, 3, 8]


def impulses(b):
    m = world(b)
    u = np.repeat(np.eye(4), LENGTHS, axis=1)
    path, _ = rollout.rollout(m, mj.MjData(m), np.zeros((4, 3)), u[..., None])
    return path[:, :, 1]


def check():
    g = np.linspace(-1, 1, 1025)
    for b in range(2):
        q = impulses(b)
        end = np.stack(np.meshgrid(P, P, P, F, indexing="ij"), -1) @ q[:, -1]
        both = []
        for s in [-1, 1]:
            y = hit(g[:, None, None, None, None], s * end)
            both.append(y.any((3, 4)))
        blind = np.mean(both, 0).max((1, 2))
        informed = np.mean(np.array(both).max(-1), 0)
        informed[:, 4] = np.mean(both, 0)[:, 4].max(1)
        far = abs(g) > 0.55
        print(
            b,
            "far adaptive, blind to first feedback, zero, small fixed",
            informed[far].max(1).mean(),
            blind[far].mean(),
            informed[far, 4].mean(),
            informed[far, 5].mean(),
            q[:, 0],
        )


class Forecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(54, 64), nn.Tanh(), nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 1)
        )

    def forward(self, h, state, u, z, a, first=False):
        e = u.square()
        k = u * z / e.masked_fill(e == 0, 1)
        obs = t.cat((h, state, u, z, k), 1)
        return self.net(
            t.cat(
                [
                    obs[:, None].expand(-1, a.size(1), -1),
                    a[:, :, None],
                    (a * k)[:, :, None],
                    (a * u)[:, :, None],
                ],
                2,
            )
        ).squeeze(2)


class Physical(nn.Module):
    def __init__(self, trace=False, raw=False):
        super().__init__()
        self.trace, self.raw = trace, raw
        self.early = nn.Sequential(nn.Linear(48, 32), nn.Tanh(), nn.Linear(32, len(P)))
        self.contact = nn.Sequential(
            nn.Linear(33 + int(trace), 64),
            nn.Tanh(),
            nn.Linear(64, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )
        self.motor = NextMotion()

    def effects(self, u, z, a):
        # Reuse the learned response family with an executed pulse as context.

        e = u.square()
        k = u * z / e.masked_fill(e == 0, 1)
        keys = t.stack([z.expand_as(a), a * k], -1)
        return keys @ self.motor.fast.float(), keys

    def forward(self, h, state, u, z, a, first=False):
        if first:
            idx = (a[:, :, None] - t.tensor(P).float()).abs().argmin(2)
            return self.early(t.cat([h, state], 1)).gather(1, idx)
        delta, _ = self.effects(u, z, a)
        features = [
            h[:, None].expand(-1, a.size(1), -1),
            (a if self.raw else delta)[:, :, None],
        ]
        if self.trace:
            features.append((u if self.raw else z).expand_as(a)[:, :, None])
        return self.contact(t.cat(features, 2)).squeeze(-1)


def restore_all(seed, order):
    n, head = restore(seed, order)
    st = build("aware")
    st.load_state_dict(
        t.load(LIVE.parent / f"aware_{seed}_{order}.pt", weights_only=True)
    )
    return n, head, st.requires_grad_(False)


@t.no_grad()
def step(models, net, g, s, q, state, mode="own", rand=None):
    n, head, _ = models
    x = scene(g)
    h = n.core(x[:, :1])[1][0]
    a = t.tensor(P).float().expand(len(g), -1)
    null = t.zeros(len(g), 1)
    u = (
        P[net(h, state, null, null, a, first=True).argmax(1).numpy()]
        if rand is None
        else rand[:, 0]
    )
    if mode in ("small", "still"):
        u = np.full_like(g, P[5] if mode == "small" else 0.0)
    ut = t.tensor(u).float()[:, None]
    z = t.tensor(s * u * q[0, 0]).float()[:, None]
    if mode == "omit":
        z.zero_()
    if mode == "invert":
        z = -z
    v = rand[:, 1] if mode == "random" else P[net(h, state, ut, z, a).argmax(1).numpy()]
    x[:, 1, 17] = t.tensor((u + 2 * v) / 3)
    x[:, 1, 18] = t.tensor(s * (u * q[0, 2] + v * q[1, 2]))
    w = pick(head, n.core(x[:, :2])[1][0], x)
    x[:, 2, 17] = t.tensor(w)
    x[:, 2, 18] = t.tensor(s * (np.stack([u, v, w], 1) @ (q[:3, 5] - q[:3, 2])))
    f = F[n(x, t.tensor(F).float().expand(len(g), -1))[0].argmax(1).numpy()]
    c = np.stack([u, v, w, f], 1)
    return hit(g, s * (c @ q[:, -1])), c, h, ut, z


@t.no_grad()
def previous(models, g, s, q):
    n, head, st = models
    empty = t.zeros(len(g), 16)
    inputs = reach(n, head, st, empty, g, s, q)[3]
    return advance(st, empty, inputs)


@t.no_grad()
def evaluate(models, net, b, q, old, offset=251000):
    rng = np.random.default_rng(offset + b)
    prior, g = [np.tile(rng.uniform(-1, 1, 512), 4) for _ in range(2)]
    past = np.tile(np.repeat([-1, 1], 512), 2)
    s = past.copy()
    s[1024:] *= -1
    state = previous(models, prior, past, old)
    r = {}
    for mode in ["own", "omit", "still", "small", "invert", "old"]:
        if mode == "old":
            ok, c, *_ = reach(*models, state, g, s, old)
        else:
            ok, c, *_ = step(models, net, g, s, q, state, mode)
        assert np.array_equal(c[:1024, 0], c[1024:, 0])
        if mode == "omit":
            assert np.array_equal(c[:1024, 1], c[1024:, 1])
        far = abs(g) > 0.55
        stable = past == s
        r[mode] = dict(
            full=ok.mean(),
            far=ok[far].mean(),
            stable=ok[stable].mean(),
            surprise=ok[~stable].mean(),
            surprise_far=ok[~stable & far].mean(),
            first_abs=abs(c[:, 0]).mean(),
        )
    return r


def train(seed, order, control=False, physical=False, trace=False, persistent=False):
    models = restore_all(seed, order)
    t.manual_seed(seed)
    net = Physical(trace, control) if physical else Forecast()
    opt = t.optim.Adam(net.parameters())
    qs = [impulses(i) for i in range(2)]
    old = grid()
    rng = np.random.default_rng(261000 + seed)
    switches = np.random.default_rng(271000 + seed)
    for i in range(3000):
        b = rng.integers(2)
        prev, g = rng.uniform(-1, 1, (2, 128))
        past, s = rng.choice([-1, 1], (2, 128))
        if persistent:
            s = past * np.where(switches.random(128) < 1 / 16, -1, 1)
        state = previous(models, prev, past, old[b])
        j = 1 - i % 2
        rand = rng.choice(P, (128, 2))
        mode = "random" if j else ("omit" if control else "own")
        ok, c, h, u, z = step(models, net, g, s, qs[b], state, mode, rand)
        y = net(
            h,
            state,
            u * j,
            z * j * (not control),
            t.tensor(c[:, j : j + 1]).float(),
            first=not j,
        )[:, 0]
        loss = (y - t.tensor(ok).float()).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if physical:
            delta, k = net.effects(u, z * (not control), t.tensor(c[:, 1:2]).float())
            felt = t.tensor(s * (c[:, :2] @ qs[b][:2, 2])).float()
            net.motor.adapt(k, felt - delta[:, 0])
        if i % 64 == 0 and seed == 1:
            cmd = step(models, net, g, s, qs[b], state, "omit" if control else "own")[1]
            LIVE.write_text(
                json.dumps([float(s[0] * [5, 7.5][b]), g[0], cmd[0].tolist(), 0])
            )
    prefix = "masked" if control else "feedback"
    if physical:
        prefix = "physical_" + prefix
    if trace:
        prefix = "trace_" + prefix
    if persistent:
        prefix = "persistent_" + prefix
    t.save(
        (
            (net.state_dict(), net.motor.fast, net.motor.gram)
            if physical
            else net.state_dict()
        ),
        LIVE.parent / f"{prefix}_{seed}_{order}.pt",
    )
    print(
        json.dumps(
            dict(
                seed=seed,
                order=order,
                bodies=[evaluate(models, net, b, qs[b], old[b]) for b in range(2)],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        check()
    else:
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("seed", type=int)
        for key in ("physical", "trace", "masked", "persistent"):
            parser.add_argument("--" + key, action="store_true")
        args = parser.parse_args()
        if args.trace and not args.physical:
            parser.error("--trace requires --physical")
        if args.masked and not args.trace:
            parser.error("matched control requires --trace")
        for order in range(2):
            train(
                args.seed,
                order,
                args.masked,
                args.physical,
                args.trace,
                args.persistent,
            )

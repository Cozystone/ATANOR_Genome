"""Hidden polarity, paired signs. No indication of polarity before the first motion."""

import numpy as np
from weave.plastic import Plastic
import torch as t
import json, sys
from .free_reach import (
    P,
    F,
    world,
    dynamics,
    hit,
    scene,
    load,
    make_head,
    LIVE,
)


def check():
    for b in range(2):
        q = dynamics(world(b), np.eye(3)[:, :2], np.eye(3)[:, 2])[:, -1]
        g = np.linspace(-0.55, 0.55, 257)
        end = np.stack(np.meshgrid(P, P, F, indexing="ij"), -1) @ q
        y = hit(
            g[:, None, None, None, None], np.array([-1, 1])[:, None, None, None] * end
        )
        aware = y.any((3, 4)).mean(1)
        aware[:, 4] = 0
        print(
            b,
            "nonzero probe ceiling, no feedback, zero first with last informed",
            aware.max(1).mean(),
            y.mean(1).max((1, 2, 3)).mean(),
            y[:, :, 4].any(-1).mean(1).max(1).mean(),
        )


class NextMotion:
    mode = "full"
    adapt = Plastic.adapt

    def __init__(self):
        self.gram = t.eye(2, dtype=t.double)
        self.fast = t.zeros(2, dtype=t.double)

    def __call__(self, x, a):
        u = x[:, 1, 17:18]
        z = x[:, 1, 18:19]
        energy = u.square()
        features = t.stack(
            [z.expand_as(a), a * u * z / energy.masked_fill(energy == 0, 1)], -1
        )
        return features @ self.fast.float(), features


def pick(head, h, x=None):
    actions = t.tensor(P).float()[None, :].expand(len(h), -1)
    if x is not None and hasattr(head, "motion"):
        actions, _ = head.motion(x, actions)
    return P[
        head(
            t.cat(
                (
                    h[:, None].expand(-1, len(P), -1),
                    actions[:, :, None],
                ),
                2,
            )
        )
        .squeeze(-1)
        .argmax(1)
        .numpy()
    ]


@t.no_grad()
def experience(n, head, g, sign, q, mode, rand=None, observation=None):
    x = scene(g) if observation is None else observation.clone()
    h0 = n.core(x[:, :1])[1][0]
    u = pick(head, h0) if rand is None else rand[:, 0]
    if mode == "zero":
        u = np.zeros_like(u)
    x[:, 1, 17] = t.tensor(u)
    x[:, 1, 18] = t.tensor(q[0, 2] * u * sign)
    if mode == "omit":
        x[:, 1, 18] = 0
    h1 = n.core(x[:, :2])[1][0]
    v = rand[:, 1] if mode == "random" else pick(head, h1, x)
    x[:, 1, 18] = t.tensor(q[0, 2] * u * sign)
    x[:, 2, 17] = t.tensor(v)
    x[:, 2, 18] = t.tensor(((q[0, 5] - q[0, 2]) * u + q[1, 5] * v) * sign)
    a = F[n(x, t.tensor(F).float().expand(len(g), -1))[0].argmax(1).numpy()]
    commands = np.stack([u, v, a], 1)
    ok = hit(g, sign * (commands @ q[:, -1]))
    return ok, commands, h0, h1, x


def evaluate(n, head, qs):
    scores = []
    for b, q in enumerate(qs):
        g = np.tile(np.random.default_rng(81800 + b).uniform(-0.55, 0.55, 256), 2)
        sign = np.repeat([-1, 1], 256)
        r = {}
        for mode in ["own", "zero", "omit"]:
            ok, c, _, _, _ = experience(n, head, g, sign, q, mode)
            assert np.array_equal(c[:256, 0], c[256:, 0])
            r[mode] = ok.mean()
            if mode == "own":
                r.update(
                    neg=ok[:256].mean(),
                    pos=ok[256:].mean(),
                    nonzero=(c[:, 0] != 0).mean(),
                )
        full_g = np.random.default_rng(62800 + b).uniform(-1, 1, 256)
        r["original"] = experience(n, head, full_g, np.ones(256), q, "own")[0].mean()
        scores.append(r)
    return scores


def run(seed, order):
    n = load(seed, order)
    head = make_head()
    head.load_state_dict(
        t.load(LIVE.parent / f"free_{seed}_{order}.pt", weights_only=True)
    )
    qs = [dynamics(world(b), np.eye(3)[:, :2], np.eye(3)[:, 2]) for b in range(2)]
    before = evaluate(n, head, qs)
    if "--motion" in sys.argv:
        head.motion = NextMotion()
    opt = t.optim.Adam(head.parameters())
    rng = np.random.default_rng(85000 + seed)
    fresh = np.random.default_rng(99500 + seed)
    for i in range(3000):
        b = rng.integers(2)
        g = rng.uniform(-0.55, 0.55, 128)
        sign = rng.choice([-1, 1], 128)
        if "--span" in sys.argv:
            mask = fresh.random(128) < 0.5
            g[mask] = fresh.uniform(-1, 1, mask.sum())
            sign[mask] = 1
        j = (1 - i % 2) if "--interleave" in sys.argv else int(i < 1500)
        ok, c, h0, h1, x = experience(
            n, head, g, sign, qs[b], "random" if j else "first", rng.choice(P, (128, 2))
        )
        action = t.tensor(c[:, j : j + 1]).float()
        if hasattr(head, "motion"):
            forecast, k = head.motion(x, t.tensor(c[:, 1:2]).float())
            if j:
                action = forecast
            head.motion.adapt(k, x[:, 2, 18] - forecast[:, 0])
        y = head(t.cat([h1 if j else h0, action], 1)).flatten()
        opt.zero_grad()
        (y - t.tensor(ok).float()).square().mean().backward()
        opt.step()
        if seed == 1 and i % 80 == 0:
            _, cmd, _, _, _ = experience(n, head, g, sign, qs[b], "own")
            LIVE.write_text(
                json.dumps([float(sign[0] * [5, 7.5][b]), g[0], cmd[0].tolist(), 0])
            )
    if "--span" in sys.argv:
        t.save(
            (head.state_dict(), head.motion.fast, head.motion.gram),
            LIVE.parent / f"span_{seed}_{order}.pt",
        )
    print(
        json.dumps(
            dict(seed=seed, order=order, before=before, after=evaluate(n, head, qs))
        ),
        flush=True,
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        check()
    else:
        for order in range(2):
            run(int(sys.argv[1]), order)

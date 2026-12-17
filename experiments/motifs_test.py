"""Held-out primitive cycles. No controller input receives period, phase or sign."""

import itertools
import json, sys
import numpy as np
import torch as t
from .temporal import Motor, encode, restore_all, LIVE, grid, reach, scene


class Feedback:
    """Batched rank-one equivalent of per-example WEAVE Gram adaptation."""

    def __init__(self, count):
        self.inverse = t.eye(16).double().repeat(count, 1, 1)
        self.weights = t.zeros(count, 16, dtype=t.double)

    def read(self, state):
        return (self.weights * state).sum(1, keepdim=True).float()

    def update(self, state, k, event, unit=False):
        u, z = event.double().split(1, dim=1)
        if unit:
            norm = u.abs().masked_fill(u == 0, 1)
            u, z = u / norm, z / norm
        key = u * state
        v = t.bmm(self.inverse, key.unsqueeze(2)).squeeze(2)
        change = v / (1 + (v * key).sum(1, keepdim=True))
        self.weights += change * (z - u * k)
        self.inverse -= change[:, :, None] * v[:, None, :]


class Moments:
    def __init__(self, count):
        self.energy = t.zeros(count, 1, dtype=t.double)
        self.response = t.zeros_like(self.energy)

    def update(self, event):
        u, z = event.double().split(1, 1)
        self.energy.add_(u.square())
        self.response.add_(z.square())

    def modal(self, k):
        rms = (
            (self.response / self.energy.masked_fill(self.energy == 0, 1))
            .sqrt()
            .float()
        )
        return t.where(self.energy > 0, k.sign() * rms, k)

    def choose(self, m, h, k):
        from .continuity import P

        rms = (
            (self.response / self.energy.masked_fill(self.energy == 0, 1))
            .sqrt()
            .float()
        )
        p = ((1 + k / rms.masked_fill(rms == 0, 1)) / 2).clamp(0, 1)
        actions = t.tensor(P).float().expand(len(h), -1)
        mix = p * m.score(h, rms, actions) + (1 - p) * m.score(h, -rms, actions)
        y = t.where(self.energy > 0, mix, m.score(h, k, actions))
        return P[y.argmax(1).numpy()]


def primitive(p):
    return np.array(
        [
            word
            for word in itertools.product([-1, 1], repeat=p)
            if all(word != word[:d] * (p // d) for d in range(1, p) if p % d == 0)
        ]
    )


@t.no_grad()
def test(seed, order, prefix, online=False):
    models = restore_all(seed, order)
    m = Motor()
    m.load_state_dict(
        t.load(LIVE.parent / f"{prefix}_{seed}_{order}.pt", weights_only=True)
    )
    for b, q in enumerate(grid()):
        rng = np.random.default_rng((491000 if "--fresh" in sys.argv else 461000) + b)
        patterns = np.vstack([np.tile(primitive(3), (9, 2)), primitive(6)])
        count = len(patterns)
        state = t.zeros(1, count, 16)
        moments = Moments(count)
        correction = Feedback(count)
        rows = []
        for j in range(32):
            g = rng.uniform(-1, 1, count)
            s = patterns[:, j % 6]
            k = m.effect(state[0])
            if online:
                k = k + correction.read(state[0])
            h = models[0].core(scene(g)[:, :1])[1][0]
            use = k
            if online == "modal":
                use = moments.modal(k)
            if online == "oracle":
                use = k.sign() * abs(q[0, 2])
            u = moments.choose(m, h, k) if online == "moments" else m.choose(h, use)
            ok, _, _, x = reach(*models, t.zeros(count, 16), g, s, q, u)
            moments.update(x[:, 0])
            if online:
                correction.update(
                    state[0],
                    k,
                    x[:, 0],
                    online in ("unit", "oracle", "moments", "modal"),
                )
            state = m.cell(encode(x)[:, None], state)[1]
            far = abs(g) > 0.55
            match = patterns[:, (j - np.arange(1, 7)) % 6] == s[:, None]
            rows.append(
                np.column_stack([ok, ok & far, far, k[:, 0].numpy() * s > 0, match])
                .reshape(2, -1, 10)
                .sum(1)
            )
        print(
            json.dumps(
                dict(seed=seed, order=order, body=b, counts=np.array(rows).tolist())
            ),
            flush=True,
        )


def report(path):
    r = list(map(json.loads, open(path)))
    assert sorted((x["seed"], x["order"], x["body"]) for x in r) == [
        (s, j, b) for s in range(1, 7) for j in range(2) for b in (0, 1)
    ]
    v = np.array([x["counts"] for x in r])[:, 16:].sum(1)
    scores = np.stack([v[:, :, 0] / 864, v[:, :, 1] / v[:, :, 2], v[:, :, 3] / 864], -1)
    for b in range(2):
        print(
            "body",
            b,
            "period 3 and 6, full/far/direction",
            np.round(scores[[x["body"] == b for x in r]].mean(0), 3),
        )
    print("constant lags 1..6", np.round(v[:, :, 4:].mean(0) / 864, 3))
    good = (scores >= [0.85, 0.80, 0.90]).all((1, 2))
    print(
        "joint",
        [
            s
            for s in range(1, 7)
            if all(good[i] for i, x in enumerate(r) if x["seed"] == s)
        ],
    )


if __name__ == "__main__":
    if sys.argv[1].endswith(".jsonl"):
        report(sys.argv[1])
    else:
        for seed in range(1, 7):
            for order in (0, 1):
                test(
                    seed,
                    order,
                    sys.argv[1],
                    (
                        "modal"
                        if "--modal" in sys.argv
                        else (
                            "moments"
                            if "--moments" in sys.argv
                            else (
                                "oracle"
                                if "--oracle" in sys.argv
                                else (
                                    "unit"
                                    if "--unit" in sys.argv
                                    else "--online" in sys.argv
                                )
                            )
                        )
                    ),
                )

"""Continue physical response prediction on unlabelled sequences."""

import sys, json
import numpy as np
import torch as t
from .temporal import Motor, encode, restore_all, LIVE, grid, reach, evaluate, scene


def train(seed, order):
    n, head, st = models = restore_all(seed, order)
    m = Motor()
    m.load_state_dict(
        t.load(LIVE.parent / f"temporal_{seed}_{order}.pt", weights_only=True)
    )
    m.contact.requires_grad_(False)
    opt = t.optim.Adam(m.parameters())
    qs = grid()
    rng = np.random.default_rng(451000 + seed)
    for i in range(3000):
        b = rng.integers(2)
        q = qs[b]
        g = rng.uniform(-1, 1, 256)
        length = rng.choice([1, 2, 4, 5], 16)
        motifs = rng.choice([-1, 1], (16, 5))
        s = motifs[
            np.arange(16)[:, None], np.arange(16)[None, :] % length[:, None]
        ].ravel()
        _, _, h, x = reach(*models, t.zeros(256, 16), g, s, q)
        obs = x.reshape(16, 16, 3, 2)
        pred = m.effect(m.cell(encode(obs[:, :-1]))[0]).squeeze(-1)
        loss = (pred * obs[:, 1:, 0, 0] - obs[:, 1:, 0, 1]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if seed == 1 and i % 60 == 0:
            with t.no_grad():
                u = m.choose(h[15:16], pred[:1, -1:])
                _, c, *_ = reach(*models, t.zeros(1, 16), g[15:16], s[15:16], q, u)
                LIVE.write_text(
                    json.dumps([float(s[15] * [5, 7.5][b]), g[15], c[0].tolist(), 0])
                )
    t.save(m.state_dict(), LIVE.parent / f"motifs_{seed}_{order}.pt")
    print(
        json.dumps(
            dict(
                seed=seed,
                order=order,
                bodies=[evaluate(models, m, b, q) for b, q in enumerate(qs)],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    for order in (0, 1):
        train(int(sys.argv[1]), order)

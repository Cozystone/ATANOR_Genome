"""Previously untouched seven-step challenge."""

import json, sys
import numpy as np
import torch as t
from .motifs_test import Feedback, Moments, primitive
from .temporal import Motor, restore_all, LIVE, grid, scene, reach, encode


@t.no_grad()
def run(seed, order, mode="seven"):
    models = restore_all(seed, order)
    net = Motor()
    net.load_state_dict(
        t.load(LIVE.parent / f"motifs_{seed}_{order}.pt", weights_only=True)
    )
    words = primitive(7)
    count = len(words)
    for b, q in enumerate(grid()):
        state = t.zeros(1, count, 16)
        corr = Feedback(count)
        moments = Moments(count)
        rng = np.random.default_rng(481000 + b)
        rows = []
        if mode != "seven":
            rng = np.random.default_rng(501000 + b)
            other = rng.permutation(np.tile(primitive(3), (21, 1)))

        for i in range(32 if mode == "seven" else 192):
            g = rng.uniform(-1, 1, count)
            s = words[:, i % 7]
            if mode in ("switch", "freeze", "erase") and 64 <= i < 128:
                s = other[:, i % 3]
            if mode == "erase" and i == 128:
                corr = Feedback(count)
            k = net.effect(state[0]) + corr.read(state[0])
            h = models[0].core(scene(g)[:, :1])[1][0]
            u = net.choose(h, moments.modal(k))
            ok, _, _, x = reach(*models, t.zeros(count, 16), g, s, q, u)
            if mode != "freeze":
                corr.update(state[0], k, x[:, 0], True)
            moments.update(x[:, 0])
            state = net.cell(encode(x)[:, None], state)[1]
            far = abs(g) > 0.55
            rows.append(
                [
                    int(ok.sum()),
                    int(ok[far].sum()),
                    int(far.sum()),
                    int((k[:, 0].numpy() * s > 0).sum()),
                ]
            )
        print(json.dumps(dict(seed=seed, order=order, body=b, counts=rows)), flush=True)


if __name__ == "__main__":
    for seed in range(1, 7):
        for order in range(2):
            run(seed, order, sys.argv[1] if len(sys.argv) > 1 else "seven")

"""Evaluation-only intervention. Never expose counterfactuals to training."""

import sys, json
import numpy as np
import torch as t
from .continuity import P, grid, restore, build, reach, advance, LIVE


@t.no_grad()
def inspect(seed, order, prefix):
    n, head = restore(seed, order)
    stream = build(prefix)
    stream.load_state_dict(
        t.load(LIVE.parent / f"{prefix}_{seed}_{order}.pt", weights_only=True)
    )
    for b, q in enumerate(grid()):
        rng = np.random.default_rng(151000 + b)
        g0, g = [np.tile(rng.uniform(-1, 1, 512), 2) for _ in range(2)]
        s = np.repeat([-1, 1], 512)
        zero = t.zeros(len(g), 16)
        *_, inputs = reach(n, head, stream, zero, g0, s, q)
        z = advance(stream, zero, inputs)
        ok, c, h, _ = reach(n, head, stream, z, g, s, q)
        table = np.stack(
            [reach(n, head, stream, z, g, s, q, np.full(len(g), p))[0] for p in P], 1
        )
        idx = np.argmin(abs(c[:, 0, None] - P), axis=1)
        assert np.array_equal(table[np.arange(len(g)), idx], ok)
        gain = stream.forecast(z).flatten().numpy()
        mask = (abs(g) > 0.55) & (s < 0)
        miss = mask & ~ok
        print(
            json.dumps(
                dict(
                    seed=seed,
                    order=order,
                    body=b,
                    n=int(mask.sum()),
                    miss=int(miss.sum()),
                    recoverable=int((miss & table.any(1)).sum()),
                    sign_ok=int((mask & (gain < 0)).sum()),
                    sign_ok_miss=int((miss & (gain < 0)).sum()),
                    wrong_way=int((miss & (c[:, 0] * g > 0)).sum()),
                    zero=int((miss & (c[:, 0] == 0)).sum()),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    for seed in range(1, 7):
        for order in range(2):
            inspect(seed, order, sys.argv[1])

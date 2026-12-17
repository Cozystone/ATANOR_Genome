import sys, json
import numpy as np
import torch as t
from .continuity import grid, restore, build, reach, advance, LIVE


@t.no_grad()
def test(seed, order, prefix):
    n, head = restore(seed, order)
    stream = build(prefix)
    stream.load_state_dict(
        t.load(LIVE.parent / f"{prefix}_{seed}_{order}.pt", weights_only=True)
    )
    for b, q in enumerate(grid()):
        rng = np.random.default_rng(161000 + b)
        state = t.zeros(1024, 16)
        sign = np.tile(np.repeat([-1, 1], 256), 2)
        trials = []
        for j in range(16):
            g = np.tile(rng.uniform(-1, 1, 256), 4)
            if j == 8:
                sign[512:] *= -1
            ok, c, _, x = reach(n, head, stream, state, g, sign, q)
            if j <= 8:
                assert np.array_equal(c[:512, 0], c[512:, 0])
            state = advance(stream, state, x)
            row = []
            for a in [slice(512), slice(512, None)]:
                far = np.abs(g[a]) > 0.55
                row.append([int(ok[a].sum()), int(ok[a][far].sum()), int(far.sum())])
            trials.append(row)
        print(
            json.dumps(dict(seed=seed, order=order, body=b, counts=trials)), flush=True
        )


if __name__ == "__main__":
    for seed in range(1, 7):
        for order in range(2):
            test(seed, order, sys.argv[1] if len(sys.argv) > 1 else "stream")

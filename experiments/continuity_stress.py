import json
import sys
import numpy as np
import torch as t
from .continuity import world, dynamics, restore, build, reach, advance, LIVE


@t.no_grad()
def stress(seed, order, prefix):
    n, head = restore(seed, order)
    stream = build(prefix)
    stream.load_state_dict(
        t.load(LIVE.parent / f"{prefix}_{seed}_{order}.pt", weights_only=True)
    )
    for gear in (5.0, 6.0, 7.5):
        m = world(0)
        m.actuator_gear[0, 0] = gear
        q = dynamics(m, np.eye(3)[:, :2], np.eye(3)[:, 2])
        rng = np.random.default_rng(181000 + int(gear * 10))
        state = t.zeros(512, 16)
        s = np.repeat([-1, 1], 256)
        totals = np.zeros((4, 2), int)
        flips = (4, 17, 28, 52)
        for j in range(64):
            g = np.tile(rng.uniform(-1, 1, 256), 2)
            if j in flips:
                s *= -1
            ok, c, h, x = reach(n, head, stream, state, g, s, q)
            state = advance(stream, state, x)
            idx = 0 if j == 0 else 1 if j in flips else 2 if j - 1 in flips else 3
            mask = np.abs(g) > 0.55
            totals[idx] += [ok[mask].sum(), mask.sum()]
        print(
            json.dumps(dict(seed=seed, order=order, gear=gear, counts=totals.tolist())),
            flush=True,
        )


if __name__ == "__main__":
    for seed in range(1, 7):
        for order in range(2):
            stress(seed, order, sys.argv[1])

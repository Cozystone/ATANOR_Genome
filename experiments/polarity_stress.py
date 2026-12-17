"""Counterbalanced distance stress. Upper bound respects first-action uncertainty."""

import json
from .polarity import (
    world,
    dynamics,
    experience,
    NextMotion,
    load,
    make_head,
    LIVE,
    P,
    F,
    hit,
)
import numpy as np
import torch as t


def stress(seed, order, b):
    n = load(seed, order)
    head = make_head()
    head.motion = NextMotion()
    weights, head.motion.fast, head.motion.gram = t.load(
        LIVE.parent / f"span_{seed}_{order}.pt", weights_only=True
    )
    head.load_state_dict(weights)
    q = dynamics(world(b), np.eye(3)[:, :2], np.eye(3)[:, 2])
    goals = np.random.default_rng(101800 + b).uniform(-1, 1, 1024)
    g = np.tile(goals, 2)
    sign = np.repeat([-1, 1], len(goals))
    ok, c, *_ = experience(n, head, g, sign, q, "own")
    assert np.array_equal(*np.split(c[:, 0], 2))
    end = np.stack(np.meshgrid(P, P, F, indexing="ij"), -1) @ q[:, -1]
    possible = hit(g[:, None, None, None], sign[:, None, None, None] * end).reshape(
        2, -1, len(P), len(P), len(F)
    )
    best = possible.any(-1).any(-1).mean(0)
    best[:, 4] = possible[:, :, 4].any(-1).mean(0).max(-1)
    for label, mask in [("near", np.abs(goals) <= 0.55), ("far", np.abs(goals) > 0.55)]:
        neg, pos = ok.reshape(2, -1)[:, mask].mean(1)
        print(
            json.dumps(
                dict(
                    seed=seed,
                    order=order,
                    body=b,
                    region=label,
                    neg=neg,
                    pos=pos,
                    ceiling=best[mask].max(1).mean(),
                )
            )
        )


if __name__ == "__main__":
    for s in range(1, 7):
        for o in range(2):
            for b in range(2):
                stress(s, o, b)

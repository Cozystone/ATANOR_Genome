"""Unseen load. Integrate each distinct command sequence with actual MuJoCo steps."""

import json, sys
import numpy as np
import mujoco as mj
from mujoco import rollout
import torch as t
from .free_reach import P, F, world, hit, trials, load, attempt, LIVE, make_head


def integrate(m, p, a):
    commands = np.column_stack([p, a])
    u, idx = np.unique(commands, axis=0, return_inverse=True)
    ctrl = np.repeat(u, [3, 3, 8], axis=1)
    path, _ = rollout.rollout(m, mj.MjData(m), np.zeros((len(u), 3)), ctrl[..., None])
    return path[idx.reshape(-1), :, 1]


def loaded(b, force):
    m = world(b)
    m.opt.gravity[0] = force
    return m


def check():
    commands = np.stack(np.meshgrid(P, P, F, indexing="ij"), -1).reshape(-1, 3)
    for b in range(2):
        g, _ = trials(256, 63800 + b)
        for force in (0, 5, 9.81):
            m = loaded(b, force)
            end = integrate(m, commands[:, :2], commands[:, 2])[:, -1]
            y = hit(g[:, None], end)
            print(b, force, y.any(1).mean(), y.mean(0).max(), end.max())


if __name__ == "__main__":
    if "--test" not in sys.argv:
        check()
    else:
        for seed in range(1, 7):
            for order in range(2):
                n = load(seed, order)
                head = make_head()
                head.load_state_dict(
                    t.load(LIVE.parent / f"free_{seed}_{order}.pt", weights_only=True)
                )
                for force in (0, 5, 9.81, -9.81):
                    scores = []
                    for b in range(2):
                        m = loaded(b, force)
                        scores.append(
                            {
                                mode: attempt(
                                    n,
                                    head,
                                    b,
                                    mode,
                                    (
                                        seed * 20 + order * 10 + b + int(abs(force))
                                        if mode == "own"
                                        else False
                                    ),
                                    m,
                                    integrate,
                                    64800,
                                )
                                for mode in [
                                    "own",
                                    "0",
                                    "1",
                                    "both",
                                    "blind",
                                    "shuffle",
                                ]
                            }
                        )
                    print(
                        json.dumps(
                            dict(seed=seed, order=order, force=force, scores=scores)
                        ),
                        flush=True,
                    )

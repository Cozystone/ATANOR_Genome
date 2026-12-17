"""Run the live-arm code on held-out counterbalanced scenes, without display."""

import json
import numpy as np
import mujoco as mj
import torch as t
from .live_arm import episode
from .continuity import restore, build, reach, world, grid, LIVE


@t.no_grad()
def audit(seed, order):
    n, head = restore(seed, order)
    stream = build("aware")
    stream.load_state_dict(
        t.load(LIVE.parent / f"aware_{seed}_{order}.pt", weights_only=True)
    )
    for body, q in enumerate(grid()):
        m = world(body)
        d = mj.MjData(m)
        rng = np.random.default_rng(241800 + body)
        targets = rng.uniform(0.55, 1, (24, 3)) * rng.choice([-1, 1], (24, 3))
        for gravity in (0, 5):
            m.opt.gravity[0] = gravity
            rows = []
            for group, goals in enumerate(targets):
                for sign in (-1, 1):
                    zero = t.zeros(1, 16)
                    state = zero
                    trials = []
                    for j, g in enumerate(goals):
                        s = sign if j == 0 else -sign
                        m.actuator_gear[0, 0] = [5.0, 7.5][body] * s
                        incoming = state
                        state, ok, events = episode(n, head, stream, state, m, d, g)
                        if gravity == 0:
                            fast, c, _, x = reach(
                                n,
                                head,
                                stream,
                                incoming,
                                np.array([g]),
                                np.array([s]),
                                q,
                            )
                            np.testing.assert_allclose(c[0], events[:, 0], atol=1e-7)
                            np.testing.assert_allclose(x[0].numpy(), events, atol=1e-6)
                            assert ok == fast[0]
                        trials.append([int(ok), events[0, 0]])
                    _, ok, events = episode(n, head, stream, zero, m, d, goals[-1])
                    trials.append([int(ok), events[0, 0]])
                    rows.append(trials)
                assert rows[-1][0][1] == rows[-2][0][1]
                assert rows[-1][3][1] == rows[-2][3][1]
            print(
                json.dumps(
                    dict(
                        seed=seed, order=order, body=body, gravity=gravity, trials=rows
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    for seed in range(1, 7):
        for order in range(2):
            audit(seed, order)

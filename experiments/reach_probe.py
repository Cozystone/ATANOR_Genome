"""Test amplitude transfer without writes or reusing training starts."""

import json
import sys
import numpy as np
import torch as t
from .reach import Reach, Motion
from .reach_world import LIVE, ACTIONS, world, trials, dynamics, hit


@t.no_grad()
def probe(seed, first, dev):
    net = Reach(False)
    net.motion = Motion(dev in ("unit", "mixed"))
    net.load_state_dict(
        t.load(LIVE.parent / f"reach_{seed}_{dev}_{first}_1.pt", weights_only=True)
    )
    m = world(first)
    for amp in [
        0.30,
        0.45,
        0.60,
        0.35,
        0.55,
        [0.30, 0.60],
        [0.60, 0.30],
        [0.4, 0.5],
        [0.5, 0.4],
    ]:
        g, p = trials(
            256,
            (
                39100
                if amp in [0.30, 0.45, 0.60]
                else 59100 if amp in ([0.4, 0.5], [0.5, 0.4]) else 49100
            )
            + first,
        )
        pulses = np.sign(p) * amp
        path = dynamics(m, pulses, np.zeros(len(g)))
        x = np.zeros((len(g), 3, 19), dtype="f")
        x[:, 0, :17] = np.exp(-32 * (g[:, None] - np.linspace(-1, 1, 17)) ** 2)
        x[:, 1:, 17] = pulses
        x[:, 1:, 18] = np.diff(path[:, [2, 5]], axis=1, prepend=0)
        a = t.tensor(ACTIONS).float().expand(len(g), -1)
        values = net(t.from_numpy(x), a)[0]
        final = np.stack(
            [dynamics(m, pulses, np.full(len(g), v))[:, -1] for v in ACTIONS], 1
        )
        ok = hit(g[:, None], final)
        selected = ok[np.arange(len(g)), values.argmax(1).numpy()]
        print(
            json.dumps(
                dict(
                    dev=dev,
                    seed=seed,
                    first=first,
                    amp=amp,
                    oracle=ok.any(1).mean(),
                    success=selected.mean(),
                )
            )
        )


if __name__ == "__main__":
    for s in range(1, 7):
        for order in range(2):
            probe(s, order, sys.argv[1] if len(sys.argv) > 1 else "motion")

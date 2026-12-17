"""How much can knowing the regime buy? Exhaustive evaluation only."""

import numpy as np
import torch as t
from .feedback import P, restore_all, impulses, step
from .feedback_audit import load_net

from .continuity import grid
from .polarity import experience


def table(models, net, b, g, early=True):
    angles = np.tile(g, 2)
    s = np.repeat([-1, 1], len(g))
    y = []
    for a in P:
        if not early:
            ok, *_ = experience(
                *models[:2], angles, s, grid()[b], "first", np.full((len(s), 1), a)
            )
        else:
            ok, *_ = step(
                models,
                net,
                angles,
                s,
                impulses(b),
                t.zeros(len(s), 16),
                rand=np.full((len(s), 1), a),
            )
        y.append(ok.reshape(2, -1))
    return np.stack(y, axis=-1).astype(float)


if __name__ == "__main__":
    for early in (True, False):
        for b in (0, 1):
            y = table(
                restore_all(1, 0),
                load_net(1, 0, "trace_physical_feedback"),
                b,
                np.linspace(-1, 1, 257),
                early,
            )
            for j in (0, 0.5, 1):
                z = np.stack([y, (1 - j) * y + j * y[::-1]])
                print(
                    early,
                    b,
                    j,
                    z.max(-1).mean(),
                    z.mean(0).max(-1).mean(),
                    z.mean((0, 1, 2)).max(),
                )

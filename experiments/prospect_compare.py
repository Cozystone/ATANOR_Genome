"""Compare siblings cloned before any test experience."""

from pathlib import Path
import json, sys
import numpy as np
from .stream_live import load
from .stream_prospect import Prospect
from .contact_stream import run
from .contact_world.world import ContactWorld


def parent(seed, arm):
    path = f"runs/prospect_{seed}.npz"
    m = Prospect(load(path), arm)
    with np.load(path) as p:
        for k in ("s", "ss", "mass"):
            setattr(m, k, p[k])
    if arm == "convolved":
        m.error = np.ones(69)
        m.count = 1
    return m


def test(seed, arm, start, n):
    m = parent(seed, arm)
    w = ContactWorld()
    rows = []
    for i in range(n):
        ticks = run(
            w, start + i, m.decide, m.update if arm != "frozen" else lambda *args: None
        )
        fruit = [e["change"] for e in w._log if e["type"] == "fruit"]
        rows.append(
            [
                ticks,
                sum(x > 0 for x in fruit),
                sum(x < 0 for x in fruit),
                sum(e["type"] == "bud" for e in w._log),
                int(w._h.dead),
            ]
        )
    path = Path("results/prospect") / f"pair_{arm}_{seed}_{start}.json"
    path.write_text(json.dumps(rows))
    print(arm, seed, np.sum(rows, 0), flush=True)


if __name__ == "__main__":
    test(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))

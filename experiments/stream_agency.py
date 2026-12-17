import sys, json
from pathlib import Path
import numpy as np
from .stream_live import load
from .contact_stream import run
from .contact_world.world import ContactWorld


def score(seed, mode):
    w = ContactWorld()
    m = load(f"runs/stream_continued_{seed}.npz")
    if mode == "slow":
        m.fast = None
    rows = []
    for i in range(32):
        decide = m.decide if mode != "random" else lambda x: m.rng.uniform(-1, 1)
        ticks = run(w, 9600000 + i, decide, m.update)
        fruit = [e["change"] for e in w._log if e["type"] == "fruit"]
        rows.append(
            [
                ticks,
                sum(x > 0 for x in fruit),
                sum(x < 0 for x in fruit),
                int(w._h.dead),
            ]
        )
    print(seed, mode, np.sum(rows, 0), flush=True)
    return rows


if __name__ == "__main__":
    i = int(sys.argv[1])
    Path(f"results/stream/agency_{i}.json").write_text(
        json.dumps({k: score(i, k) for k in ("online", "slow", "random")})
    )

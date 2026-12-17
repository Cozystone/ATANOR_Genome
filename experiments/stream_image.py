"""Can the same forecast control an image, without velocity goals?"""

import sys, json
from pathlib import Path
import numpy as np
from .contact_world.world import ContactWorld
from .contact_stream import observe
from .contact_learner import Learner


def test(seed, arm="linear", start=8800000):
    w = ContactWorld()
    m = Learner(seed, True, arm in ("quad", "mean", "joint", "metric", "continued"))
    p = (
        np.load(f"runs/stream_continued_{seed}.npz")
        if arm == "continued"
        else np.load(f"runs/stream_{arm}_{seed}_8600000.npz")
    )
    m.w = p["w"]
    if arm in ("quad", "mean", "joint", "metric", "continued"):
        m.quad = p["quad"]
    rng = np.random.default_rng(seed + 800)
    rows = []
    for i in range(128):
        w.reset(start + i)
        for u in rng.uniform(-1, 1, 16):
            s, b, done = w.step(u)
        x = observe(s, b)
        u = rng.uniform(-1, 1, 64)
        y = m.predict(x, u)[:, :64]
        a = u[np.argmin((y * y).mean(1))]
        row = []
        for v in [u[0], 0, a, -a]:
            s, b, done = w.fork().step(v)
            row.append(None if done else float(((s[:64] - x[:64]) ** 2).mean()))
        rows.append(row)
    print(seed, np.mean(rows, 0), flush=True)
    name = "image" if start == 8800000 else f"image_{start}_{arm}"
    Path(f"results/stream/{name}_{seed}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    (
        test(
            int(sys.argv[1]),
            sys.argv[2],
            int(sys.argv[3]) if len(sys.argv) > 3 else 8900000,
        )
        if len(sys.argv) > 2
        else test(int(sys.argv[1]))
    )

"""Read stored scores without loading checkpoints."""

import json
from pathlib import Path
import numpy as np


def data(name):
    return [
        json.loads(Path("results/stream", name.format(i) + ".json").read_text())
        for i in range(1, 7)
    ]


if __name__ == "__main__":
    d = [r[-1] for r in data("metric_{}_8600000")]
    a, b, c, e, f, g = np.array([r["errors"] for r in d]).T
    x, y = np.array([r["tracking"] for r in d]).T
    print(
        "body and image", sum((c < 0.5 * a) & (c < 0.5 * f) & (y < 0.5 * x) & (e < b))
    )
    for key in ("errors", "tracking", "n", "own", "random"):
        print(key, np.mean([r[key] for r in d], 0), np.sum([r[key] for r in d], 0))
    pre = None
    for k in ("metric", "continued"):
        image = np.mean(data("image_9300000_" + k + "_{}"), 1)
        r, z, m, w = image.T
        ok = (m < 0.8 * r) & (m < z) & (m < w)
        if pre is None:
            pre = m
        print(k, image.mean(0), sum(ok), sum(ok & (m <= 1.1 * pre)), m / pre)
    mixed = data("continued_{}")
    print(
        "tracking before and after",
        *[np.mean([r[t] for r in mixed], 0) for t in ("before", "after")],
    )
    d = data("integrated_{}")
    for k in d[0]:
        rows = [a for seed in d for a in seed[k]]
        print(k, "short", sum(len(a) < 120 for a in rows), "min", min(map(len, rows)))
        print(
            [
                round(float(np.mean([np.mean(a[i:j]) for a in rows if len(a) > i])), 7)
                for i, j in [
                    (0, 40),
                    (40, 41),
                    (41, 50),
                    (50, 80),
                    (80, 81),
                    (81, 90),
                    (90, 120),
                ]
            ]
        )

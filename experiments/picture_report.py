import numpy as np
import json, sys
from pathlib import Path


def report(path):
    results = {}
    for r in map(json.loads, Path(path).read_text().splitlines()):
        x = np.array(r["rows"])
        assert x.shape == (192, 12) and (x[:, 7:] <= x[:, :1]).all()

        def far(a, b):
            v = x[a:b].sum(0)
            return v[7:] / v[0]

        results[r["seed"], r["body"]] = np.r_[
            r["upper"][0] / r["upper"][1],
            far(0, 192),
            far(60, 64)[0],
            far(124, 128)[0],
            far(128, 129)[0],
            1 + x[:, 1].mean() / 128,
        ]
    assert len(results) == 4
    v = np.stack(list(results.values()))
    print(v.round(4))
    print(v.mean(0))
    _, s, p, one, two, shift, a, b, r, cost = v.mean(0)
    print(
        "motor", s >= 0.81 and r >= 0.85 and s >= shift + 0.2 and min(v[:, 1]) >= 0.75
    )
    print(
        "view",
        s >= p + 0.01
        and s >= two - 0.01
        and cost <= 1.75
        and r >= max(0.90, a - 0.05)
        and b >= 0.8,
    )


if __name__ == "__main__":
    report(sys.argv[1])

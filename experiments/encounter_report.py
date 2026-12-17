import json, sys
import numpy as np
from pathlib import Path


def report(path):
    cells = {}
    for row in map(json.loads, Path(path).read_text().splitlines()):
        k = row["seed"], row["order"], row["body"]
        x = np.array(row["rows"])
        assert k not in cells and x.shape == (192, 10)
        assert np.all(x[:, 6:] <= x[:, :1])

        def far(a=0, b=192):
            y = x[a:b].sum(0)
            return y[6:] / y[0]

        cells[k] = np.r_[
            far(),
            1 + x[:, 1].mean() / row["n"],
            far(60, 64)[0],
            far(124, 128)[0],
            far(128, 129)[0],
            far(128, 132)[0],
            far(188)[0],
        ]
    assert len(cells) == 8
    print(np.round(list(cells.values()), 4))
    m = np.mean(list(cells.values()), 0)
    print(m)
    s, p, one, two, cost, a, b, r = m[:8]
    print(
        "pass",
        s >= p + 0.01
        and s >= two - 0.01
        and cost <= 1.75
        and r >= max(0.9, a - 0.05)
        and b >= 0.8,
    )


if __name__ == "__main__":
    report(sys.argv[1])

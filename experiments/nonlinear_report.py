import numpy as np
import sys, json
from pathlib import Path


def report(path):
    data = list(map(json.loads, Path(path).read_text().splitlines()))
    assert len(data) == len({(r["seed"], r["body"]) for r in data}) == 4
    x = np.array([r["rows"] for r in data])
    assert x.shape == (4, 192, 2, 6)
    assert (x[:, :, :, 1:] <= x[:, :, :, :1]).all()
    assert (x[:, :64, :, 1:3] == x[:, :64, :, 4:6]).all()

    def far(start, end):
        counts = x[:, start:end].sum(1)
        return (counts[:, :, 1:] / counts[:, :, :1]).mean(0)

    for a, b in [(32, 64), (64, 72), (96, 128), (128, 136), (160, 192)]:
        print(a, b, far(a, b).round(4))
    old, net, oracle, _, _ = far(96, 128).T
    r = far(160, 192)
    fixed = far(0, 192)
    print(
        "pass",
        bool(
            np.all(
                (net >= 0.75)
                & (net >= old + 0.05)
                & (net >= oracle - 0.05)
                & (r[:, 1] >= r[:, 0] - 0.03)
                & (fixed[:, 4] >= fixed[:, 3] - 0.03)
            )
        ),
    )


if __name__ == "__main__":
    report(sys.argv[1])

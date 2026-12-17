from pathlib import Path
import json
import numpy as np


def report(path):
    rows = list(map(json.loads, Path(path).read_text().splitlines()))
    assert len(rows) == len({(r["seed"], r["body"]) for r in rows}) == 4
    assert all(np.isclose(r["time"], 134.4) for r in rows)
    x = np.array([r["rows"] for r in rows])
    assert x.shape == (4, 192, 2, 9)
    assert (x[:, :, :, 1:5] <= x[:, :, :, :1]).all()

    def far(a, b):
        total = x[:, a:b].sum(1)
        return (total[:, :, 1:5] / total[:, :, :1]).mean(0)

    for i, j in [(0, 192), (32, 64), (64, 72), (96, 128), (128, 136), (160, 192)]:
        print(i, j, far(i, j).round(4))
    mid = far(96, 128)
    ret = far(160, 192)
    allfar = far(0, 192)
    print("all starts", x[:, :, :, 5:].mean((0, 1, 2)) / 64)
    print(
        "gate",
        bool(
            np.all(
                (mid[:, 0] >= 0.75)
                & (mid[:, 0] >= mid[:, 1] - 0.03)
                & (ret[:, 0] >= ret[:, 1] - 0.03)
                & (allfar[:, 0] >= allfar[:, 3] + 0.20)
            )
        ),
    )


if __name__ == "__main__":
    for b in (17000, 18000):
        report(f"results/rotor/{b}.jsonl")

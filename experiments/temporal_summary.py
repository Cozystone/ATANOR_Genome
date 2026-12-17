"""Compute retention metrics from stored trial counts."""

import json
from pathlib import Path
import numpy as np


def read(name):
    rows = list(
        map(
            json.loads,
            (Path("results/temporal") / (name + ".jsonl")).read_text().splitlines(),
        )
    )
    assert [(x["seed"], x["order"], x["body"]) for x in rows] == [
        (s, o, b) for s in range(1, 7) for o in range(2) for b in range(2)
    ]
    return np.array([x["counts"] for x in rows])


def metrics(a):
    v = a.sum(1)
    n = a.shape[1] * 126
    return np.stack([v[:, 0] / n, v[:, 1] / v[:, 2], v[:, 3] / n], -1)


if __name__ == "__main__":
    v = metrics(read("seven")[:, 16:])
    print("seven by body", v.reshape(12, 2, 3).mean(0))
    print(
        "seven passes",
        np.where((v.reshape(6, 4, 3) >= [0.85, 0.8, 0.90]).all((1, 2)))[0] + 1,
    )
    reference = read("switch")
    for name in ["switch", "erase", "freeze", "stay"]:
        a = read(name)
        if name == "erase":
            np.testing.assert_array_equal(a[:, :128], reference[:, :128])
        print(name, "full, far, direction")
        for i, j in [
            (0, 16),
            (48, 64),
            (64, 80),
            (112, 128),
            (128, 129),
            (128, 144),
            (176, 192),
        ]:
            print(i + 1, j, metrics(a[:, i:j]).mean(0).round(3))

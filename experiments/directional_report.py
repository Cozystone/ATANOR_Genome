"""Matched asymmetric motor results. Columns are old and candidate for each condition."""

import json
from pathlib import Path
import numpy as np


def load(name):
    rows = [
        json.loads(line)
        for line in Path(f"results/trust/{name}.jsonl").read_text().splitlines()
    ]
    assert [(r["bank"], r["seed"], r["body"]) for r in rows] == [
        (23000, s, b) for s in (1, 2) for b in (0, 1)
    ]
    x = np.array([r["rows"] for r in rows])[:, :, 0]
    can = np.array([r["feasible"] for r in rows])
    assert (x[:, :, 1:] <= can).all() and (can <= x[:, :, :1]).all()
    return x, can


def late(x):
    z = x[:, 96:128].sum(1)
    return z[:, 1:] / z[:, :1]


if __name__ == "__main__":
    x, can = load("directional")
    y, _ = load("ordinary")
    z, _ = load("directional_shared")
    np.testing.assert_array_equal(x[:, :64], y[:, :64])
    np.testing.assert_array_equal(x[:, :, [0, 1, 3, 5]], z[:, :, [0, 1, 3, 5]])
    for a in (x, y, z, np.concatenate([x[:, :, :1], can], 2)):
        print(late(a)[:, 1].round(4), late(a).mean(0).round(4))
    score = late(x)[:, 1].mean()
    print("execution", score >= 0.75 and score >= late(y)[:, 1].mean() - 0.05)

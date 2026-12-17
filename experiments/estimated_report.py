"""Paired fresh-bank test for removal of simulator travel from motor history."""

import json
from pathlib import Path
import numpy as np


def read(task, body, estimated):
    mode = "estimated" if estimated else "true"
    path = Path("results/estimated") / mode / task / (body + ".jsonl")
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    assert [(r["seed"], r["body"]) for r in rows] == [(1, 0), (1, 1), (2, 0), (2, 1)]
    assert all(
        r["bank"] == 461000
        and r.get("plant", "rigid") == body
        and r.get("estimated_history", False) == estimated
        for r in rows
    )
    x = np.array([r["mixed_reaches"] for r in rows])
    a = np.array([r["mixture"] for r in rows])
    assert x.shape == (4, 192, 3, 13) and a.shape == (4, 576, 4)
    assert (x[..., 1:7] <= x[..., 7:]).all() and (x[..., 7:] <= x[..., :1]).all()
    return x, a


def rates(x, start, size):
    y = x[:, start : start + size].sum(1)
    assert (y[:, :, :1] > 0).all()
    return (y[:, :, 1:7] / y[:, :, :1]).mean(0)


def main():
    for task, bodies in [
        ("joint", ["spring", "slide"]),
        ("old", ["spring", "slide", "rigid"]),
    ]:
        gates = []
        for body in bodies:
            x, a = read(task, body, True)
            ref, _ = read(task, body, False)
            cols = [0, 5, 6, 11, 12]
            np.testing.assert_array_equal(x[..., cols], ref[..., cols])
            for start in [96, 160]:
                h, v, _ = rates(x, start, 32)
                privileged = rates(ref, start, 32)[0, 2:4].min()
                floor = h[2:4].min()
                cosine = a[:, 3 * start : 3 * (start + 32), 2:].mean((0, 1)).min()
                gate = [
                    floor >= privileged - 0.03,
                    floor >= h[:2].min() + (0.03 if task == "joint" else -0.03),
                    abs(h[2] - h[3]) <= 0.03,
                    v[2:4].min() >= v[5] - 0.03,
                    cosine >= 0.90 and floor >= h[4] - 0.05,
                ]
                print(
                    task,
                    body,
                    start,
                    np.round([floor, privileged, h[:2].min(), cosine], 4),
                    "".join(str(int(g)) for g in gate),
                )
                gates.append(gate)
            print(
                "exploratory hidden at 63,64,127,128",
                np.round([rates(x, i, 1)[0, 2:4].min() for i in (63, 64, 127, 128)], 4),
            )
        print(task, np.sum(gates, axis=0), "all", np.all(gates, axis=1).sum())


if __name__ == "__main__":
    main()

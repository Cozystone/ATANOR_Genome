"""Paired sequential acquisition and retention, with unchanged world controls."""

import json
from pathlib import Path
import numpy as np


def load(folder, body):
    rows = [
        json.loads(line)
        for line in Path(f"results/{folder}/{body}.jsonl").read_text().splitlines()
    ]
    assert [(r["seed"], r["body"]) for r in rows] == [(1, 0), (1, 1), (2, 0), (2, 1)]
    assert all(
        r["bank"] == 40000
        and r.get("plant", "rigid") == body
        and abs(r["time"] - 134.4) < 1e-6
        for r in rows
    )
    x = np.array([r["mixed_reaches"] for r in rows])
    a = np.array([r["mixture"] for r in rows])
    assert x.shape == (4, 192, 3, 13) and a.shape == (4, 576, 2)
    assert (x[:, :, :2, 0].sum(2) == 128).all()
    assert (x[..., 1:7] <= x[..., 7:]).all() and (x[..., 7:] <= x[..., :1]).all()
    np.testing.assert_array_equal(x[:, 1:, 2, 0], x[:, :-1, 0, 0])
    assert (a[:, 0] == 0).all() and (abs(a) <= 1.000001).all()
    return x, a


def panel(body, task):
    joint = task == "joint"
    ref = load("joint_mixture" if joint else "visual_mixture", body)
    arms = [ref] + [
        load(f"sequential_mix/{task}/{arm}", body) for arm in ("control", "varied")
    ]
    fixed = [0, 1, 3, 4, 6, 7, 9, 10, 12]
    for x, _ in arms[1:]:
        np.testing.assert_array_equal(x[..., fixed], ref[0][..., fixed])
    for l in (96, 160):
        rates = []
        for x, a in arms:
            y = x[:, l : l + 32].sum(1)
            rates.append(y[:, :, 1:7] / y[:, :, :1])
        h, v, _ = rates[-1].mean(0)
        cosine = arms[-1][1][:, 3 * l : 3 * (l + 32), 0].mean()
        paired = np.stack([r[:, 0, 1] for r in rates])
        initial, control, varied = paired.mean(1)
        criterion = (
            varied >= max(initial, control) + 0.03
            if joint
            else varied >= initial - 0.03
        )
        full = (
            criterion
            and h[0] - max(h[2:4]) >= 0.1
            and h[1] >= max(h[2:5]) + 0.05
            and v[1] >= v[5] - 0.03
            and cosine >= 0.9
            and h[1] >= h[0] - 0.05
        )
        print(
            task,
            body,
            l,
            paired.mean(1).round(4),
            "cos",
            round(cosine, 4),
            "gap",
            round(h[0] - h[1], 4),
            "visible loss",
            round(v[5] - v[1], 4),
            "paired vs time",
            (paired[2] - paired[1]).round(4),
            criterion,
            full,
        )
        yield criterion, full


if __name__ == "__main__":
    for task, bodies in (
        ("joint", ("spring", "slide")),
        ("old", ("spring", "slide", "rigid")),
    ):
        checks = np.array([item for body in bodies for item in panel(body, task)])
        print(task, "counts", checks.sum(0), "of", len(checks))

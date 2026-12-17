"""Preregistered selection comparison in uninterrupted physical streams."""

import json
import numpy as np
from pathlib import Path


def panel(body):
    data = [
        json.loads(line)
        for line in Path(f"results/sensory_budget/{body}.jsonl")
        .read_text()
        .splitlines()
    ]
    assert [(r["seed"], r["body"]) for r in data] == [(1, 0), (1, 1), (2, 0), (2, 1)]
    assert all(
        r["bank"] == 39300
        and r.get("plant", "rigid") == body
        and abs(r["time"] - 134.4) < 1e-6
        for r in data
    )
    x = np.array([r["mixed_reaches"] for r in data])
    d = np.array([r["timing"] for r in data])
    assert x.shape == (4, 192, 3, 13) and d.shape == (4, 192, 5)
    assert (
        (d[:, :, 1] == d[:, :, 4]).all()
        and (d[:, :, 2] == 0).all()
        and (d[:, :, 3] == 128).all()
    )
    assert (x[:, :, :2, 0].sum(2) == 128).all()
    assert (x[:, :, :, 1:7] <= x[:, :, :, 7:]).all() and (
        x[:, :, :, 7:] <= x[:, :, :, :1]
    ).all()
    print(body, "random learned immediate prospective shuffled reference")
    print("prospective", d.mean((0, 1)) / 128)
    passed = True
    total = 0
    for l, r in [(96, 128), (160, 192)]:
        y = x[:, l:r].sum(1)
        total = total + y[:, :2].sum(1)
        h, v, _ = (y[:, :, 1:7] / y[:, :, :1]).mean(0)
        print(l, "hidden", h[:5].round(4), "visible", v.round(4))
        passed &= h[1] >= max(h[0], h[4]) + 0.03 and v[1] >= v[5] - 0.03
    rates = total[:, 1:7] / total[:, :1]
    z = rates.mean(0)
    print(
        "combined",
        z[:5].round(4),
        "advantage cells",
        (rates[:, 1] - rates[:, 2:4].max(1)).round(4),
    )
    return passed and z[1] >= max(z[2], z[3]) + 0.01


if __name__ == "__main__":
    print("gate", all([panel(body) for body in ("rigid", "spring", "slide")]))

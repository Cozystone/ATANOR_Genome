"""Audit paired visual recalibration in all scheduled lives."""

import json
from pathlib import Path
import numpy as np


def panel(body, bank=39800):
    rows = [
        json.loads(s)
        for s in Path(f"results/visual_polarity/{body}.jsonl").read_text().splitlines()
    ]
    assert [(r["seed"], r["body"]) for r in rows] == [(1, 0), (1, 1), (2, 0), (2, 1)]
    assert all(
        r["bank"] == bank
        and r.get("plant", "rigid") == body
        and abs(r["time"] - 134.4) < 1e-6
        for r in rows
    )
    x = np.array([r["mixed_reaches"] for r in rows])
    a = np.array([r["polarity"] for r in rows])
    assert x.shape == (4, 192, 3, 13) and a.shape == (4, 576, 3)
    assert (x[:, :, :2, 0].sum(2) == 128).all()
    assert (x[..., 1:7] <= x[..., 7:]).all() and (x[..., 7:] <= x[..., :1]).all()
    np.testing.assert_array_equal(x[..., [3, 9]], x[..., [4, 10]])
    np.testing.assert_array_equal(x[:, 1:, 2, 0], x[:, :-1, 0, 0])
    assert (a[:, :, 1] == 0.5).all()
    print(
        body,
        "pre-move signs around switches",
        a[:, [0, 191, 192, 204, 383, 384, 396], 0].mean(0).round(3),
    )
    passed = True
    for l in (96, 160):
        y = x[:, l : l + 32].sum(1)
        rates = y[:, :, 1:7] / y[:, :, :1]
        h, v, _ = rates.mean(0)
        ok = (
            h[0] - h[2] >= 0.10
            and h[1] >= h[0] - 0.05
            and h[1] >= max(h[2:5]) + 0.05
            and v[1] >= v[5] - 0.03
        )
        print(
            l,
            h[:5].round(4),
            v[[1, 5]].round(4),
            a[:, 3 * l : 3 * (l + 32)].mean((0, 1)).round(3),
            ok,
        )
        passed &= ok
    return passed


if __name__ == "__main__":
    print("pass", all([panel(b) for b in ("rigid", "spring", "slide")]))

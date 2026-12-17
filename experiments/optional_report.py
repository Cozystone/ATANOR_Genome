"""Account for actual acquisition and all visible and hidden starts."""

import json
from pathlib import Path
import numpy as np


def panel(body, reserve=False):
    folder = "reservation" if reserve else "optional"
    rows = [
        json.loads(s)
        for s in Path(f"results/{folder}/{body}.jsonl").read_text().splitlines()
    ]
    assert [(a["seed"], a["body"]) for a in rows] == [(1, 0), (1, 1), (2, 0), (2, 1)]
    assert all(
        a["optional"]
        and a["selected"]
        and a["bank"] == 39400
        and a.get("plant", "rigid") == body
        and abs(a["time"] - 134.4) < 1e-6
        for a in rows
    )
    x = np.array([a["mixed_reaches"] for a in rows])
    d = np.array([a["timing"] for a in rows])
    assert d.shape == (4, 192, 5, 2) and x.shape == (4, 192, 3, 13)
    assert (d[:, :, 0, 0] == 128).all() and (d[:, :, 3] == 0).all()
    if reserve:
        assert all(a["reserve"] for a in rows)
        ref = np.array(
            [
                json.loads(line)["mixed_reaches"]
                for line in Path(f"results/optional/{body}.jsonl")
                .read_text()
                .splitlines()
            ]
        )
        idx = [0, 1, 4, 6, 7, 10, 12]
        np.testing.assert_array_equal(x[..., idx], ref[..., idx])
        assert (d[:, :, [1, 2, 4], 0].reshape(4, 96, 2, 3).sum(2) == 128).all()
        np.testing.assert_array_equal(d[:, :, 1, 0], d[:, :, 4, 0])
        print("first use", d[:, ::2, 1, 0].mean() / 128)
    else:
        np.testing.assert_array_equal(d[:, :, 1], d[:, :, 4])
        np.testing.assert_array_equal(d[:, :, 1, 0], d[:, :, 2, 0])
    assert (d[..., 0] >= d[..., 1]).all() and (d[..., 0] <= 128).all()
    assert (x[:, :, :2, 0].sum(2) == 128).all()
    assert (x[:, :, :, 1:7] <= x[:, :, :, 7:]).all() and (
        x[:, :, :, 7:] <= x[:, :, :, :1]
    ).all()
    skip = 1 - d[:, :, 1, 0].mean() / 128
    print(body, "always optional random never permuted reference")
    print(
        "skip", skip, "samples", 6 - 2 * skip, "cells", 1 - d[:, :, 1, 0].mean(1) / 128
    )
    passed = skip >= (0.50 if reserve else 0.20)
    total = 0
    for l, r in [(96, 128), (160, 192)]:
        y = x[:, l:r].sum(1)
        total = total + y[:, :2].sum(1)
        h, v, _ = (y[:, :, 1:7] / y[:, :, :1]).mean(0)
        print(l, "hidden", h[:5].round(4), "visible", v.round(4))
        passed &= h[1] >= h[0] - 0.03 and v[1] >= v[5] - 0.03
    rates = total[:, 1:7] / total[:, :1]
    z = rates.mean(0)
    print(
        "combined",
        z[:5].round(5),
        "vs random cells",
        (rates[:, 1] - rates[:, 2]).round(5),
    )
    return passed and z[1] >= z[0] - 0.01 and z[1] >= z[2] + 0.01


if __name__ == "__main__":
    for reserve in (False, True):
        print(
            "reserve",
            reserve,
            "gate",
            all([panel(b, reserve) for b in ("rigid", "spring", "slide")]),
        )

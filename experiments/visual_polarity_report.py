"""Audit paired visual recalibration in all scheduled lives."""

import json
import sys
from pathlib import Path
import numpy as np


def panel(body, bank=39800, evidence=False, products=False):
    gain = bank == 39900
    folder = "visual_gain" if gain else "visual_polarity"
    if evidence:
        folder = "visual_evidence"
        prev = np.array(
            [
                json.loads(line)["mixed_reaches"]
                for line in Path(f"results/visual_gain/{body}.jsonl")
                .read_text()
                .splitlines()
            ]
        )
    if products:
        assert evidence and gain
        folder = "visual_products"
        baseline = np.array(
            [
                json.loads(line)["mixed_reaches"]
                for line in Path(f"results/visual_evidence/{body}.jsonl")
                .read_text()
                .splitlines()
            ]
        )
    rows = [
        json.loads(s)
        for s in Path(f"results/{folder}/{body}.jsonl").read_text().splitlines()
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
    if not gain:
        np.testing.assert_array_equal(x[..., [3, 9]], x[..., [4, 10]])
    np.testing.assert_array_equal(x[:, 1:, 2, 0], x[:, :-1, 0, 0])
    if gain:
        error = np.array([r["gain_error"] for r in rows])
        assert error.shape == a.shape and np.isfinite(error).all()
        np.testing.assert_allclose(error[:, 0], 1.3, atol=1e-6)
        assert (a[:, 0] == 0.5).all()
    else:
        assert (a[:, :, 1] == 0.5).all()
    print(
        body,
        "pre-move signs around switches",
        a[:, [0, 191, 192, 204, 383, 384, 396], 0].mean(0).round(3),
    )
    if evidence:
        cols = [0, 1, 3, 4, 6, 7, 9, 10, 12]
        np.testing.assert_array_equal(prev[..., cols], x[..., cols])
        if products:
            np.testing.assert_array_equal(baseline[..., cols], x[..., cols])
    passed = True
    for l in (96, 160):
        y = x[:, l : l + 32].sum(1)
        rates = y[:, :, 1:7] / y[:, :, :1]
        h, v, _ = rates.mean(0)
        ok = (
            h[0] - h[2] >= 0.10
            and h[1] >= h[0] - 0.05
            and h[1] >= max(h[2], h[4]) + 0.05
            and v[1] >= v[5] - 0.03
        )
        if gain:
            mae = error[:, 3 * l : 3 * (l + 32)].mean((0, 1))
            transfer = mae[0] < mae[1] and h[1] >= h[3] + 0.03
            print("mae", mae.round(4), "transfer", transfer, "behavior", ok)
            ok &= transfer
            if evidence:
                ref = prev[:, l : l + 32, 0].sum(1)
                diff = rates[:, 0, 1] - ref[:, 2] / ref[:, 0]
                print("gain over scalar", diff.round(4))
                ok &= diff.mean() >= 0.03
                if products:
                    old = baseline[:, l : l + 32, 0].sum(1)
                    delta = rates[:, 0, 1] - old[:, 2] / old[:, 0]
                    print("vs regression", delta.round(4), delta.mean().round(4))
                    ok &= delta.mean() >= -0.03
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
    print(
        "pass",
        all(
            [
                panel(
                    b,
                    39900 if "--gain" in sys.argv else 39800,
                    "--evidence" in sys.argv,
                    "--products" in sys.argv,
                )
                for b in ("rigid", "spring", "slide")
            ]
        ),
    )

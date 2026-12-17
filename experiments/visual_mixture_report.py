"""Audit motion estimates before the corresponding visual feedback."""

import sys
import json
from pathlib import Path
import numpy as np


def panel(body, coupled=False, varied=False):
    folder = "joint_mixture" if coupled else "visual_mixture"
    if varied:
        prior = np.array(
            [
                json.loads(line)["mixed_reaches"]
                for line in Path(f"results/{folder}/{body}.jsonl")
                .read_text()
                .splitlines()
            ]
        )
        folder = "variable_joints" if coupled else "variable_retention"
    rows = [
        json.loads(s)
        for s in Path(f"results/{folder}/{body}.jsonl").read_text().splitlines()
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
    print(body, a[:, [191, 192, 204, 383, 384, 396], 0].mean(0).round(3))
    if coupled:
        base = np.array(
            [
                json.loads(line)["mixed_reaches"]
                for line in Path(f"results/visual_mixture/{body}.jsonl")
                .read_text()
                .splitlines()
            ]
        )
        cols = [0, 1, 6, 7, 12]
        np.testing.assert_array_equal(base[..., cols], x[..., cols])
        stats = np.array([r["joint_stats"] for r in rows])
        assert stats.shape == (4, 576, 6) and np.isfinite(stats).all()
        np.testing.assert_allclose(
            stats[..., 0] + stats[..., 1] + 2 * stats[..., 2], stats[..., 3], atol=1e-6
        )
    if varied:
        fixed = [0, 1, 3, 4, 6, 7, 9, 10, 12]
        np.testing.assert_array_equal(x[..., fixed], prior[..., fixed])
    passed = True
    for l in (96, 160):
        y = x[:, l : l + 32].sum(1)
        rates = y[:, :, 1:7] / y[:, :, :1]
        h, v, _ = rates.mean(0)
        cos = a[:, 3 * l : 3 * (l + 32)].mean((0, 1))
        transfer = (
            h[0] - max(h[2:4]) >= 0.10
            and h[1] >= max(h[2:5]) + 0.05
            and v[1] >= v[5] - 0.03
            and cos[0] >= 0.90
        )
        ok = transfer and h[1] >= h[0] - 0.05
        if coupled:
            u, v2, c, d, e, p = stats[:, 3 * l : 3 * (l + 32)].mean((0, 1))
            print(
                "joint cosine, relative rmse, rms ratio",
                np.round([c / np.sqrt(u * v2), np.sqrt(e / d), np.sqrt(p / d)], 4),
            )
        if varied:
            ref = prior[:, l : l + 32, 0].sum(1)
            diff = rates[:, 0, 1] - ref[:, 2] / ref[:, 0]
            print("paired", diff.round(4), "mean", diff.mean().round(4))
            if coupled:
                ok &= diff.mean() >= 0.03
            else:
                ok = diff.mean() >= -0.03
        print(l, h[:5].round(4), v[[1, 5]].round(4), cos.round(4), transfer, ok)
        passed &= ok
    return passed


if __name__ == "__main__":
    coupled = "--joint-mixture" in sys.argv
    bodies = ("spring", "slide") if coupled else ("rigid", "spring", "slide")
    print("pass", all([panel(b, coupled, "--varmix" in sys.argv) for b in bodies]))

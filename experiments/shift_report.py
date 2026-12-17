"""Audit retention at each sensory distribution boundary."""

from pathlib import Path
import json
import numpy as np
from .sequential_mix_report import load


def losses():
    for seed in (1, 2):
        data = np.array(
            json.loads(Path(f"results/shifts/loss_{seed}.json").read_text())
        )
        assert data.shape == (4, 4) and np.isfinite(data).all() and (data > 0).all()
        worst = max(data[i, j] / data[0, j] for i in range(1, 4) for j in range(i))
        print(
            "seed",
            seed,
            "max ratio vs entry",
            round(worst, 4),
            "vs post-training",
            round(
                max(data[i, j] / data[j, j] for i in range(1, 4) for j in range(i)), 4
            ),
        )
        yield worst <= 1.1


def panel(task, body):
    base, _ = load(f"sequential_mix/{task}/varied", body)
    rows = [
        json.loads(s)
        for s in Path(f"results/shifts/{task}/{body}.jsonl").read_text().splitlines()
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
    assert a.shape == (4, 576, 4) and x.shape == base.shape
    assert (a[:, 0] == 0).all() and (abs(a) <= 1.000001).all()
    assert (x[..., 1:7] <= x[..., 7:]).all() and (x[..., 7:] <= x[..., :1]).all()
    np.testing.assert_array_equal(
        x[..., [0, 1, 5, 6, 7, 11, 12]], base[..., [0, 2, 1, 6, 8, 7, 12]]
    )
    for l in (96, 160):
        y = x[:, l : l + 32].sum(1)
        rates = y[:, :, 1:7] / y[:, :, :1]
        h, v, _ = rates.mean(0)
        cs = a[:, l * 3 : (l + 32) * 3].mean((0, 1))
        keep = (h[1:4] >= h[0] - 0.03) & (v[1:4] >= v[5] - 0.03)
        progress = h[3] >= h[0] + 0.03
        full = cs[3] >= 0.9 and h[3] >= h[4] - 0.05
        print(
            task,
            body,
            l,
            h[:5].round(4),
            "visible worst",
            round(v[5] - min(v[1:4]), 4),
            "cos",
            cs.round(3),
            keep,
            progress,
            full,
        )
        yield keep.all(), progress, full


if __name__ == "__main__":
    print("prediction", all(list(losses())))
    for task, bodies in (
        ("joint", ("spring", "slide")),
        ("old", ("spring", "slide", "rigid")),
    ):
        scores = np.array([s for b in bodies for s in panel(task, b)])
        print(task, "retained, improved, calibrated", scores.sum(0), "of", len(scores))

"""Mechanics-only transfer, including the first return reach."""

import json
from pathlib import Path
import numpy as np


def main():
    baseline = None
    for body in ("rigid", "spring", "slide"):
        rows = [
            json.loads(line)
            for line in Path(f"results/body_cycle/{body}.jsonl")
            .read_text()
            .splitlines()
        ]
        assert [(r["seed"], r["body"]) for r in rows] == [
            (1, 0),
            (1, 1),
            (2, 0),
            (2, 1),
        ]
        assert all(
            r["cycle"] == body and r["estimated_history"] and r["bank"] == 462000
            for r in rows
        )
        x = np.array([r["mixed_reaches"] for r in rows])
        assert x.shape == (4, 192, 3, 13)
        if baseline is None:
            baseline = x
        np.testing.assert_array_equal(x[:, :64], baseline[:, :64])
        np.testing.assert_array_equal(x[..., 0], baseline[..., 0])
        assert (x[..., 1:7] <= x[..., 7:]).all() and (x[..., 7:] <= x[..., :1]).all()
        rates = []
        for start, length in [(32, 32), (64, 1), (96, 32), (128, 1), (160, 32)]:
            y = x[:, start : start + length, 0].sum(1)
            assert (y[:, 0] > 0).all()
            v = (y[:, 1:] / y[:, :1]).mean(0)
            rates.append(min(v[2:4]))
            print(
                body,
                start,
                y[:, 0].sum(),
                np.round([rates[-1], min(v[8:10]), min(v[:2]), v[4]], 4),
            )
        a, _, b, back, _ = rates
        print("screen", min(a, b, back) >= 0.80 and back >= a - 0.05)


if __name__ == "__main__":
    main()

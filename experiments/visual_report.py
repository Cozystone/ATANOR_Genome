import json
from pathlib import Path
import numpy as np


def measure(row):
    def far(i):
        _, n, x, y, *_ = row["counts"][str(i)]
        assert n == 1024 and y > 0
        return x / y

    return np.array(
        [far(i) for i in (15, 31, 32, "erase", "shift")]
        + [row["counts"]["32"][4] / 1024]
    )


def report(rows):
    pairs = {
        (r["seed"], r["order"], r["body"], r["random_eye"]): measure(r) for r in rows
    }
    assert len(pairs) == len(rows) == 48
    for i in range(1, 7):
        x, y = [
            np.stack([pairs[i, o, b, d] for o in range(2) for b in range(2)])
            for d in (False, True)
        ]
        a, b, r, e, s, k = x.T
        passed = (
            (x[:, :3].min(1) >= 0.80)
            & (r >= a - 0.05)
            & (r >= e + 0.20)
            & (r >= y[:, 2] + 0.20)
            & (k >= 0.90)
        )
        print(i, x.mean(0).round(3), round(y[:, 2].mean(), 3), passed.sum())


if __name__ == "__main__":
    report(
        list(
            map(
                json.loads, Path("results/visual/counts.jsonl").read_text().splitlines()
            )
        )
    )

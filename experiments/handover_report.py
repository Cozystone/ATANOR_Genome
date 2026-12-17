"""Paired transfer and adaptation. The six branches share world draws."""

import json
from pathlib import Path
import numpy as np


def load(body, model, bank=27000):
    folder = "handover" if bank == 27000 else f"handover_{bank}"
    path = Path(f"results/{folder}/{body}_{model}.jsonl")
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(r["bank"], r["seed"], r["body"]) for r in records] == [
        (bank, s, b) for s in (1, 2) for b in (0, 1)
    ]
    assert all(r["handover"] == body and abs(r["time"] - 134.4) < 1e-6 for r in records)
    x = np.array([r["rows"] for r in records])
    assert x.shape == (4, 192, 3, 7)
    np.testing.assert_array_equal(x[:, :, 0], x[:, :, 1] + x[:, :, 2])
    x = x[:, :, 0]
    feasible = np.array([r["feasible"] for r in records])
    assert (feasible <= x[:, :, :1]).all() and (feasible >= x[:, :, 1:]).all()
    for i in (3, 5):
        np.testing.assert_array_equal(x[:, :65, 1:3], x[:, :65, i : i + 2])

    def rate(a, b):
        y = x[:, a:b].sum(1)
        return y[:, 2::2] / y[:, :1]

    late = rate(96, 128)
    reach = feasible[:, 96:128, 1].sum(1) / x[:, 96:128, 0].sum(1)
    return x, np.column_stack(
        [rate(64, 72)[:, 0], late, rate(128, 136)[:, 0], rate(160, 192)[:, 0], reach]
    )


def gates(m, s):
    transfer = m[1] >= max(0.85, s[1] - 0.05) and m[5] >= s[5] - 0.03 and m[6] >= 0.95
    gain = m[1] - m[0] - (s[1] - s[0])
    effect = m[1] - m[2] - (s[1] - s[2])
    return (
        bool(transfer),
        bool(gain >= 0.05 and effect >= 0.05),
        np.round([gain, effect], 4),
    )


if __name__ == "__main__":
    for model in ("context", "within"):
        base, sham = load("rigid", model)
        for body in ("rigid", "spring", "slide"):
            rows, metrics = load(body, model)
            np.testing.assert_array_equal(rows[:, :64], base[:, :64])
            np.testing.assert_array_equal(rows[:, :, 0], base[:, :, 0])
            means = metrics.mean(0)
            print(model, body, means.round(4), "late cells", metrics[:, 1].round(4))
            if body != "rigid":
                print("transfer, adaptation, contrasts", gates(means, sham.mean(0)))


def compare(bank=27000):
    base, sham = load("rigid", "varied", bank)
    good = True
    for body in ("rigid", "spring", "slide"):
        x, new = load(body, "varied", bank)
        y, old = load(body, "context", bank)
        np.testing.assert_array_equal(x[:, :, 0], y[:, :, 0])
        np.testing.assert_array_equal(x[:, :64], base[:, :64])
        delta = new[:, 1] - old[:, 1]
        print(
            bank,
            body,
            new.mean(0).round(4),
            "late",
            new[:, 1].round(4),
            "change",
            delta.round(4),
        )
        if body == "rigid":
            good &= delta.mean() >= -0.03
        else:
            print("transfer, adaptation, contrasts", gates(new.mean(0), sham.mean(0)))
            good &= delta.mean() >= 0.05 and (delta[1::2] > 0).all()
    print("useful variation", good)


if __name__ == "__main__":
    compare()

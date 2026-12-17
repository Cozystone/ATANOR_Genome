"""Compare retention and transfer for paired histories."""

import json
from pathlib import Path
import numpy as np


def load(path, mode, bank):
    rows = sorted(
        map(json.loads, path.read_text().splitlines()),
        key=lambda r: (r["seed"], r["body"]),
    )
    assert [(r["seed"], r["body"]) for r in rows] == [(1, 0), (1, 1), (2, 0), (2, 1)]
    assert all(
        r["bank"] == bank
        and r["learner"]
        == {"whole": "whole", "full": "allmotion", "first": "firstmotion"}[mode]
        for r in rows
    )
    x = np.array([r["rows"] for r in rows])
    assert x.shape == (4, 192, 2, 6)
    assert (x[:, :, :, 1:] <= x[:, :, :, :1]).all()
    metrics = np.array([r["metrics"] for r in rows])[:, 96:128].mean((0, 1))
    return x, metrics


def compare(root, bank, modes=("full", "first")):
    (x, m), (y, c) = [load(root / f"{mode}{bank}.jsonl", mode, bank) for mode in modes]
    np.testing.assert_array_equal(x[:, :, :, [0, 1, 3, 4]], y[:, :, :, [0, 1, 3, 4]])

    def rates(data, start, end):
        a = data[:, start:end].sum(1)
        return (a[:, :, 1:] / a[:, :, :1]).mean(0)

    old, full, oracle, _, _ = rates(x, 96, 128).T
    first = rates(y, 96, 128)[:, 1]
    late = rates(x, 160, 192)
    fixed = rates(x, 0, 192)
    retention = (late[:, 1] >= late[:, 0] - 0.03) & (fixed[:, 4] >= fixed[:, 3] - 0.03)
    print(bank, f"old {modes[1]} {modes[0]} oracle errors(control/candidate/identity)")
    print(np.stack([old, first, full, oracle, c[:, 0], m[:, 0], m[:, 1]], 1).round(4))
    if bank >= 13000:
        return bool(
            (full - first).mean() >= 0.02
            and np.all(
                retention
                & (full >= first - 0.01)
                & (m[:, 0] < c[:, 0])
                & (m[:, 0] < m[:, 1])
            )
        )
    return bool(
        np.all(
            retention & (full >= 0.75) & (full >= old + 0.05) & (full >= oracle - 0.05)
        )
    )


if __name__ == "__main__":
    for bank in (13000, 14000, 11000, 12000):
        for modes in [("full", "first"), ("whole", "full")]:
            print("pass", compare(Path("results/movement"), bank, modes))

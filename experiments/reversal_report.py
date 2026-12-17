"""Paired evaluation of the repeated-reversal registration (86f2335)."""

import json
from pathlib import Path

import numpy as np

from .modulate_run import score


def metrics(name):
    rows = []
    for seed in (1, 2):
        for body in (0, 1):
            data = json.loads(
                (Path("results") / name / f"{seed}_{body}.json").read_text()
            )
            passed, values = score(data)
            early = np.mean(data["hits"][64:72], axis=0)[0] / 256
            rows.append(np.column_stack([passed, early, *values[[1, 5, 2, 10]]]))
    return np.concatenate(rows)


if __name__ == "__main__":
    baseline, periodic, renewal = map(metrics, ("both_moves", "periodic", "renewal"))
    print("joint count, early B, late B, early return, late return, forced recall")
    for arm in (baseline, periodic, renewal):
        print(int(arm[:, 0].sum()), arm[:, 1:].mean(0).round(5))
    delta = renewal - baseline
    passed = (
        (renewal[:, 0] > 0) & (delta[:, 3] >= 0.03) & (delta[:, [2, 4]].min(1) >= -0.01)
    )
    print(
        "registered pass", passed.sum(), "early return gains vs baseline and periodic"
    )
    print(np.column_stack([delta[:, 3], (renewal - periodic)[:, 3]]).round(5))

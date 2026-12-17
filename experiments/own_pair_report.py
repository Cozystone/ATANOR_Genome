"""Registered 10f7c0c paired comparison. Rows are seed, gear, order."""

import numpy as np
from .reversal_report import metrics


def report(names=("both_moves", "yoked_pair", "own_pair")):
    base, yoked, own = map(metrics, names)
    print("joint count, early B, late B, early return, late return, forced recall")
    for arm in (base, yoked, own):
        print(int(arm[:, 0].sum()), arm[:, 1:].mean(0).round(5))
    delta = own - base
    gain = own[:, 3] - yoked[:, 3]
    passed = (
        (own[:, 0] > 0)
        & (gain >= 0.03)
        & (delta[:, 3] >= 0.03)
        & (delta[:, [2, 4]].min(1) >= -0.01)
    )
    print("pass", passed.sum(), "early return gains vs baseline and paired control")
    print(np.column_stack([delta[:, 3], gain]).round(5))


if __name__ == "__main__":
    report()

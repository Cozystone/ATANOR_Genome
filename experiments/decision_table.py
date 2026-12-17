"""Blockwise gates. Never pool denominators for the joint decision."""

import sys
from .decision_report import read


def table(arms, starts):
    print("| Model | Conflict | Missing | Original | Geometry | Joint |")
    print("|---|---|---|---|---|---|")
    for arm in arms:
        rows = []
        for seed in [1, 2]:
            for start in starts:
                gates, _, _, _, _, cost, *_ = read(arm, seed, start)
                rows.append([*gates, cost, all(gates) and cost])
        print("|", arm, "|", " | ".join(f"{sum(c)}/{len(c)}" for c in zip(*rows)), "|")


if __name__ == "__main__":
    for starts in ([725300, 725400], [725600, 725700]):
        print("\nStarts", *starts, "\n")
        table(sys.argv[1:], starts)

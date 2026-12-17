"""Inspect actual recovery, retaining the unannounced first action."""

import json
from pathlib import Path
import numpy as np


def summarize(folder):
    paths = sorted(Path("results", folder).glob("*_*.json"))
    assert len(paths) == 4
    raw = [json.loads(p.read_text()) for p in paths]
    hits = np.array([r["hits"] for r in raw])[:, :, 0, :] / 256
    shares = np.array([r["weights"] for r in raw])[:, :, 0, :]
    rows = []
    for k in (64, 128):
        for start, end in ((0, 1), (0, 8), (1, 8), (8, 16), (16, 32), (40, 64)):
            rows.append(
                [
                    folder,
                    k,
                    start,
                    end,
                    *[
                        round(z[:, k + start : k + end, :].mean(), 5)
                        for z in (hits, shares)
                    ],
                ]
            )
    return rows


if __name__ == "__main__":
    import sys

    for folder in sys.argv[1:]:
        for row in summarize(folder):
            print(*row)

"""Registered d1b981b paired comparison."""

import json
from pathlib import Path
import numpy as np
from .own_pair_report import report

if __name__ == "__main__":
    names = ("own_pair", "displaced", "calibrated")
    report(names)
    for name in names:
        idle = (
            np.array(
                [
                    json.loads(p.read_text())["idle"]
                    for p in sorted(Path("results", name).glob("*_*.json"))
                ]
            )[:, :, 0]
            / 512
        )
        print(
            name,
            "zero first command, overall and first 8 return",
            idle.mean(),
            idle[:, 128:136].mean(),
        )

"""Audit E02 per-cell thresholds from the archived or reproduced reports."""
import json
import sys
from pathlib import Path
from statistics import mean

root = Path(sys.argv[1] if len(sys.argv) > 1 else "results/e02")
for name in ("frozen", "delta", "rate", "joint"):
    rows = json.loads((root / f"{name}.json").read_text())
    assert [r["seed"] for r in rows] == ([None] if name in ("frozen", "delta")
                                        else [62101, 62102, 62103])
    for rho in ("0.6", "0.8", "0.95"):
        cells = [r["report"][rho] for r in rows]
        passes = sum(all(v["mse"] <= .10 and v["correct"] >= .95 and v["conflict"] >= .9
                         for v in row.values()) for row in cells)
        print(name, rho, passes, "/", len(rows), "mean MSE",
              *(round(mean(r[k]["mse"] for r in cells), 3)
                for k in ("learn_A", "learn_B", "revise_A", "revise_B")))

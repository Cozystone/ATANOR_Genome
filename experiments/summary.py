"""Print the summary from raw per-seed reports and re-check the registered gate."""
import json
import sys
from pathlib import Path
from statistics import mean
from .e01 import KINDS, SEEDS

root = Path(sys.argv[1] if len(sys.argv) > 1 else "results/e01")
for kind in KINDS:
    rows = json.loads((root / f"{kind}.json").read_text())["rows"]
    assert tuple(r["seed"] for r in rows) == SEEDS
    keys = ("rotate_0", "rotate_1", "mixed_1", "repeat_1")
    for r in rows:
        assert r["kind"] == kind
        passed = all(r[k]["accuracy"] >= .8 and r[k]["mse"] <= .02 for k in keys)
        passed &= r["rotate_0"]["accuracy"] - r["rotate_1"]["accuracy"] <= .05
        assert passed == r["pass"]
    print(kind, rows[0]["parameters"], *(f"{mean(r[k]['accuracy'] for r in rows):.1%}"
          for k in keys), sum(r["pass"] for r in rows), "/", len(rows))

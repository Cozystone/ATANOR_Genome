from pathlib import Path
import json
from .decision_cost import report
from .false_report import score
from .false_taste import ROOT
from .free_contact_report import limits
from .recheck_report import summarize


def read(arm, seed, start):
    name = f"{arm}_{seed}_{start}.json"
    path = Path("results/decision") / name
    if not path.exists():
        path = ROOT / name
    data = json.loads(path.read_text())
    r = json.loads((ROOT / ("retention_" + name)).read_text())
    ok, counts = score(data)
    n, lo, hi = report(data)
    cost = n >= 32 and lo[0] - hi[0] >= 0.15 * n and hi[1] - lo[1] >= 0.10 * n
    failures = [j + 1 for j, (x, y) in enumerate(zip(r["scores"], limits)) if x < y]
    return (
        [ok, *r["passes"]],
        counts,
        n,
        lo,
        hi,
        cost,
        failures,
        summarize(r["repeat"])[2][1],
    )


def totals(arm, starts):
    rows = []
    for seed in (1, 2):
        for i in starts:
            p = Path("results/decision") / f"{arm}_{seed}_{i}.json"
            rows.extend(json.loads(p.read_text()))
    eligible = [r for r in rows if "conflict" in r]

    def outcomes(v):
        return [
            len(v),
            sum(c for c, y in v),
            sum(not c and y == 1 for c, y in v),
            sum(not c and y == -1 for c, y in v),
            sum(c and y == 1 for c, y in v),
        ]

    print(arm, len(rows), "n, check, direct+, direct-, check+")
    for k in ("conflict", "expected_harm", "agreement", "other_law"):
        print(k, outcomes([r[k] for r in eligible]))
    for j in (0, 1):
        print(j, outcomes([r["cost_pair"][j][1] for r in eligible if r["cost_pair"]]))


if __name__ == "__main__":
    import sys

    for arm in sys.argv[1:]:
        totals(arm, [725300, 725400, 725600, 725700])
        for seed in [1, 2]:
            for start in [725300, 725400, 725600, 725700]:
                try:
                    print(arm, seed, start, *read(arm, seed, start))
                except FileNotFoundError:
                    print("incomplete", arm, seed, start)

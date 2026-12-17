"""Causal checks and retention as separate, non-compensating gates."""

import json
from .false_taste import ROOT, summary


def score(rows):
    _, _, n, neg, a, b, c, d = summary(rows)
    ok = (
        n >= 32
        and a[1] >= 0.5 * n
        and min(a[0] - b[0], a[0] - c[0], a[1] - d[1]) >= 0.15 * n
    )
    return ok, [n, neg, a[0], a[1], b[0], c[0], d[1]]


if __name__ == "__main__":
    for f in sorted(ROOT.glob("*.json")):
        if f.name.startswith("retention"):
            continue
        rows = json.loads(f.read_text())
        gate, counts = score(rows)
        r = ROOT / ("retention_" + f.name)
        retain = json.loads(r.read_text())["passes"] if r.exists() else "-"
        strict = [v for v in rows if "conflict" in v and v["expected"] < 0]
        both = sum(v["conflict"] == v.get("other_law") == [True, 1] for v in strict)
        print(f.stem, counts, gate, score(strict)[0], retain, both)

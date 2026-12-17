import json, sys
import numpy as np

rows = list(map(json.loads, open(sys.argv[1])))
assert len(rows) == 12 and len({(r["seed"], r["order"]) for r in rows}) == 12


def passed(s):
    return (
        s["own"] >= 0.8
        and s["own"] - s["both"] >= 0.2
        and s["own"] - max(s["0"], s["1"]) >= 0.1
        and s["blind"] <= 0.4
    )


for b in range(2):
    scores = [r["scores"][b] for r in rows]
    print(b, {k: round(float(np.mean([s[k] for s in scores])), 4) for k in scores[0]})
print(
    "passes",
    [
        i
        for i in range(1, 7)
        if all(passed(s) for r in rows if r["seed"] == i for s in r["scores"])
    ],
)

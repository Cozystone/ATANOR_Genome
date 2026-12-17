import json, sys
import numpy as np

r = list(map(json.loads, open(sys.argv[1])))
assert len(r) == 12 and len({(x["order"], x["seed"]) for x in r}) == 12


def passed(x, b):
    a = x["after"][b]
    return (
        a["own"] >= 0.85
        and min(a["pos"], a["neg"], a["original"]) >= 0.8
        and a["own"] - a["zero"] >= 0.1
        and a["own"] - a["omit"] >= 0.15
        and x["before"][b]["original"] - a["original"] <= 0.05
    )


for stage in ["before", "after"]:
    for b in range(2):
        print(
            stage,
            b,
            {
                k: round(float(np.mean([x[stage][b][k] for x in r])), 3)
                for k in r[0][stage][b]
            },
        )
print(
    [
        i
        for i in range(1, 7)
        if all(passed(x, b) for x in r if x["seed"] == i for b in range(2))
    ]
)

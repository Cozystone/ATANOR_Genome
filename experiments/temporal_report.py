import json, sys
import numpy as np


def passes(b):
    x = b["intact"]
    return (
        min(x["stable"], x["alternating"]) >= 0.85
        and min(x["stable_far"], x["alternating_far"]) >= 0.8
        and x["far"] - b["last"]["far"] >= 0.15
        and x["far"] - b["swapped"]["far"] >= 0.20
        and x["stable"] >= b["prior"]["stable"] - 0.05
    )


def report(path):
    r = list(map(json.loads, open(path)))
    assert sorted((x["seed"], x["order"]) for x in r) == [
        (s, j) for s in range(1, 7) for j in (0, 1)
    ]
    for b in range(2):
        for arm in ["intact", "last", "swapped", "prior"]:
            rows = [x["bodies"][b][arm] for x in r]
            print(
                b,
                arm,
                {
                    k: round(np.mean([s[k] for s in rows]), 3)
                    for k in rows[0]
                    if rows[0][k] != None
                },
            )
    print(
        "joint",
        [
            s
            for s in range(1, 7)
            if all(passes(b) for x in r if x["seed"] == s for b in x["bodies"])
        ],
    )


if __name__ == "__main__":
    report(sys.argv[1])

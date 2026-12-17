import json, sys
import numpy as np


def passes(b):
    s = b["own"]
    return (
        min(s["neg_far"], s["pos_far"]) >= 0.85
        and s["far"] - b["erase"]["far"] >= 0.15
        and s["far"] - b["opposite"]["far"] >= 0.25
        and min(s["near_pos"], s["near_neg"]) >= 0.80
        and s["pos"] >= b["erase"]["pos"] - 0.05
    )


def longscores(z):
    a = np.array(z["counts"])
    kept = a[[i for i in range(1, 16) if i != 8]].sum(0)
    return np.r_[
        kept[:, 1] / kept[:, 2], a[9, 1, 1] / a[9, 1, 2], a[8, 1, 1] / a[8, 1, 2]
    ]


if __name__ == "__main__":
    for f in sys.argv[1:]:
        r = [json.loads(line) for line in open(f)]
        if "gear" in r[0]:
            gears = [5.0, 6.0, 7.5]
            assert sorted((x["seed"], x["order"], x["gear"]) for x in r) == [
                (i, j, b) for i in range(1, 7) for j in range(2) for b in gears
            ]

            def rates(x):
                a = np.array(x["counts"])
                return a[:, 0] / a[:, 1]

            for gear in gears:
                print(
                    "first/surprise/recovered/remaining",
                    gear,
                    np.mean([rates(x) for x in r if x["gear"] == gear], 0),
                )
            print(
                "stress",
                [
                    i
                    for i in range(1, 7)
                    if all(min(rates(x)[2:]) >= 0.85 for x in r if x["seed"] == i)
                ],
            )
        elif "counts" in r[0]:
            assert sorted((x["seed"], x["order"], x["body"]) for x in r) == [
                (i, j, b) for i in range(1, 7) for j in range(2) for b in range(2)
            ]
            for b in range(2):
                print(
                    "stable/switch/recovered/first surprise",
                    b,
                    np.mean([longscores(x) for x in r if x["body"] == b], 0),
                )
            print(
                "long",
                [
                    i
                    for i in range(1, 7)
                    if all(min(longscores(x)[:3]) >= 0.85 for x in r if x["seed"] == i)
                ],
            )
        else:
            assert sorted((x["seed"], x["order"]) for x in r) == [
                (i, j) for i in range(1, 7) for j in range(2)
            ]
            for b in range(2):
                v = [x["bodies"][b] for x in r]
                print(
                    "far/neg/pos/erased/opposite",
                    b,
                    np.mean(
                        [
                            [
                                s["own"]["far"],
                                s["own"]["neg_far"],
                                s["own"]["pos_far"],
                                s["erase"]["far"],
                                s["opposite"]["far"],
                            ]
                            for s in v
                        ],
                        0,
                    ),
                )
            print(
                "short",
                [
                    i
                    for i in range(1, 7)
                    if all(passes(b) for x in r if x["seed"] == i for b in x["bodies"])
                ],
            )

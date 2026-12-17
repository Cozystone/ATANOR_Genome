"""Paired report for the split control experiment."""

import sys, json
import numpy as np


def passes(b):
    s = b["own"]
    return (
        s["full"] >= 0.85
        and s["surprise_far"] >= 0.70
        and s["stable"] >= b["old"]["stable"] - 0.05
        and s["far"] >= b["omit"]["far"] + 0.10
    )


def report(path):
    r = list(map(json.loads, open(path)))
    assert sorted((x["seed"], x["order"]) for x in r) == [
        (s, o) for s in range(1, 7) for o in (0, 1)
    ]
    for b in range(2):
        rows = [x["bodies"][b] for x in r]
        print("body", b, "full far stable surprise surprise_far first_abs")
        for mode in rows[0]:
            print(
                mode,
                np.mean(
                    [
                        [
                            y[mode][k]
                            for k in [
                                "full",
                                "far",
                                "stable",
                                "surprise",
                                "surprise_far",
                                "first_abs",
                            ]
                        ]
                        for y in rows
                    ],
                    0,
                ).round(3),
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
    for path in sys.argv[1:]:
        report(path)

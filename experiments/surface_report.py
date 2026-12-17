import json
from pathlib import Path
import numpy as np


def report(rows):
    assert (
        len(rows) == 48
        and len({(r["seed"], r["order"], r["body"], r["delta"]) for r in rows}) == 48
    )
    for d in (False, True):
        passed = []
        for seed in range(1, 7):
            vals = []
            for row in rows:
                if row["seed"] != seed or row["delta"] != d:
                    continue

                def far(key):
                    _, n, x, y, *_ = row["counts"][key]
                    assert n == 1024
                    return x / y

                a, b, r, e, s = map(far, ["15", "31", "32", "erase", "shift"])
                acc = row["counts"]["32"][4] / 1024
                vals.append(
                    [
                        a,
                        b,
                        r,
                        e,
                        s,
                        acc,
                        min(a, b, r) >= 0.8
                        and r >= a - 0.05
                        and r >= e + 0.2
                        and acc >= 0.9,
                    ]
                )
            passed.append(all(x[-1] for x in vals))
            print(d, seed, np.round(np.mean(vals, 0), 3))
        print("passed", sum(passed))


if __name__ == "__main__":
    report(
        [
            json.loads(s)
            for s in Path("results/surface/counts.jsonl").read_text().splitlines()
        ]
    )

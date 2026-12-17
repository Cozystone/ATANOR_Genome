import json, sys
from pathlib import Path
import numpy as np

records = [
    json.loads(s) for f in sys.argv[1:] for s in Path(f).read_text().splitlines()
]


def group(r):
    if r["seed"] >= 11:
        return "replication", r["fast"]
    return r.get("dev") or ("varied" if r["varied"] else "fixed"), r["fast"]


print(
    "condition, fast, first, n, [first, transfer, second, return, blind, shuffled], passes"
)
for label in sorted(set(map(group, records))):
    passes = []
    for order in (0, 1):
        rows = []
        good = set()
        for r in records:
            if group(r) != label or r["first"] != order:
                continue
            a, b = r["stages"]
            x, y, z, w = a["trained"], a["other"], b["trained"], b["other"]
            rows.append([x, y, z, w, b["blind"], b["shuffle"]])
            if min(x, z, w) >= 0.80 and (y >= 0.8 or z - y >= 0.1) and x - w <= 0.05:
                good.add(r["seed"])
        if not rows:
            continue
        if label[0] not in ("fixed", "varied"):
            print(
                "before",
                np.mean(
                    [
                        z["pre"][:2]
                        for z in records
                        if group(z) == label and z["first"] == order
                    ],
                    0,
                ),
            )
        print(label, order, len(rows), np.round(np.mean(rows, 0), 3), good)
        passes.append(good)
    if len(passes) == 2:
        print("joint", passes[0] & passes[1])

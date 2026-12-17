"""Recompute fixed-block outcomes; retain lives without subsequent contact."""

import json
from pathlib import Path
import numpy as np


def read(mode, seed):
    p = Path("results/prospect") / f"trace_{mode}_{seed}_9800000.json"
    rows = json.loads(p.read_text())
    assert len(rows) == 128
    return rows


def comparison(seed):
    totals = {}
    for mode in ("own", "shuffle", "random", "frozen"):
        rows = read(mode, seed)
        totals[mode] = np.sum([r[:5] for r in rows], 0)
    a = totals["own"]
    gate = a[1] > a[2] and all(
        (a[:2] > totals[k][:2]).all() for k in ("shuffle", "random")
    )
    return totals, gate


if __name__ == "__main__":
    sums = {}
    contacts = []
    for seed in range(1, 7):
        t, gate = comparison(seed)
        for k, v in t.items():
            sums[k] = sums.get(k, 0) + v
        evidence = [r[-1] for r in read("own", seed) if r[-1]]
        contacts.extend(evidence)
        good = (np.array([v[2:] for v in evidence]) == 1).sum(0)
        print(seed, t["own"], bool(gate), good, bool(all(good[0] > good[1:])))
    for k, v in sums.items():
        print(k, v)
    for event in ("all", "fruit", "bud"):
        for sign in (0, 1, -1):
            y = np.array(
                [
                    v[2:]
                    for v in contacts
                    if (event == "all" or event == v[0])
                    and (sign == 0 or sign == np.sign(v[1]))
                ]
            )
            print(event, sign, len(y), (y == 1).sum(0), (y == -1).sum(0))

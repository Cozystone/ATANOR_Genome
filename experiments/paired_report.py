import json
from pathlib import Path
import numpy as np


def load(path):
    rows = list(map(json.loads, Path(path).read_text().splitlines()))
    data = {(r["seed"], r["order"], r["body"]): r["counts"] for r in rows}
    assert len(rows) == len(data) == 8
    return data


def report(path, baseline=None):
    data = load(path)
    stats = []
    for key, c in sorted(data.items()):
        if baseline is not None:
            assert {i: v for i, v in c.items() if i != "before"} == baseline[key]
        assert all(v[1] == 512 for v in c.values())
        assert len({c[i][3] for i in ["before", "32", "erase", "shift"]}) == 1
        a, b, p, r, e, s = [
            c[i][2] / c[i][3] for i in ["15", "31", "before", "32", "erase", "shift"]
        ]
        k = c["32"][4] / 512
        stats.append(
            [
                a,
                b,
                p,
                r,
                e,
                s,
                k,
                min(a, b, r) >= 0.8
                and r >= max(a, p) - 0.05
                and r >= max(e, s) + 0.2
                and k >= 0.9,
            ]
        )
    print(path, np.round(stats, 3), np.mean(stats, 0))


if __name__ == "__main__":
    root = Path("results/visual/scale")
    report(root / "paired.jsonl", load(root / "counts.jsonl"))
    report(root / "views.jsonl")
    for name in ("pvfresh", "pvhistory", "pvreturn"):
        report(root / (name + ".jsonl"))

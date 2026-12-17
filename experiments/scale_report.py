import json, numpy as np


def summarize(path):
    data = []
    for row in map(json.loads, open(path)):
        c = row["counts"]
        a, b, r, e, s = [
            c[i][2] / c[i][3] for i in ["15", "31", "32", "erase", "shift"]
        ]
        k = c["32"][4] / 512
        assert all(v[1] == 512 for v in c.values())
        data.append(
            [
                a,
                b,
                r,
                e,
                s,
                k,
                min(a, b, r) >= 0.8
                and r >= a - 0.05
                and r >= max(e, s) + 0.2
                and k >= 0.90,
            ]
        )
    assert len(data) == 8
    print(np.round(data, 3))
    print(np.mean(data, 0))


if __name__ == "__main__":
    summarize("results/visual/scale/counts.jsonl")

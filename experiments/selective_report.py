import json
from pathlib import Path
import numpy as np


def summarize(path):
    cells = {}
    for row in map(json.loads, Path(path).read_text().splitlines()):
        k = row["seed"], row["order"], row["body"]
        c = row["counts"]
        assert k not in cells and all(x[1] == 1024 for x in c.values())
        assert c["selected"][4] == c["permuted"][4]
        cells[k] = [
            c[i][2] / c[i][3]
            for i in ["before", "single", "three", "selected", "permuted"]
        ] + [c["selected"][4] / 1024]
    assert len(cells) == 8
    m = np.array(list(cells.values()))
    print(m.round(4))
    print(m.mean(0))
    _, _, a, s, p, b = m.mean(0)
    print("pass", s >= 0.90 and s >= p + 0.01 and s >= a - 0.01 and b <= 2)


if __name__ == "__main__":
    summarize("results/visual/selective/counts.jsonl")

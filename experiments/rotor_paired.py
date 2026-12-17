import json
import numpy as np
from pathlib import Path


def paired(path):
    r = list(map(json.loads, Path(path).read_text().splitlines()))
    assert len({(y["seed"], y["body"]) for y in r}) == len(r) == 4
    x = np.array([y["rows"] for y in r])
    assert x.shape == (4, 192, 2, 9)
    assert np.all(x[:, :64, :, 1:5] == x[:, :64, :, 1:2])

    def rates(i, j):
        z = x[:, i:j].sum(1)
        return (z[:, :, 1:5] / z[:, :, :1]).mean(0)

    for window in [(64, 72), (96, 128), (128, 136), (160, 192)]:
        print(window, rates(*window).round(4))
    a, b, c, d = rates(64, 72).T
    print("opposite effects", np.all((b - a > 0.10) & (c - d > 0.10)))


if __name__ == "__main__":
    for b in (18000, 19000):
        paired(f"results/rotor/paired{b}.jsonl")

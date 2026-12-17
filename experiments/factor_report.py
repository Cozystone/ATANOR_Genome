"""Which of two equally recurring patterns did predictive learning select?"""

import json
from pathlib import Path
import numpy as np
import torch as t
from .surface_map import paired_render, rotation, wiring, encode
from .surface_run import score


def geometry(seed):
    t.manual_seed(492000 + seed)
    a, b = rotation(t.randn(2, 8192, 4, 4)).unbind()
    images = [
        paired_render(a[:, i], b[:, j], t.randn(8192, 8), wiring())
        for i, j in [(0, 0), (0, 1), (1, 0)]
    ]
    gaps = []
    for f in [0, 1]:
        w = t.load(f"runs/factor{f}_{seed}.pt", weights_only=True)
        x, y, z = [encode(w, img) for img in images]
        gaps.append(float((x * (y - z)).sum(1).mean()) * (1 - 2 * f))
    return gaps


def compare(seed, b):
    path = Path("results/surface_map")
    x, y = [
        np.array(
            json.loads((path / f"factor{f}" / f"{seed}_{b}.json").read_text())["rows"]
        )
        for f in (0, 1)
    ]
    assert x.shape == y.shape == (192, 2, 10)
    np.testing.assert_array_equal(x[:, :, [0, 2, 7]], y[:, :, [0, 2, 7]])
    return score(x)[0], (x[:, :, 1] - y[:, :, 1]).sum() / x[:, :, 0].sum()


if __name__ == "__main__":
    t.set_num_threads(1)
    for s in [1, 2]:
        gaps = geometry(s)
        for b in [0, 1]:
            ok, delta = compare(s, b)
            print(s, b, gaps, delta, ok and delta >= 0.05 and min(gaps) >= 0.50)

import numpy as np
import json
from pathlib import Path


def report(folder):
    paths = sorted(Path("results", folder).glob("*_*.json"))
    assert len(paths) == 4
    x = (
        np.stack([json.loads(p.read_text()) for p in paths])
        .transpose(0, 3, 1, 2, 4)
        .reshape(8, 3, 3, 6)
    )
    a = x / 1024
    own = a[:, :, 0]
    gap = own[:, :, 1] - a[:, :, 1:, 1].max(2)
    ok = (
        (own[:, :, 0].min(1) >= 0.8)
        & (own[:, :, 1].min(1) >= 0.8)
        & (gap.min(1) >= 0.03)
        & (own[:, 1, 2] >= 0.9)
    )
    print(ok, gap.min())
    print(a.mean(0)[:, :, :3].round(5))
    print(x[:, :, :, 4].sum((0, 1)) / x[:, :, :, 3].sum((0, 1)))


if __name__ == "__main__":
    report("combinations")

"""Compare translated-camera views with matched reach-start views."""

import json
from pathlib import Path
import numpy as np


def panel(body):
    def read(folder):
        return [
            json.loads(line)
            for line in Path(f"results/{folder}/{body}.jsonl").read_text().splitlines()
        ]

    fixed = read("relook")
    moving = read("remap")
    assert len(fixed) == len(moving) == 4
    for a, b in zip(fixed, moving):
        for key in ("rows", "seed", "body", "bank", "time", "feasible"):
            assert a[key] == b[key]
        assert a.get("plant", "rigid") == b.get("plant", "rigid") == body
    ref = np.array([x["relooks"] for x in fixed])[:, :, None]
    test = np.array([x["relooks"] for x in moving])
    assert test.shape == (4, 64, 3, 8)
    x = np.concatenate([ref, test], axis=2)
    assert (x[:, :, :, 0] == 128).all() and (x[:, :, :, 1] >= x[:, :, :, 2]).all()
    for key in (0, 1, 4, 7):
        assert (x[:, :, :, key] == x[:, :, :1, key]).all()
    data = x.reshape(4, 2, 32, 4, 8).sum(2).mean(0) / 4096
    data[:, :, [3, 4, 5]] /= 2
    print(body, "fixed raw corrected shuffled; both hit stale crossed refresh original")
    print(data[:, :, 2:].round(4))
    b = data[0]
    return b[2, 3] >= max(b[1, 3], b[3, 3]) + 0.05 and all(
        r[2, 2] >= 0.5
        and r[2, 3] >= max(r[2, 4], r[2, 5]) + 0.15
        and r[2, 6] >= max(r[0, 6], r[2, 7]) - 0.03
        for r in data
    )


if __name__ == "__main__":
    print("pass", all([panel(b) for b in ("rigid", "spring", "slide")]))

import numpy as np
from pathlib import Path
import json


def check(path):
    rows = list(map(json.loads, path.read_text().splitlines()))
    assert len(rows) == 4 and all(r["learner"] == "curved" for r in rows)
    assert len({(r["seed"], r["body"]) for r in rows}) == 4
    x = np.array([r["rows"] for r in rows])
    assert x.shape == (4, 192, 2, 6)
    assert (x[:, :, :, 1:] <= x[:, :, :, :1]).all()
    assert (x[:, :64, :, 1:3] == x[:, :64, :, 4:6]).all()

    def far(i, j):
        a = x[:, i:j].sum(1)
        return (a[:, :, 1:] / a[:, :, :1]).mean(0)

    change = far(96, 128)
    ret = far(160, 192)
    fixed = far(0, 192)
    gain = change[:, 1] - change[:, 0]
    print(
        path.name,
        change[:, :3].round(4),
        "ret/fixed changes",
        (ret[:, 1] - ret[:, 0]).round(4),
        (fixed[:, 4] - fixed[:, 3]).round(4),
    )
    return bool(
        gain.mean() >= 0.02
        and min(gain) >= -0.01
        and min(ret[:, 1] - ret[:, 0]) >= -0.03
        and min(fixed[:, 4] - fixed[:, 3]) >= -0.03
    )


if __name__ == "__main__":
    root = Path("results/command_forks")
    for bank in (13000, 14000):
        rows = list(
            map(json.loads, (root / f"cf{bank}.jsonl").read_text().splitlines())
        )
        print(bank, np.array([r["counts"] for r in rows])[:, :, :5].sum(0))
    for bank in (13000, 14000, 11000, 12000, 15000, 16000):
        print(check(root / f"curve{bank}.jsonl"))

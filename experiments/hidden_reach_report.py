"""All starts, then the in-frame subset, equal weight per seed and gear."""

import json
import numpy as np
from pathlib import Path


def panel(body, streaming=False):
    def load(name):
        return [json.loads(line) for line in Path(name).read_text().splitlines()]

    if streaming:
        runs = load(f"results/hidden_stream/{body}.jsonl")
        ref = load(f"results/hidden_reference/{body}.jsonl")
        assert all(r["streaming"] and r["bank"] == 39100 for r in runs)
    else:
        runs = load(f"results/hidden_reach/{body}.jsonl")
        ref = load(f"results/trust/transfer_varied_{body}.jsonl")
    assert len(runs) == len(ref) == 4
    for a, b in zip(runs, ref):
        for key in ("rows", "feasible", "body", "seed", "bank", "time"):
            assert a[key] == b[key]
        assert a.get("plant", "rigid") == b.get("plant", "rigid") == body
    x = np.array([r["hidden_motion"] for r in runs])
    assert x.shape == (4, 64, 2, 2, 7)
    assert (x[:, :, :, 0, 0] == 128).all() and (x[:, :, :, 1] <= x[:, :, :, 0]).all()
    assert (x[..., 2:] <= x[..., 1:2]).all()
    y = x.reshape(4, 2, 32, 2, 2, 7).sum(2)
    assert (y[..., 0] > 0).all()
    z = (y[..., 1:] / y[..., :1]).mean(0)
    print(
        body,
        "B3 B6 return3 return6; fraction possible stale shuffled fresh single learned",
    )
    for k in range(2):
        print(
            np.concatenate([y[:, :, :, k, :1].mean(0) / 4096, z[:, :, k]], 2)
            .reshape(4, 7)
            .round(4)
        )
    a = z[:, :, 0]
    return (
        (a[:, :, 5] >= np.maximum(a[:, :, 1], a[:, :, 2]) + 0.10)
        & (a[:, :, 5] >= a[:, :, 3] - 0.05)
    ).all()


if __name__ == "__main__":
    for live in (False, True):
        print("streaming", live)
        print("gate", all([panel(b, live) for b in ("rigid", "spring", "slide")]))

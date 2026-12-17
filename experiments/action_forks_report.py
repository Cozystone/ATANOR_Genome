"""Matched audit against the entire previously recorded closed loop."""

import json
from pathlib import Path
import numpy as np


def panel(body):
    def read(name):
        return [json.loads(line) for line in Path(name).read_text().splitlines()]

    ref = read(f"results/trust/transfer_varied_{body}.jsonl")
    rows = read(f"results/action_forks/{body}.jsonl")
    assert len(ref) == len(rows) == 4
    for a, b in zip(ref, rows):
        for key in ("seed", "body", "bank", "rows", "feasible", "time"):
            assert a[key] == b[key], (body, key)
        assert a.get("plant", "rigid") == b.get("plant", "rigid") == body
        stats = np.array(b["forks"])
        actual = np.array(a["rows"])[96:128, 0][:, [0, 2]]
        assert stats.shape == (32, 3, 5)
        np.testing.assert_array_equal(
            stats[:, :, :2], np.repeat(actual[:, None], 3, axis=1)
        )
    n, hit, possible, mixed, rank = (
        np.array([b["forks"] for b in rows]).sum(1).transpose(2, 0, 1)
    )
    assert (mixed > 0).all() and (rank <= mixed).all()
    table = (
        np.array([hit / n, possible / n, (possible - hit) / n, mixed / n, rank / mixed])
        .mean(1)
        .T
    )
    print(body, "actual, one-change ceiling, rescue, mixed, pair accuracy")
    print(table.round(4))
    return (table[:, 2] >= 0.1) & (table[:, 4] < 0.8)


if __name__ == "__main__":
    panel("rigid")
    print("prioritize", panel("slide") & panel("spring"))

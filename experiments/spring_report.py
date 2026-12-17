"""Frozen transfer panel. Four equal-weight seed/gear cells per condition."""

import json
from pathlib import Path
import numpy as np


def read(model, body):
    file = Path(f"results/trust/transfer_{model}_{body}.jsonl")
    records = [json.loads(line) for line in file.read_text().splitlines()]
    assert [(r["seed"], r["body"]) for r in records] == [(1, 0), (1, 1), (2, 0), (2, 1)]
    assert all(
        r["bank"] == 26000
        and r.get("plant", "rigid") == body
        and abs(r["time"] - 134.4) < 1e-6
        for r in records
    )
    x = np.array([r["rows"] for r in records])[:, :, 0]
    possible = np.array([r["feasible"] for r in records])
    assert (x[:, :, 1:] <= possible).all() and (possible <= x[:, :, :1]).all()

    def rate(a, b):
        return x[:, a:b, 2].sum(1) / x[:, a:b, 0].sum(1)

    late = rate(96, 128)
    ceiling = possible[:, 96:128, 1].sum(1) / x[:, 96:128, 0].sum(1)
    panel = np.array([rate(64, 72), late, rate(160, 192), ceiling]).mean(1)
    print(model, body, panel.round(4), "late cells", late.round(4))
    return panel, x[:, :, 0]


if __name__ == "__main__":
    reference = None
    for model in ("old", "context", "within"):
        panel = []
        for body in ("rigid", "spring", "slide"):
            metrics, count = read(model, body)
            if reference is None:
                reference = count
            np.testing.assert_array_equal(reference, count)
            panel.append(metrics)
        rigid, *new = panel
        print(
            "transfer",
            all(
                m[1] >= max(0.75, rigid[1] - 0.05) and m[2] >= 0.90 and m[3] >= 0.95
                for m in new
            ),
        )
        late = np.array(panel)[:, 1]
        if model == "old":
            baseline = late
        else:
            print(
                "advantage",
                late[0] >= baseline[0] - 0.03
                and (late[1:] >= baseline[1:] + 0.05).all(),
            )

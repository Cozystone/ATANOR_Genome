import json
from pathlib import Path
import numpy as np


def panel(body, kind=None):
    def load(file):
        return [json.loads(s) for s in Path(file).read_text().splitlines()]

    base = load(f"results/trust/transfer_varied_{body}.jsonl")
    folder = "contact_feedback" if kind is None else f"learned_contact/{kind}"
    if kind in ("split", "uncentered"):
        folder = f"split_credit/{kind}"
    new = load(f"results/{folder}/{body}.jsonl")
    if kind in ("split", "uncentered"):
        assert all(r["centered"] == (kind == "split") for r in new)
    if kind is not None:
        assert all(row["blind_contact"] == (kind == "blind") for row in new)
    assert len(base) == len(new) == 4
    for a, b in zip(base, new):
        for k in ("bank", "body", "seed", "time"):
            assert a[k] == b[k]
        assert a.get("plant", "rigid") == b.get("plant", "rigid") == body
        assert a["rows"][0] == b["rows"][0]

    def counts(rows):
        x = np.array([r["rows"] for r in rows])[:, :, 0]
        return x[:, :, [0, 2]]

    old, now = map(counts, (base, new))
    audit = np.array([r["calibration"] for r in new])
    assert np.isfinite(audit).all()
    np.testing.assert_array_equal(old[:, :, 0], now[:, :, 0])
    np.testing.assert_array_equal(now[:, :, 0], audit[:, :, 0])

    def rate(x, l, r):
        z = x[:, l:r].sum(1)
        return (z[:, 1:] / z[:, :1]).mean(0)

    data = np.array(
        [
            np.r_[rate(old, l, r), rate(now, l, r), rate(audit, l, r)]
            for l, r in [(64, 72), (96, 128), (160, 192)]
        ]
    )
    print(body, "baseline online changed Brier-before Brier-online")
    print(data.round(5))
    if kind is not None:
        feasible = np.array([row["feasible"] for row in new])[:, 96:128, 1]
        ceiling = (feasible.sum(1) / now[:, 96:128, 0].sum(1)).mean()
        return data, ceiling
    return data[:, 1] - data[:, 0], data[1, 2]


if __name__ == "__main__":
    delta, changes = zip(*(panel(b) for b in ("rigid", "spring", "slide")))
    delta = np.array(delta)
    print(
        "delta",
        delta.round(4),
        "gain gate",
        (delta >= -0.03).all() and (delta[1:, 1] >= 0.05).all(),
        "weak",
        max(changes[1:]) < 0.05,
    )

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
    for model in ("old", "context", "within", "varied", "coverage"):
        panel = []
        for body in ("rigid", "spring", "slide"):
            metrics, count = read(model, body)
            if reference is None:
                reference = count
            np.testing.assert_array_equal(reference, count)
            panel.append(metrics)
        if model == "varied":
            varied_panel = np.array(panel)
        if model == "coverage":
            delta = np.array(panel)[:, :3] - varied_panel[:, :3]
            print(
                "coverage delta",
                delta.round(4),
                "gate",
                (delta >= -0.03).all() and (delta[1:, 1] >= 0.05).all(),
            )
        rigid, *new = panel
        print(
            "transfer",
            all(
                m[1] >= max(0.75, rigid[1] - 0.05) and m[2] >= 0.90 and m[3] >= 0.95
                for m in new
            ),
        )
        late = np.array(panel)[:, 1]
        if model == "context":
            context = late
        if model == "varied":
            print(
                "variation advantage",
                late[0] >= context[0] - 0.03 and (late[1:] >= context[1:] + 0.05).all(),
            )
        if model == "old":
            baseline = late
        else:
            print(
                "advantage",
                late[0] >= baseline[0] - 0.03
                and (late[1:] >= baseline[1:] + 0.05).all(),
            )


def measure(far, pred, sign, hist, hit, error, linear):
    """Read-only summary by parity, the two nonlinearities in the B window."""
    out = []
    for k in range(2):
        mask = far & (np.arange(len(far)) % 2 == k)
        correct = mask & (pred * sign > 0)
        cmd = hist[:, 0]
        moved = mask & (cmd != 0)
        observed = pred * cmd * hist[:, 1] > 0
        distance = abs(error) if linear else abs(np.angle(np.exp(1j * error)))
        out.append(
            [
                int(mask.sum()),
                int(hit[mask].sum()),
                int(correct.sum()),
                int(hit[correct].sum()),
                int(moved.sum()),
                int(observed[moved].sum()),
                float(abs(cmd[mask]).sum()),
                float(distance[mask].sum()),
            ]
        )
    return out


def audit(body):
    rows = [
        json.loads(l)
        for l in Path(f"results/trust/transfer_varied_{body}.jsonl")
        .read_text()
        .splitlines()
    ]
    data = np.array([r["audit"] for r in rows])
    counts = np.array([r["rows"] for r in rows])[:, :, 0]
    np.testing.assert_array_equal(data[:, :, :, :2].sum(2), counts[:, :, [0, 2]])
    for a, b in [(64, 72), (96, 128)]:
        total = data[:, a:b].sum((0, 1))
        for k, (n, h, c, hc, m, o, u, e) in enumerate(total):
            print(
                body,
                a,
                (-0.65, 2.5)[k],
                "hit sign hit|correct moveAgreement |u| endpoint",
                np.round([h / n, c / n, hc / c, o / m, u / n, e / n], 4),
            )


if __name__ == "__main__":
    for body in ("rigid", "spring", "slide"):
        audit(body)


def passive_check(body):
    def records(path):
        return [json.loads(l) for l in Path(path).read_text().splitlines()]

    old = records(f"results/trust/transfer_varied_{body}.jsonl")
    diag = records(f"results/passive_audit/{body}.jsonl")
    assert all(r["privileged"] for r in diag)
    assert len(diag) == len(old) == 4
    for a, b in zip(old, diag):
        for key in ("seed", "body", "bank", "time"):
            assert a[key] == b[key]
        assert a["rows"][0] == b["rows"][0]

    def summary(rows, l, r):
        data = np.array([row["audit"] for row in rows])[:, l:r].sum(1)
        hits = data[:, :, 1]
        n = data[:, :, 0]
        return np.r_[(hits.sum(1) / n.sum(1)).mean(), (hits / n).mean(0)]

    for l, r in ((64, 72), (96, 128)):
        change = summary(diag, l, r) - summary(old, l, r)
        print(body, l, "delta all / negative / positive bend", change.round(4))
    return change[0]


if __name__ == "__main__":
    diffs = [passive_check(body) for body in ("rigid", "spring", "slide")]
    print("prioritize passive correction", diffs[0] >= -0.03 and min(diffs[1:]) >= 0.05)

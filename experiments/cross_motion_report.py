import json
from pathlib import Path
import numpy as np
from .contact_timing_report import panel


def load(folder, body):
    rows = [
        json.loads(s)
        for s in Path(f"results/{folder}/{body}.jsonl").read_text().splitlines()
    ]
    assert [(r["seed"], r["body"]) for r in rows] == [(1, 0), (1, 1), (2, 0), (2, 1)]
    assert all(
        r["bank"] == 39500
        and r.get("plant", "rigid") == body
        and abs(r["time"] - 134.4) < 1e-6
        for r in rows
    )
    return np.array([r["mixed_reaches"] for r in rows])


def audit(body):
    panel(body, "joint_motion")
    a, b = [load(f, body) for f in ("joint_motion", "cross_motion")]
    np.testing.assert_array_equal(
        a[..., [0, 1, 2, 4, 6, 7, 8, 10, 12]], b[..., [0, 1, 5, 4, 6, 7, 11, 10, 12]]
    )
    assert (b[..., 1:7] <= b[..., 7:]).all() and (b[..., 7:] <= b[..., :1]).all()
    for l in (96, 160):

        def rates(x):
            y = x[:, l : l + 32, 0].sum(1)
            return (y[:, 1:7] / y[:, :1]).mean(0)

        joint, base = rates(a)[1:3]
        restored, swapped = rates(b)[1:3]
        print(
            "cross",
            body,
            l,
            np.round([base, restored, swapped, joint], 4),
            base - swapped >= 0.08 and abs(restored - base) <= 0.03,
        )


if __name__ == "__main__":
    for body in ("rigid", "spring", "slide"):
        audit(body)

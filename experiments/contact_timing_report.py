import json
from pathlib import Path
import numpy as np


def panel(body, folder="contact_timing"):
    data = [
        json.loads(line)
        for line in Path(f"results/{folder}/{body}.jsonl").read_text().splitlines()
    ]
    assert [(r["seed"], r["body"]) for r in data] == [(1, 0), (1, 1), (2, 0), (2, 1)]
    assert all(
        r["bank"] == 39500
        and r.get("plant", "rigid") == body
        and abs(r["time"] - 134.4) < 1e-6
        for r in data
    )
    x = np.array([r["mixed_reaches"] for r in data])
    if folder in (
        "joint_motion",
        "composed_motion",
        "online_motion",
        "relative_motion",
        "meta_motion",
    ):
        old = np.array(
            [
                json.loads(line)["mixed_reaches"]
                for line in Path(f"results/contact_timing/{body}.jsonl")
                .read_text()
                .splitlines()
            ]
        )
        np.testing.assert_array_equal(
            x[..., [0, 1, 3, 4, 6, 7, 9, 10, 12]],
            old[..., [0, 1, 2, 4, 6, 7, 8, 10, 12]],
        )
    if folder in ("online_motion", "relative_motion", "meta_motion"):
        warm = 2 if folder == "meta_motion" else 12
        for j in (2, 5):
            np.testing.assert_array_equal(
                x[:, :warm, :, [j, j + 6]], x[:, :warm, :, [3, 9]]
            )
        audit = np.array([r["plastic"] for r in data])
        assert (
            audit.shape == (4, 192 if warm == 2 else 16, 2, 2)
            and np.isfinite(audit).all()
        )
        assert (audit[:, :, 1] > 0).all()
        print("mean update norm", audit[:, -1, 1].mean(0))
    d = np.array([r["timing"] for r in data])
    assert x.shape == (4, 192, 3, 13)
    assert (x[:, :, :2, 0].sum(2) == 128).all()
    np.testing.assert_array_equal(d[:, :, 0, :2, 0], x[:, :, :2, 0])
    np.testing.assert_array_equal(x[:, 1:, 2, 0], x[:, :-1, 0, 0])
    assert (x[:, :, :, 1:7] <= x[:, :, :, 7:]).all() and (
        x[:, :, :, 7:] <= x[:, :, :, :1]
    ).all()
    assert d.shape == (4, 192, 3, 4, 2)
    cnt, total = d.sum((0, 1)).transpose(2, 0, 1)
    print(body, "read hidden/visible write preview/other", (total / cnt).round(3))
    passed = True
    for l, r in [(96, 128), (160, 192)]:
        y = x[:, l:r].sum(1)
        rates = y[:, :, 1:7] / y[:, :, :1]
        h, v, post = rates.mean(0)
        ok = (
            h[1] >= max(h[0], h[2]) + 0.03
            and h[1] >= h[4] + 0.10
            and h[1] >= h[3] - 0.05
            and v[1] >= v[5] - 0.03
        )
        if folder in ("online_motion", "relative_motion", "meta_motion"):
            ok = (
                h[1] >= max(h[2], h[4]) + 0.03
                and h[1] >= h[3] - 0.05
                and v[1] >= v[5] - 0.03
            )
        print(
            l,
            h[:5].round(4),
            v[[1, 5]].round(4),
            "paired vs prior",
            (rates[:, 0, 1] - rates[:, 0, 0]).round(4),
            "adopt",
            ok,
            "recover",
            h[1] >= h[2] - 0.03 and v[1] >= v[5] - 0.03,
        )
        passed &= ok
    return passed


if __name__ == "__main__":
    import sys

    folder = "joint_motion" if "--joint" in sys.argv else "contact_timing"
    if "--composed" in sys.argv:
        folder = "composed_motion"
    if "--online-motion" in sys.argv:
        folder = "online_motion"
    if "--relative-motion" in sys.argv:
        folder = "relative_motion"
    if "--meta-motion" in sys.argv:
        folder = "meta_motion"
    print("pass", all([panel(b, folder) for b in ("rigid", "spring", "slide")]))

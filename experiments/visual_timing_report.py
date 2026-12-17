import json
from pathlib import Path
import numpy as np


def panel(body, four=False):
    data = [
        json.loads(line)
        for line in Path(f"results/visual_timing/{body}.jsonl").read_text().splitlines()
    ]
    assert [(r["seed"], r["body"]) for r in data] == [(1, 0), (1, 1), (2, 0), (2, 1)]
    assert all(
        r["bank"] == 39200
        and r.get("plant", "rigid") == body
        and abs(r["time"] - 134.4) < 1e-6
        for r in data
    )
    x = np.array([r["mixed_reaches"] for r in data])
    d = np.array([r["timing"] for r in data])
    if four:
        ref = x
        extra = [
            json.loads(line)
            for line in Path(f"results/four_looks/{body}.jsonl")
            .read_text()
            .splitlines()
        ]
        for a, b in zip(data, extra):
            for k in ("seed", "body", "time", "bank"):
                assert a[k] == b[k]
            assert a.get("plant", "rigid") == b.get("plant", "rigid")
        x = np.array([r["mixed_reaches"] for r in extra])
        d = np.array([r["timing"] for r in extra])
        np.testing.assert_array_equal(
            x[:, :, :, [0, 1, 4, 6]], ref[:, :, :, [0, 1, 4, 6]]
        )
    assert x.shape == (4, 192, 3, 13)
    assert (x[:, :, :2, 0].sum(2) == 128).all()
    np.testing.assert_array_equal(d[:, :, :2, 0], x[:, :, :2, 0])
    np.testing.assert_array_equal(x[:, 1:, 2, 0], x[:, :-1, 0, 0])
    assert (x[:, :, :, 1:7] <= x[:, :, :, 7:]).all() and (
        x[:, :, :, 7:] <= x[:, :, :, :1]
    ).all()
    print(body, "stale learned donor forced crossed original")
    passed = True
    for l, r in [(96, 128), (160, 192)]:
        y = x[:, l:r].sum(1)
        rates = y[:, :, 1:7] / y[:, :, :1]
        h, v, next_seen = rates.mean(0)
        print(
            l,
            "hidden",
            h[:5].round(4),
            "visible",
            v[[1, 5]].round(4),
            "next",
            next_seen[[1, 5]].round(4),
        )
        print("learned minus forced cells", (rates[:, 0, 1] - rates[:, 0, 3]).round(4))
        if four:
            prior = ref[:, l:r, 0].sum(1)
            gain = h[1] - (prior[:, 2] / prior[:, 0]).mean()
            print("gain", round(gain, 4))
            passed &= gain >= 0.05
        passed &= (
            h[1] >= max(h[0], h[2], h[4]) + 0.10
            and h[1] >= h[3] - 0.05
            and v[1] >= v[5] - 0.03
        )
    cnt, total = d.sum((0, 1)).T
    print("read use/visible, write preview/other", (total / cnt).round(4))
    return passed


if __name__ == "__main__":
    for four in (False, True):
        print(
            "looks",
            4 if four else 2,
            "gate",
            all([panel(body, four) for body in ("rigid", "spring", "slide")]),
        )

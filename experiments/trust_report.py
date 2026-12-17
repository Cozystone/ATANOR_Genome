from pathlib import Path
import numpy as np
import json


def report(path):
    rows = list(map(json.loads, Path(path).read_text().splitlines()))
    assert len(rows) == len({(r["seed"], r["body"]) for r in rows}) == 4
    x = np.array([r["rows"] for r in rows])
    assert x.shape == (4, 192, 3, 7)
    assert np.array_equal(x[:, :, 0], x[:, :, 1] + x[:, :, 2])
    for j in (1, 2):
        assert np.array_equal(x[:, :64, :, 1:3], x[:, :64, :, 1 + 2 * j : 3 + 2 * j])

    def rate(a, b, mask=0):
        z = x[:, a:b, mask].sum(1)
        return (z[:, 1:] / z[:, :1]).mean(0).reshape(3, 2)

    def gains(a, b, mask=0):
        v = rate(a, b, mask)
        return v[:, 1] - v[:, 0]

    print(path)
    for a, b in [(32, 64), (64, 72), (96, 128), (128, 136), (160, 192)]:
        print(a, b, rate(a, b).flatten().round(4))
    early = gains(64, 72)
    partial = [rate(64, 72, m)[2] for m in (1, 2)]
    print("partial changed and unchanged", np.round(partial, 4))
    print(
        "pass",
        bool(
            early[0] >= 0.15
            and early[1] >= -0.05
            and gains(64, 72, 1)[2] >= 0.05
            and gains(64, 72, 2)[2] >= -0.05
            and all(
                gains(a, b).min() >= -0.03
                for a, b in [(32, 64), (96, 128), (128, 136), (160, 192)]
            )
        ),
    )


if __name__ == "__main__":
    for path in sorted(Path("results/trust").glob("*.jsonl")):
        report(path)

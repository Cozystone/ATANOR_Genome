"""Equal weight per controller seed and actuator gear, no feasibility filtering."""

import json
from pathlib import Path
import numpy as np


def panel(body):
    def read(folder):
        return [
            json.loads(line)
            for line in Path(f"results/{folder}/{body}.jsonl").read_text().splitlines()
        ]

    runs = read("mixed_reach")
    ref = read("hidden_reference")
    assert len(runs) == len(ref) == 4
    for a, b in zip(runs, ref):
        for key in ("seed", "body", "bank", "time"):
            assert a[key] == b[key]
        assert a.get("plant", "rigid") == b.get("plant", "rigid") == body
        np.testing.assert_array_equal(
            np.array(a["rows"])[:, :, [0, 6]], np.array(b["rows"])[:, :, [0, 2]]
        )
        np.testing.assert_array_equal(
            np.array(a["feasible"])[:, 5], np.array(b["feasible"])[:, 1]
        )
    x = np.array([r["mixed_reaches"] for r in runs])
    assert x.shape == (4, 192, 3, 13)
    assert (x[:, :, 0, 0] + x[:, :, 1, 0] == 128).all()
    assert (x[:, 2:, 0, 0] == 32).all()
    assert (x[:, :, 2, 0][:, 1:] == x[:, :-1, 0, 0]).all()
    assert (x[:, :, :, 1:7] <= x[:, :, :, 7:]).all() and (
        x[:, :, :, 7:] <= x[:, :, :, :1]
    ).all()
    passed = True
    print(body, "stale single shuffled fresh transport original")
    for l, r in ((96, 128), (160, 192)):
        z = x[:, l:r].sum(1)
        rates = z[:, :, 1:] / z[:, :, :1]
        hidden, visible, next_visible = rates.mean(0)
        print(l, "hidden", hidden[:5].round(4), "possible", hidden[6:11].round(4))
        print("visible", visible[:6].round(4), "next", next_visible[:6].round(4))
        print("cell gains over stale", (rates[:, 0, 1] - rates[:, 0, 0]).round(4))
        passed &= (
            hidden[1] >= max(hidden[0], hidden[2]) + 0.10
            and hidden[1] >= hidden[3] - 0.05
            and visible[1] >= visible[5] - 0.03
        )
    return passed


if __name__ == "__main__":
    print("gate", all([panel(b) for b in ("rigid", "spring", "slide")]))

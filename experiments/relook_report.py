"""No filtering by reachability. Report complete matched physical trials."""

import json
import numpy as np
from pathlib import Path


def panel(body):
    def load(path):
        return [json.loads(s) for s in Path(path).read_text().splitlines()]

    live = load(f"results/relook/{body}.jsonl")
    ref = load(f"results/trust/transfer_varied_{body}.jsonl")
    assert len(live) == len(ref) == 4
    for a, b in zip(live, ref):
        for k in ("time", "seed", "body", "bank", "rows", "feasible"):
            assert a[k] == b[k], (body, k)
        assert a.get("plant", "rigid") == b.get("plant", "rigid") == body
    x = np.array([r["relooks"] for r in live])
    assert x.shape == (4, 64, 8) and (x[:, :, 0] == 128).all()
    assert (x[:, :, 2] <= x[:, :, 1]).all()
    n, possible, both, hit, stale, cross, refresh, original = (
        x.reshape(4, 2, 32, 8).sum(2).transpose(2, 0, 1)
    )
    tab = (
        np.array([possible, both, hit / 2, stale / 2, cross / 2, refresh, original]) / n
    )
    print(body, "feasible both marginal stale crossed refresh original")
    print(tab.mean(1).T.round(4))
    return all(
        b >= 0.5 and h >= max(s, c) + 0.15 and r >= o - 0.03
        for _, b, h, s, c, r, o in tab.mean(1).T
    )


if __name__ == "__main__":
    print("pass", all([panel(body) for body in ("rigid", "spring", "slide")]))

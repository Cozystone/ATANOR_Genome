"""One command changes, then all lanes resume natural action."""

from pathlib import Path
import json, sys
import numpy as np
import torch as t
from .modulate_run import run


class Fork:
    def __init__(self, at):
        self.at = at
        self.rows = []

    def before(self, i, u, arm, state, ctx):
        if i != self.at:
            return
        for x in (arm, state, ctx, u):
            for lane in (1, 2, 3):
                np.testing.assert_array_equal(x[:512], x[512 * lane : 512 * (lane + 1)])
        self.choice = u[:512].flatten().numpy().astype(int).copy()
        u[512:2048] = t.arange(-1, 2).repeat_interleave(512)[:, None]

    def after(self, i, hits, u):
        if i < self.at:
            return
        for x in (hits, u.numpy()):
            a = x.reshape(5, 512)
            np.testing.assert_array_equal(a[0], a[self.choice + 2, np.arange(512)])
        self.rows.append(hits.reshape(5, 512)[1:4].copy())

    def summarize(self):
        a = np.stack(self.rows).astype(float)
        d = (a[:, 0] + a[:, 2]) / 2 - a[:, 1]
        return [
            [
                int(mask.sum()),
                *[float(x[:, mask].sum()) for x in (d[:1], d[1:8], d[8:64])],
            ]
            for mask in (self.choice == 0, self.choice != 0)
        ]


def trial(seed, gear, at):
    f = Fork(at)
    data = run(seed, gear, "own_pair", fork=f)
    base = json.loads(Path(f"results/own_pair/{seed}_{gear}.json").read_text())
    for key in ("hits", "weights", "probes"):
        np.testing.assert_array_equal(
            np.array(data[key])[:, 0], np.array(base[key])[:, 0]
        )
    record = dict(rows=f.summarize(), probes=data["probes"][1] if at == 64 else None)
    folder = Path("results/horizon")
    folder.mkdir(exist_ok=True)
    (folder / f"{seed}_{gear}_{at}.json").write_text(json.dumps(record))
    print(seed, gear, at, record, flush=True)


if __name__ == "__main__":
    for seed in (1, 2):
        for gear in (0, 1):
            trial(seed, gear, int(sys.argv[1]))

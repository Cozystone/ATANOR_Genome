"""Paired first sample, matched world and store. Branch only the neural feedback."""

import sys, json
from pathlib import Path
import torch as t
from .parallel_bodily import Temporal, life


class Recorder:
    def __init__(self, mask):
        self.mask = mask
        self.k = None
        self.actions = []
        self.log = []

    def __call__(self, w, offset, changes, h, i):
        self.log = w._log
        self.actions.append(i)
        if self.k is not None:
            return
        for event in w._log[offset:]:
            if event["type"] == "bud":
                self.k = event["k"]
                self.index = len(self.actions)
                self.snapshot = (
                    h.clone(),
                    w.data.qpos.copy(),
                    w.data.qvel.copy(),
                    w._h.store,
                )
                self.tick = event["tick"]
                if self.mask:
                    j = self.tick - w._h.tick + len(changes) - 1
                    assert 0 <= j < len(changes)
                    changes[
                        j
                    ] = (
                        -0.004
                    )  # evaluator replaces only this tick by ordinary world drain
                return

    def outcome(self):
        return next(
            (
                1 if e["change"] > 0 else -1
                for e in self.log
                if e["type"] == "fruit" and e["k"] == self.k
            ),
            0,
        )


def run(seed, live, name="temporal_body"):
    m = Temporal(seed)
    m.load_state_dict(t.load(f"runs/{name}_{seed}.pt", weights_only=True))
    rows = []
    for i in range(64):
        a, b = Recorder(False), Recorder(True)
        life(m, 720500 + i, "volatile", variable=True, sensory=a, live=live and i == 0)
        if a.k is None:
            rows.append(None)
            continue
        life(m, 720500 + i, "volatile", variable=True, sensory=b)
        assert (a.k, a.tick, a.index) == (b.k, b.tick, b.index)
        assert a.actions[: a.index] == b.actions[: b.index]
        for x, y in zip(a.snapshot, b.snapshot):
            t.testing.assert_close(x, y, rtol=0, atol=0)
        rows.append(
            [
                a.outcome(),
                b.outcome(),
                a.actions[a.index : a.index + 1] != b.actions[b.index : b.index + 1],
            ]
        )
    folder = Path(
        "results/taste_pair" if name == "temporal_body" else f"results/{name}_pair"
    )
    folder.mkdir(exist_ok=True)
    (folder / f"{seed}.json").write_text(json.dumps(rows))
    print(
        seed,
        sum(r is not None for r in rows),
        [sum(r[j] == 1 for r in rows if r) for j in range(3)],
    )


if __name__ == "__main__":
    run(int(sys.argv[1]), "--live" in sys.argv)

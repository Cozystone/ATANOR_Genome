"""Replay failed checked branches on forks, without mutating the scorer."""

import sys, json
from pathlib import Path
import torch as t
from .false_taste import model, episode, act


def trace(m, w, h):
    w = w.fork()
    while w._h.phase == "gap" and not w._h.over:
        update, _, _ = act(m, w, h)
        h = update()
    k = w._h.k
    rows = []
    while not w._h.over and w._h.k == k:
        audit = []
        update, events, _ = act(m, w, h, audit=audit)
        _, a, near, d, _ = audit[0]
        rows.append([a, near, len(d), w._h.store, [e["type"] for e in events]])
        h = update()
    return rows


if __name__ == "__main__":
    t.set_num_threads(1)
    arm, seed, start = sys.argv[1:]
    m = model(int(seed), arm)
    for r in json.loads(
        Path(f"results/decision/{arm}_{seed}_{start}.json").read_text()
    ):
        if r.get("conflict") in ([True, 0], [True, -1]):
            row = episode(m, r["start"], probe=trace)
            assert row["conflict"] == r["conflict"]
            print(row["start"], row["cost_pair"])

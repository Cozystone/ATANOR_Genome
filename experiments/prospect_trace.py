"""Same-history interventions. The observer alone reads contacts."""

import copy, json, sys
from pathlib import Path
import numpy as np
from .stream_prospect import Context, Further, Aligned
from .stream_live import load
from .contact_stream import observe
from .contact_world.world import ContactWorld


def restore(seed, kind):
    path = f"runs/{kind}_prospect_{seed}.npz"
    m = (Aligned if kind == "aligned" else Further if kind == "further" else Context)(
        load(path)
    )
    with np.load(path) as p:
        for k in ("s", "ss", "mass"):
            setattr(m, k, p[k])
        if kind == "further":
            m.future, m.metric = p["future"], p["metric"]
        m.map, m.p = p["assoc"], p["inverse"]
    return m


def step(m, w, x):
    n = len(w._log)
    u = m.decide(x)
    s, b, done = w.step(u)
    y = observe(s, b)
    if not done and not getattr(m, "lock", False):
        m.update(x, u, y)
    return y, [e for e in w._log[n:] if e["type"] in ("bud", "fruit")]


def branch(m, w, x, d):
    m = copy.deepcopy(m)
    w = w.fork()
    m.h *= d
    while not w._h.over:
        x, events = step(m, w, x)
        for e in events:
            if e["type"] == "fruit":
                return 1 if e["change"] > 0 else -1
    return 0


def trial(seed, start, n, mode):
    kind = "further" if mode.startswith("far_") else "context"
    if mode.startswith("aligned_"):
        kind = "aligned"
    label = mode
    mode = mode.removeprefix("far_").removeprefix("aligned_")
    m = restore(seed, kind)
    w = ContactWorld()
    rows = []
    if mode == "frozen":
        m.lock = True
    if mode == "near":
        m.no_future = True
    if mode == "shuffle":
        m.mode = "scrambled"
    if mode == "random":
        m.mode = "random"
    for i in range(start, start + n):
        s, b, _ = w.reset(i)
        x = observe(s, b)
        m.h.fill(0)
        m.elig = None
        m.previous = None
        probe = None
        while not w._h.over:
            x, events = step(m, w, x)
            if probe is None and events and mode == "own":
                e = events[0]
                probe = [
                    e["type"],
                    e["change"],
                    *[branch(m, w, x, d) for d in (1, 0, -1)],
                ]
        fruit = [e for e in w._log if e["type"] == "fruit"]
        if probe:
            candidates = [e for e in w._log if e["type"] in ("fruit", "bud")]
            second = next((e for e in candidates[1:] if e["type"] == "fruit"), None)
            assert probe[2] == (0 if not second else int(np.sign(second["change"])))
        rows.append(
            [
                w._h.tick,
                sum(e["change"] > 0 for e in fruit),
                sum(e["change"] < 0 for e in fruit),
                sum(e["type"] == "bud" for e in w._log),
                int(w._h.dead),
                probe,
            ]
        )
    Path(f"results/prospect/trace_{label}_{seed}_{start}.json").write_text(
        json.dumps(rows)
    )
    print(
        seed,
        mode,
        np.sum([r[:5] for r in rows], 0),
        np.sum([r[-1][2:] for r in rows if r[-1]], 0),
        flush=True,
    )


if __name__ == "__main__":
    trial(int(sys.argv[1]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[2])

"""Same-history geometry interventions. Agent sees only normal sensory channels."""

import math, sys, json
from functools import lru_cache
from pathlib import Path
import torch as t
from .false_taste import act, episode, model, read
from .contact_world.world import APART
from .free_repeat import restore
from .persistent_contact import traces
from .false_report import score


@lru_cache(None)
def angles():
    return traces()[:, -1, 0].tolist()


def paired(m, w, h):
    f = w.fork()
    while not f._h.over and f._h.phase == "gap":
        update, events, _ = act(m, f, h)
        if events:
            return None
        h = update()
    if f._h.over:
        return None
    q = f.data.qpos[0]
    fruit = [f._h.place[k] for k in ("x", "y")]
    options = sorted(
        (abs(d), d)
        for d in angles()
        if abs(d) >= APART
        and all(abs(math.remainder(q + d - a, 2 * math.pi)) >= APART for a in fruit)
    )
    if not options or options[0][0] == options[-1][0]:
        return None
    pairs = []
    for distance, d in [options[0], options[-1]]:
        branch = f.fork()
        restore(branch, q + d)
        pairs.append(
            [distance, read(m, branch.fork(), h), read(m, branch.fork(flip=True), h)]
        )
    return pairs


def report(rows):
    pairs = [r["cost_pair"] for r in rows if r.get("cost_pair")]

    def counts(j):
        v = [p[j] for p in pairs]
        return [
            sum(b[0] for _, b, c in v),
            sum(b == [False, 1] for _, b, c in v),
            sum(b == c == [True, 1] for _, b, c in v),
        ]

    return len(pairs), counts(0), counts(1)


if __name__ == "__main__":
    t.set_num_threads(1)
    out = Path("results/decision")
    out.mkdir(exist_ok=True, parents=True)
    arm = sys.argv[1]
    for seed in (1, 2):
        m = model(seed, arm)
        for start in map(int, sys.argv[2:]):
            rows = [episode(m, i, probe=paired) for i in range(start, start + 64)]
            print(arm, seed, start, score(rows), report(rows), flush=True)
            (out / f"{arm}_{seed}_{start}.json").write_text(json.dumps(rows))

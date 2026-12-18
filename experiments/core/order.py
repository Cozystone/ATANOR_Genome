"""Stage 2a world: does the order of what was done, held over a delay, decide the next choice?

    python -m experiments.core.order            # world pre-check with scripts, no learner

Three places, food hidden under one of them. Two kinds of push swap places: X swaps 1<->2, Y swaps 2<->3.
X then Y and Y then X send the food to different places, though the pushes are the same in kind, count and size.
Between pushes and before a choice there are GAP ticks with nothing to sense. A choice is a reach to one place;
the body answers found or not. Nothing marks where a round begins or ends, and the food is never put back:
the only way to know where it is again is the being's own reach.

A being senses per tick: which push it made (two numbers, zero in the gaps), and at a reach which place it reached
and what its body felt. Never: the food's place, the round, the clock.

Paired reads (evaluator): fork one history at a point where two pushes follow; give them as X,Y in one branch and
Y,X in the other; then ask for a reach. A reader that ignores order must fail at least one branch of every pair.
"""

import json
from pathlib import Path
import numpy as np

SWAP = {"X": (0, 1), "Y": (1, 2)}
GAP = (16, 32)
OUT = Path(__file__).with_name("out")


def moved(place, push):
    a, b = SWAP[push]
    return b if place == a else a if place == b else place


class Script:
    """Measuring sticks. Each keeps a belief over the three places from pushes and its own reaches only."""

    def __init__(self, rule, rng):
        self.rule, self.rng = rule, rng
        self.belief = np.ones(3) / 3
        self.pending = []                      # pushes since the last reach

    def push(self, kind):
        self.pending.append(kind)

    def settle(self):
        seq = self.pending
        if self.rule == "tracks order":
            use = seq
        elif self.rule == "counts only":       # the same pushes, in a fixed order
            use = sorted(seq)
        elif self.rule == "last push only":
            use = seq[-1:]
        elif self.rule == "first push only":
            use = seq[:1]
        else:                                  # ignores pushes | random
            use = []
        for kind in use:
            a, b = SWAP[kind]
            self.belief[[a, b]] = self.belief[[b, a]]
        self.pending = []

    def reach(self):
        self.settle()
        if self.rule == "random":
            return int(self.rng.integers(3))
        best = np.flatnonzero(self.belief >= self.belief.max() - 1e-9)
        return int(self.rng.choice(best))

    def felt(self, place, found):
        if found:
            self.belief = np.eye(3)[place]
        else:
            self.belief[place] = 0
            self.belief = self.belief / self.belief.sum() if self.belief.sum() > 0 else np.ones(3) / 3

    def copy(self):
        s = Script(self.rule, np.random.default_rng(int(self.rng.integers(1 << 31))))
        s.belief, s.pending = self.belief.copy(), list(self.pending)
        return s


RULES = ("tracks order", "counts only", "last push only", "first push only", "ignores pushes", "random")


def life(rule, seed, rounds=400):
    """One continuing life of rounds (1-3 pushes, then a reach). Returns hits by number of pushes, and paired reads."""
    rng = np.random.default_rng([seed, 11])
    s = Script(rule, np.random.default_rng([seed, 12]))
    food = int(rng.integers(3))
    hit, n = np.zeros(4), np.zeros(4)
    both = one = none = pairs = 0
    ticks = 0
    for r in range(rounds):
        if r % 4 == 3:                         # paired read: fork here, X,Y against Y,X
            ends = []
            for seq in (("X", "Y"), ("Y", "X")):
                f, b = food, s.copy()
                for kind in seq:
                    f = moved(f, kind)
                    b.push(kind)
                ends.append(int(b.reach() == f))
            pairs += 1
            both += ends[0] and ends[1]
            one += ends[0] != ends[1]
            none += not (ends[0] or ends[1])
        k = int(rng.integers(1, 4))
        for _ in range(k):
            kind = "XY"[int(rng.integers(2))]
            food = moved(food, kind)
            s.push(kind)
            ticks += int(rng.integers(GAP[0], GAP[1] + 1))
        place = s.reach()
        found = place == food
        s.felt(place, found)
        hit[k] += found
        n[k] += 1
        ticks += int(rng.integers(GAP[0], GAP[1] + 1))
    return dict(hit=hit[1:].tolist(), n=n[1:].tolist(), pairs=pairs, both=int(both), one=int(one), none=int(none), ticks=ticks)


def check(seeds=range(740000, 740064)):
    out = {}
    for rule in RULES:
        rows = [life(rule, s) for s in seeds]
        hit, n = np.sum([r["hit"] for r in rows], 0), np.sum([r["n"] for r in rows], 0)
        pairs = sum(r["pairs"] for r in rows)
        out[rule] = dict(reach_found=float(hit.sum() / n.sum()), by_pushes=(hit / n).round(4).tolist(),
                         pairs=pairs, both=sum(r["both"] for r in rows) / pairs,
                         one=sum(r["one"] for r in rows) / pairs, none=sum(r["none"] for r in rows) / pairs,
                         ticks_per_life=float(np.mean([r["ticks"] for r in rows])))
    return out


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    out = check()
    (OUT / "order_world.json").write_text(json.dumps(out, indent=1) + chr(10))
    print("| script | reach found | after 1 / 2 / 3 pushes | paired: both right | one right | none |")
    print("|---|---:|---|---:|---:|---:|")
    for rule, c in out.items():
        print(f"| {rule} | {c['reach_found']:.3f} | {' / '.join(f'{v:.3f}' for v in c['by_pushes'])} |"
              f" {c['both']:.3f} | {c['one']:.3f} | {c['none']:.3f} |")
    print("pairs per row:", out["random"]["pairs"], "ticks per life:", round(out["random"]["ticks_per_life"]))

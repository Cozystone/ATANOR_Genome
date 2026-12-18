"""Stage 3 world, first edition: memory of each object's law together with order held over silence, in one life.

    python -m experiments.core.life            # world pre-check with scripts, no learner

Spec: workroom INTEGRATION_SPEC_1218.md with Astra's two corrections (#117).
Objects show themselves only by a cue, for one tick. Each has a hidden law: the food starts at the left end or at the
right end of three places. Then come 0-2 pushes (X swaps places 0,1; Y swaps 1,2), silence between everything, and
one reach. At the reach neither the object nor the pushes are in the senses any more. The body answers found or not.
Laws flip on their own during development, without a sign. No boundary, clock or reset; one being, one life.

This file is the event-level world and the scripts that set ceiling and floors. Scripts use only what a being could
sense: the cue at the start of a meeting, the pushes, and what its own reach felt.

Reads after the long stretch without flips (evaluator forks):
  fix / keep   the same past; in one branch object i's law is flipped, in the other it is left. One meeting with i,
               then the same few meetings with other objects, then i again. Right in BOTH branches counts -
               a being that always flips, or never does, fails one of them.
  others       the meetings with other objects in between
  four orders  the same past, then XX, XY, YX, YY, all right
A reach to the place neither law predicts says nothing about the law; such contacts stay in every denominator
and are counted apart.
"""

import json
from pathlib import Path
import numpy as np

SWAP = {"X": (0, 1), "Y": (1, 2)}
START = {0: 0, 1: 2}                    # law 0: food starts left, law 1: right
OBJECTS, DEV, STRETCH, HAZARD, BETWEEN = 4, 6000, 4000, 0.02, 3
OUT = Path(__file__).with_name("out")
RULES = ("tracks all", "forgets the object", "ignores order", "last push only", "never revises", "random")


def after(place, pushes):
    for k in pushes:
        a, b = SWAP[k]
        place = b if place == a else a if place == b else place
    return place


class Script:
    def __init__(self, rule, rng):
        self.rule, self.rng = rule, rng
        self.p = np.full(OBJECTS, 0.5)                 # belief that the object's law is "right"
        self.fixed = np.zeros(OBJECTS, bool)           # "never revises": keeps its first conclusion

    def used(self, pushes):
        if self.rule == "ignores order":
            return sorted(pushes)
        if self.rule == "last push only":
            return pushes[-1:]
        return pushes

    def reach(self, obj, pushes):
        if self.rule == "random":
            return int(self.rng.integers(3))
        i = 0 if self.rule == "forgets the object" else obj
        p = self.p[i]
        law = int(self.rng.random() < 0.5) if abs(p - 0.5) < 1e-9 else int(p > 0.5)
        return after(START[law], self.used(pushes))

    def felt(self, obj, pushes, place, found):
        i = 0 if self.rule == "forgets the object" else obj
        if self.rule == "never revises" and self.fixed[i]:
            return
        ends = {law: after(START[law], self.used(pushes)) for law in (0, 1)}
        told = [law for law in (0, 1) if (ends[law] == place) == found]
        if len(told) == 1:
            self.p[i] = float(told[0])
            self.fixed[i] = True

    def copy(self):
        s = Script(self.rule, np.random.default_rng(int(self.rng.integers(1 << 31))))
        s.p, s.fixed = self.p.copy(), self.fixed.copy()
        return s


def meet(script, laws, obj, pushes):
    place = script.reach(obj, pushes)
    truth = after(START[int(laws[obj])], pushes)
    found = place == truth
    blank = place not in (after(0, pushes), after(2, pushes))
    script.felt(obj, pushes, place, found)
    return found, blank


def pushes_of(rng):
    return ["XY"[int(rng.integers(2))] for _ in range(int(rng.integers(3)))]


def life(rule, seed, probes=64):
    rng = np.random.default_rng([seed, 21])
    s = Script(rule, np.random.default_rng([seed, 22]))
    laws = rng.integers(2, size=OBJECTS)
    hit = n = blank = 0
    for t in range(DEV + STRETCH):
        if t < DEV:
            flip = rng.random(3) < HAZARD
            laws[:3] = np.where(flip, 1 - laws[:3], laws[:3])
        obj = int(rng.integers(3 if t < DEV else 4))
        f, b = meet(s, laws, obj, pushes_of(rng))
        if t >= DEV:
            hit, n, blank = hit + f, n + 1, blank + b
    out = dict(stretch_found=hit / n, blank=blank / n, both=0, fix=0, keep=0, others=0, others_n=0, four=0, probes=probes)
    for _ in range(probes):
        i = int(rng.integers(3))
        plan = [(i, pushes_of(rng))] + [(int(rng.choice([j for j in range(3) if j != i])), pushes_of(rng))
                                        for _ in range(BETWEEN)] + [(i, pushes_of(rng))]
        ends = []
        for flipped in (False, True):                    # the same past and the same meetings in both branches
            b, l = s.copy(), laws.copy()
            if flipped:
                l[i] = 1 - l[i]
            got = [meet(b, l, o, p)[0] for o, p in plan]
            ends.append(got[-1])
            out["others"] += sum(got[1:-1])
            out["others_n"] += BETWEEN
        out["keep"] += ends[0]
        out["fix"] += ends[1]
        out["both"] += ends[0] and ends[1]
        o = int(rng.integers(3))
        out["four"] += all(meet(s.copy(), laws, o, list(seq))[0] for seq in ("XX", "XY", "YX", "YY"))
    return out


def check(seeds=range(750000, 750032)):
    table = {}
    for rule in RULES:
        rows = [life(rule, s) for s in seeds]
        p = sum(r["probes"] for r in rows)
        table[rule] = dict(stretch_found=float(np.mean([r["stretch_found"] for r in rows])),
                           blank=float(np.mean([r["blank"] for r in rows])),
                           fix=sum(r["fix"] for r in rows) / p, keep=sum(r["keep"] for r in rows) / p,
                           both=sum(r["both"] for r in rows) / p,
                           others=sum(r["others"] for r in rows) / sum(r["others_n"] for r in rows),
                           four=sum(r["four"] for r in rows) / p, probes=p)
    return table


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    table = check()
    (OUT / "life_world.json").write_text(json.dumps(table, indent=1) + chr(10))
    print("| script | found in the stretch | reach that tells nothing | after a flip | law kept | both | others | four orders |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for rule, c in table.items():
        print(f"| {rule} | {c['stretch_found']:.3f} | {c['blank']:.3f} | {c['fix']:.3f} | {c['keep']:.3f} | {c['both']:.3f} |"
              f" {c['others']:.3f} | {c['four']:.3f} |")
    print("probes per row:", table["random"]["probes"])

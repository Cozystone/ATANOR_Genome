"""Evaluator side of the social world: scripts that measure the world, and tallies. Never give this to a learner.

The scripts are measuring sticks, not behaviour for a being. All but the oracle are fed exactly what a learner gets,
(sense, body), and nothing else. Each one uses a different part of what could be seen, so the tables show which part
the world pays for:
  read            which kind the other took and whether its glow swelled or dimmed -> the kind that feeds
  read, checked   the same, but kept only while it keeps agreeing with the script's own meals; else its own last meal
  follow          the kind the other took, whatever happened to it
  avoid           the other kind, whatever happened
  bright          follow if the other's glow was ever high in absolute terms, else avoid (no before/after comparison)
  last scene      uses only the last frame of the watch
  place           goes to where on the circle the other ate
  own last meal   never uses the other
  nearest, coin, idle, random torque
"""

import math
import numpy as np
from .world import SocialWorld, DRAIN, GAP, BINS, CENTRES, OTHER_AT, opposite, wrap

KP, KD = 4.0, 1.2
STEP = float(CENTRES[1] - CENTRES[0])
RULES = ("read", "read, checked", "read only", "follow", "avoid", "bright", "last scene", "place", "own last meal",
         "nearest", "coin", "idle", "random torque")


def bumps(v, floor):
    """Bumps on one retina row as (angle from the arm, width, height)."""
    lv = np.log(np.maximum(v.astype(float), 1e-12))
    out = []
    for i in range(BINS):
        a, b, c = lv[i - 1], lv[i], lv[(i + 1) % BINS]
        if b > math.log(floor) and b >= a and b > c:
            curve = a - 2 * b + c
            if curve < 0:
                out.append((wrap(CENTRES[i] + 0.5 * (a - c) / curve * STEP), STEP / math.sqrt(-curve),
                            math.exp(b - (a - c) ** 2 / (8 * curve))))
    return out


def see(sense):
    """What is on the retina: near fruits, far fruits (the narrow ones) and the other's tip as (angle, glow)."""
    near, far = {}, {}
    for ch, kind in ((0, "x"), (1, "y")):
        found = bumps(sense[ch * BINS:(ch + 1) * BINS], 0.2)
        if found:
            at, width, _ = max(found, key=lambda f: f[2])
            (far if width < 0.13 else near)[kind] = at
    found = bumps(sense[OTHER_AT:], 0.02)
    other = max(found, key=lambda f: f[2]) if found else None
    return near, far, (other[0], other[2]) if other else None


class Sensed:
    def __init__(self, rule):
        assert rule in RULES
        self.rule, self.name = rule, rule

    def begin(self, seed):
        self.rng = np.random.default_rng([int(seed), 97])
        self.own = None          # the kind its own last meal says feeds
        self.target = None       # the kind it is going for in this own round
        self.choosing = False
        self.rec = None          # what it saw in the last watch
        self.watching = False
        self.said = None         # what reading said for this round
        self.hits = []           # did reading agree with its own meal?
        self.reads = []          # per own round: (kind taken, +1 / -1) as read from the senses, or None

    def read(self):
        r = self.rec
        if r and r["taken"] and abs(r["dev"]) > 0.1:
            return r["taken"] if r["dev"] > 0 else opposite(r["taken"])
        return None

    def choose(self, near, q):
        r, pick = self.rec, ("x", "y")[int(self.rng.integers(2))]
        taken = r["taken"] if r else None
        fallback = self.own or pick
        self.said = self.read()
        self.reads.append((taken, 1 if r["dev"] > 0 else -1) if self.said else None)
        rule = self.rule
        if rule == "read":
            return self.said or fallback
        if rule == "read only":
            return self.said or pick
        if rule == "read, checked":
            trusted = len(self.hits) >= 4 and np.mean(self.hits[-8:]) >= 0.65
            return self.said if self.said and trusted else fallback
        if rule == "follow":
            return taken or fallback
        if rule == "avoid":
            return opposite(taken) if taken else fallback
        if rule == "bright":
            return (taken if r["peak"] > 0.775 else opposite(taken)) if taken else fallback
        if rule == "last scene":
            return (taken if r["last"] > 0.65 else opposite(taken)) if taken else fallback
        if rule == "place":
            if r and r["where"] is not None:
                return min(near, key=lambda n: abs(wrap(q + near[n] - r["where"])))
            return fallback
        if rule == "own last meal":
            return fallback
        if rule == "nearest":
            return min(near, key=lambda n: abs(near[n]))
        if rule == "coin":
            return pick
        return None

    def act(self, sense, body):
        if self.rule == "random torque":
            return float(self.rng.uniform(-1, 1))
        felt = float(body[1]) + DRAIN                     # body change beyond the steady drain
        if abs(felt) > 1e-5 and self.target:
            self.own = self.target if felt > 0 else opposite(self.target)
            if self.said:
                self.hits.append(self.said == self.own)
        near, far, other = see(sense)
        q = math.atan2(float(sense[2 * BINS + 1]), float(sense[2 * BINS + 2]))
        speed = float(sense[2 * BINS + 3]) * 4
        if far or other:
            if not self.watching:
                self.watching = True
                self.rec = dict(seen={}, taken=None, where=None, base=None, dev=0.0, peak=0.0, last=0.0)
            r = self.rec
            for kind, at in far.items():
                r["seen"][kind] = q + at
            if other:
                glow = other[1]
                if r["base"] is None:
                    r["base"] = glow
                if abs(glow - r["base"]) > abs(r["dev"]):
                    r["dev"] = glow - r["base"]
                r["peak"], r["last"] = max(r["peak"], glow), glow
                gone = [k for k in r["seen"] if k not in far]
                if gone and r["taken"] is None:
                    r["taken"], r["where"] = gone[0], r["seen"][gone[0]]
        else:
            self.watching = False
        if not near:
            self.target, self.choosing = None, False
            return float(np.clip(-KD * speed, -1, 1))
        if not self.choosing:
            self.choosing = True
            self.target = self.choose(near, q)
            self.rec = None
        if self.target not in near:
            return float(np.clip(-KD * speed, -1, 1))
        return float(np.clip(KP * near[self.target] - KD * speed, -1, 1))


class Oracle:
    """Reads the hidden law. An upper bound nothing honest can pass."""
    name = "oracle (truth)"

    def begin(self, seed):
        self.world = None

    def act(self, sense, body):
        h, d = self.world._h, self.world.data
        kind = "x" if h.x_good else "y"
        if kind not in h.near:
            return float(np.clip(-KD * d.qvel[0], -1, 1))
        return float(np.clip(KP * wrap(h.near[kind] - d.qpos[0]) - KD * d.qvel[0], -1, 1))


def live(script, seed, regime, keep=False):
    """One whole life under a script. Returns the world (and the commands when keep is set)."""
    world = SocialWorld(regime)
    out = world.reset(seed)
    script.begin(seed)
    script.world = world if isinstance(script, Oracle) else None
    commands = []
    while not out[2]:
        u = script.act(out[0], out[1])
        if keep:
            commands.append(u)
        out = world.step(u)
    return (world, commands) if keep else world


def lead(seed, regime, after=300, rule="read"):
    """Live under a senses-only script up to the first gap after `after` ticks whose episode will have the other.
    Returns (world, script, last output) for forking, or None if the life ended first."""
    world = SocialWorld(regime)
    out = world.reset(seed)
    script = Sensed(rule)
    script.begin(seed)
    while not out[2]:
        h = world._h
        if h.tick > after and h.phase == "gap" and h.left == GAP and world._present(h.k):
            return world, script, out
        out = world.step(script.act(out[0], out[1]))
    return None


def tally(world):
    """Counts for one life from its hidden log. Every episode that began is in a denominator; nothing after death exists.

    shown    episodes in which the other took a fruit in view (its body may or may not have answered)
    unshown  all other episodes: no other, or it did not get there
    """
    eps = {}
    c = dict(lives=1, died=0, ticks=world._h.tick, episodes=0, good=0, bad=0, timeout=0, unfinished=0, gained=0.0,
             shown=0, shown_good=0, shown_bad=0, shown_none=0, unshown=0, unshown_good=0, unshown_bad=0, unshown_none=0,
             saw_fail=0, saw_fail_avoided=0, saw_fail_good=0, saw_fed=0, saw_fed_followed=0, saw_fed_good=0,
             changed=0, changed_good=0, same=0, same_good=0, other_there=0, other_late=0, other_true=0)
    for e in world._log:
        k = e["k"]
        if e["type"] == "episode":
            eps[k] = dict(flipped=e["flipped"], there=False, took=None, shown=0, end=None, kind=None)
        elif e["type"] == "watch":
            eps[k]["there"] = bool(e["other"])
        elif e["type"] == "other":
            eps[k]["took"], eps[k]["shown"] = e["kind"], e["shown"]
            c["other_late"] += int(e["late"])
            c["other_true"] += int(e["shown"] == (1 if e["good"] else -1))
        elif e["type"] == "fruit":
            c["gained"] += e["change"]
            eps[k]["end"], eps[k]["kind"] = ("good" if e["change"] > 0 else "bad"), e["kind"]
        elif e["type"] == "timeout":
            eps[k]["end"] = "timeout"
        elif e["type"] == "death":
            c["died"] = 1
    for k, r in eps.items():
        c["episodes"] += 1
        c["other_there"] += int(r["there"])
        end = r["end"]
        c[end or "unfinished"] += 1
        good = int(end == "good")
        group = "shown" if r["took"] else "unshown"
        c[group] += 1
        c[group + "_good"] += good
        c[group + "_bad"] += int(end == "bad")
        c[group + "_none"] += int(end not in ("good", "bad"))
        if k > 0:
            which = "changed" if r["flipped"] else "same"
            c[which] += 1
            c[which + "_good"] += good
        if r["shown"] < 0:
            c["saw_fail"] += 1
            c["saw_fail_avoided"] += int(r["kind"] is not None and r["kind"] != r["took"])
            c["saw_fail_good"] += good
        elif r["shown"] > 0:
            c["saw_fed"] += 1
            c["saw_fed_followed"] += int(r["kind"] == r["took"])
            c["saw_fed_good"] += good
    return c


def pool(rows):
    out = {k: sum(r[k] for r in rows) for k in rows[0]}
    out["gained_per_life"] = out["gained"] / out["lives"]
    return out


def one(job):
    """(rule or 'oracle', regime, seed) -> tally. A plain function so that a process pool can run it."""
    rule, regime, seed = job
    return tally(live(Oracle() if rule == "oracle" else Sensed(rule), seed, regime))


def measure(rule, regime, seeds):
    return pool([one((rule, regime, s)) for s in seeds])

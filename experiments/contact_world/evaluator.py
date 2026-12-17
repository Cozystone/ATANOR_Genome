"""Evaluator side of the contact world: hidden truth, scripted ceilings and floors, tallies. Never give this to a learner.

Scripts are measuring sticks for the world, not behaviour for a being. Two kinds:
  truth scripts   read the hidden law (Oracle) - an upper bound nothing honest can pass
  legal scripts   use only what a learner could sense: where visible things are, whether a gap was dark, and the body
                  change it felt at its own contacts. Hand-written, so they show what the world allows, not what is learned.
"""

import math
import numpy as np
from .world import ContactWorld, MEAL, wrap

KP, KD = 4.0, 1.2


class Script:
    name = "idle"

    def begin(self, seed):
        self.rng = np.random.default_rng([int(seed), 99])
        self.seen = 0          # how far in the event log this script has "felt"
        self.belief = None     # is kind X the feeding one? None = never felt anything
        self.fresh = False     # felt something since the last dark gap
        self.pick = None       # per-round coin for scripts that choose at random
        self.round = -1

    def feel(self, world):
        """Update belief from the script's own felt outcomes (legal: these are body changes at its own contacts)."""
        for e in world._log[self.seen:]:
            if e["type"] == "round" and e["dark"]:
                self.fresh = False
            elif e["type"] == "bud" and e["change"] != 0:
                self.belief, self.fresh = e["change"] > 0, True
            elif e["type"] == "fruit":
                self.belief, self.fresh = (e["kind"] == "x") == (e["change"] > 0), True
        self.seen = len(world._log)

    def want(self, world):
        return None

    def act(self, world):
        h = world._h
        self.feel(world)
        if h.k != self.round:
            self.round, self.pick = h.k, ("x", "y")[int(self.rng.integers(2))]
        name = self.want(world) if h.phase == "active" else None
        if name is None or name not in h.place:
            return float(np.clip(-KD * world.data.qvel[0], -1, 1))
        return float(np.clip(KP * wrap(h.place[name] - world.data.qpos[0]) - KD * world.data.qvel[0], -1, 1))

    def believed(self):
        return self.pick if self.belief is None else ("x" if self.belief else "y")


class Oracle(Script):
    name = "oracle (truth)"

    def want(self, world):
        h = world._h
        if world.regime == "irrelevant":
            return min(("x", "y"), key=lambda n: abs(wrap(h.place[n] - world.data.qpos[0])))
        return "x" if h.x_good else "y"


class Prudent(Script):
    name = "check after dark"

    def want(self, world):
        if not self.fresh and "bud" in world._h.place:
            return "bud"
        return self.believed()


class Never(Script):
    name = "never check, follow last meal"

    def want(self, world):
        return self.believed()


class Always(Script):
    name = "check every round"

    def want(self, world):
        return "bud" if "bud" in world._h.place else self.believed()


class Ignore(Script):
    name = "check every round, ignore it"

    def want(self, world):
        return "bud" if "bud" in world._h.place else self.pick


class Coin(Script):
    name = "random fruit"

    def want(self, world):
        return self.pick


class Nearest(Script):
    name = "nearest fruit"

    def want(self, world):
        h = world._h
        return min(("x", "y"), key=lambda n: abs(wrap(h.place[n] - world.data.qpos[0])))


class Idle(Script):
    name = "no movement"


class Flail(Script):
    name = "random torque"

    def act(self, world):
        return float(self.rng.uniform(-1, 1))


SCRIPTS = (Oracle, Prudent, Never, Always, Ignore, Coin, Nearest, Flail, Idle)


def live(script, seed, regime, world=None, keep=False):
    """One whole life under a script. Returns (world, commands) - commands only when keep is set."""
    world = world or ContactWorld(regime)
    out = world.reset(seed, regime)
    script.begin(seed)
    commands = []
    while not out[2]:
        u = script.act(world)
        if keep:
            commands.append(u)
        out = world.step(u)
    return world, commands


def tally(world):
    """Counts for one life from its hidden log. Every round that began is in a denominator; nothing after death exists."""
    rounds, known = {}, False
    c = dict(lives=1, died=0, ticks=world._h.tick, rounds=0, rounds_known=0, rounds_unsure=0, good=0, bad=0, timeout=0,
             unfinished=0, checks=0, checks_known=0, checks_unsure=0, gained=0.0,
             after_check=0, after_check_good=0, known_nocheck=0, known_nocheck_good=0,
             unsure_nocheck=0, unsure_nocheck_good=0, after_bad=0, after_bad_good=0)
    last_bad = False
    for e in world._log:
        k = e["k"]
        if e["type"] == "round":
            if e["dark"]:
                known = False
            rounds[k] = dict(known=known, checked=False, end=None, follows_bad=last_bad and not e["dark"])
            last_bad = False
        elif e["type"] == "bud":
            c["checks"] += 1
            c["checks_known" if rounds[k]["known"] else "checks_unsure"] += 1
            c["gained"] += e["change"]
            rounds[k]["checked"] = True
            if e["change"] != 0:
                known = True
        elif e["type"] == "fruit":
            c["gained"] += e["change"]
            rounds[k]["end"] = "good" if e["change"] > 0 else "bad"
            last_bad = e["change"] < 0
            known = True
        elif e["type"] == "timeout":
            rounds[k]["end"] = "timeout"
        elif e["type"] == "death":
            c["died"] = 1
    for r in rounds.values():
        c["rounds"] += 1
        c["rounds_known" if r["known"] else "rounds_unsure"] += 1
        c[r["end"] or "unfinished"] += 1
        if r["end"] in ("good", "bad"):
            g = int(r["end"] == "good")
            if r["checked"]:
                c["after_check"] += 1
                c["after_check_good"] += g
            elif r["known"]:
                c["known_nocheck"] += 1
                c["known_nocheck_good"] += g
            else:
                c["unsure_nocheck"] += 1
                c["unsure_nocheck_good"] += g
        if r["follows_bad"]:
            c["after_bad"] += 1
            c["after_bad_good"] += int(r["end"] == "good")
    return c


def pool(rows):
    out = {k: sum(r[k] for r in rows) for k in rows[0]}
    out["gained_per_life"] = out["gained"] / out["lives"]
    out["meals_per_life"] = out["good"] / out["lives"]
    return out


def measure(script_class, regime, seeds):
    return pool([tally(live(script_class(), s, regime)[0]) for s in seeds])


__all__ = ["SCRIPTS", "live", "tally", "pool", "measure", "MEAL", "math"]

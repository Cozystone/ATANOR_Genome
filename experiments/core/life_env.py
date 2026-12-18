"""Stage 3 world at tick level: the interface a being is plugged into. One being, one life, no reset.

    python -m experiments.core.life_env        # a senses-only script lives one life through this interface

Interface (all a being ever gets or gives):
    w = Life(seed)
    obs = w.reset()                 float32[12]
    obs = w.step(place)             place in {0, 1, 2}: where the being would reach on this tick
  obs[0:5]   cue of an object, only on the one tick it shows itself (unit vectors, pairwise cosine 0.5, one fixed
             rotation per life); zero otherwise
  obs[5:7]   a push happening on this tick: X or Y
  obs[7:10]  on the tick after a reach: where the being reached
  obs[10]    on that tick: its body found food
  obs[11]    on that tick: a reach happened
The being gives a place on EVERY tick. The world uses it only on the ticks where a reach falls due and never says
beforehand that one is due; the being learns that it reached from obs[11] on the next tick.
Between events there are 16-32 silent ticks. A meeting: cue, [pushes], reach.

Evaluator only: `w.truth` (laws, the object and pushes of the running meeting), `w.fork()`, `w.plan(...)`,
`w.due()` and the log. Phases: DEV meetings with independent flips of A, B, C; then STRETCH meetings without flips,
in which D appears.
"""

import copy
import json
import math
from pathlib import Path
import numpy as np
from .life import SWAP, START, after, DEV, STRETCH, HAZARD, OBJECTS

GAP = (16, 32)
NOBS = 12
OUT = Path(__file__).with_name("out")


class Life:
    def __init__(self, seed, dev=DEV, stretch=STRETCH):
        self.seed, self.dev, self.stretch = int(seed), dev, stretch

    def reset(self):
        self.rng = np.random.default_rng([self.seed, 31])
        k = np.zeros((OBJECTS, 5))
        k[:, :OBJECTS] = np.eye(OBJECTS) * math.sqrt(0.5)
        k[:, OBJECTS] = math.sqrt(0.5)
        q, _ = np.linalg.qr(np.random.default_rng([self.seed, 32]).normal(size=(5, 5)))
        self.cues = (k @ q).astype(np.float32)
        self.laws = self.rng.integers(2, size=OBJECTS)
        self.met, self.tick, self.queue, self.forced = 0, 0, [], []
        self.truth = dict(obj=None, pushes=[])
        self.feedback, self.log = None, []
        return self._obs(None)

    # ------------------------------------------------------------ evaluator
    def fork(self):
        return copy.deepcopy(self)

    def plan(self, meetings, flip=None):
        """Evaluator: the next meetings are these (object, pushes); optionally flip one law now."""
        if flip is not None:
            self.laws[flip] = 1 - self.laws[flip]
        self.queue, self.forced = [], list(meetings)

    def due(self):
        return bool(self.queue) and self.queue[0][0] == "reach" and self.queue[0][1] == self.tick

    def done(self):
        return self.met >= self.dev + self.stretch and not self.queue and not self.forced

    # ------------------------------------------------------------ inside
    def _gap(self):
        return int(self.rng.integers(GAP[0], GAP[1] + 1))

    def _schedule(self):
        if self.forced:
            obj, pushes = self.forced.pop(0)
        else:
            if self.met < self.dev:
                flip = self.rng.random(3) < HAZARD
                self.laws[:3] = np.where(flip, 1 - self.laws[:3], self.laws[:3])
            obj = int(self.rng.integers(3 if self.met < self.dev else 4))
            pushes = ["XY"[int(self.rng.integers(2))] for _ in range(int(self.rng.integers(3)))]
        t = self.tick + self._gap()
        self.queue = [("cue", t, obj)]
        for p in pushes:
            t += self._gap()
            self.queue.append(("push", t, p))
        t += self._gap()
        self.queue.append(("reach", t, None))
        self.truth = dict(obj=obj, pushes=list(pushes))

    def _obs(self, event):
        o = np.zeros(NOBS, np.float32)
        if event and event[0] == "cue":
            o[:5] = self.cues[event[2]]
        if event and event[0] == "push":
            o[5 + "XY".index(event[2])] = 1.0
        if self.feedback is not None:
            place, found = self.feedback
            o[7 + place], o[10], o[11] = 1.0, float(found), 1.0
            self.feedback = None
        return o

    def step(self, place):
        if not self.queue:
            self._schedule()
        event = None
        if self.queue[0][1] == self.tick:
            event = self.queue.pop(0)
            if event[0] == "reach":
                obj, pushes = self.truth["obj"], self.truth["pushes"]
                where = after(START[int(self.laws[obj])], pushes)
                found = int(place) == where
                self.feedback = (int(place), found)
                self.log.append(dict(met=self.met, obj=obj, pushes="".join(pushes), place=int(place), found=bool(found),
                                     blank=int(place) not in (after(0, pushes), after(2, pushes)), law=int(self.laws[obj])))
                self.met += 1
                event = None
        self.tick += 1
        return self._obs(event)


class Tracker:
    """Senses-only measuring stick: tells objects apart by the cue it saw, holds pushes over the silence, revises."""

    def __init__(self, seed):
        self.rng = np.random.default_rng([seed, 33])
        self.cues, self.p = [], []
        self.obj, self.pushes, self.last = None, [], None

    def act(self, o):
        if o[11]:                                        # its own reach came back
            place, found = int(np.argmax(o[7:10])), bool(o[10])
            if self.last is not None:
                obj, pushes = self.last
                told = [law for law in (0, 1) if (after(START[law], pushes) == place) == found]
                if len(told) == 1:
                    self.p[obj] = float(told[0])
            self.obj, self.pushes = None, []
        if np.abs(o[:5]).sum() > 0:
            sims = [float(c @ o[:5]) for c in self.cues]
            if sims and max(sims) > 0.75:
                self.obj = int(np.argmax(sims))
            else:
                self.cues.append(o[:5].copy())
                self.p.append(0.5)
                self.obj = len(self.cues) - 1
            self.pushes = []
        if o[5] or o[6]:
            self.pushes.append("X" if o[5] else "Y")
        if self.obj is None:
            return int(self.rng.integers(3))
        p = self.p[self.obj]
        law = int(self.rng.random() < 0.5) if abs(p - 0.5) < 1e-9 else int(p > 0.5)
        self.last = (self.obj, list(self.pushes))
        return after(START[law], self.pushes)


def check(seeds=range(751000, 751004), dev=600, stretch=400):
    rows = []
    for s in seeds:
        w, t = Life(s, dev, stretch), Tracker(s)
        o = w.reset()
        while not w.done():
            o = w.step(t.act(o))
        late = [e for e in w.log if e["met"] >= dev]
        rows.append(dict(seed=s, ticks=w.tick, meetings=len(w.log), found_stretch=float(np.mean([e["found"] for e in late])),
                         found_d=float(np.mean([e["found"] for e in late if e["obj"] == 3])),
                         found_dev=float(np.mean([e["found"] for e in w.log if e["met"] < dev])),
                         blank=float(np.mean([e["blank"] for e in w.log]))))
    return rows


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    rows = check()
    (OUT / "life_env_check.json").write_text(json.dumps(rows, indent=1) + chr(10))
    for r in rows:
        print(r)

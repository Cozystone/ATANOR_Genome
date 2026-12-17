"""Social test world: can watching another body succeed or fail improve one's own first choice?

A world only. No learner, no policy, no reward, no memory device. Built on experiments/contact_world (read, not changed).

Scene. The watcher is the contact-world arm: one hinge, a tip on the unit circle. A second arm, the other, has its tip
on a far ring (radius FAR) that the watcher cannot reach. A life is a run of episodes. One episode:
  gap     GAP ticks, nothing there
  watch   WATCH ticks. Fruit X and fruit Y stand on the far ring. If the other is there it moves to one of them, rests
          on it, takes it in (that fruit is gone) and its body answers: its glow swells for a moment if the fruit fed it,
          dims for a moment if it harmed it, then returns to where it was. The watcher only sees. Its body is not changed.
  pause   PAUSE ticks, nothing there. The other is gone.
  own     fruit X and fruit Y appear on the watcher's own ring at freshly drawn places. Resting the tip on one for DWELL
          ticks takes it in: one kind feeds (+MEAL), the other harms (-HARM). That ends the episode.
Which kind feeds is the hidden law. It changes between episodes with probability FLIP, with no sign of it. So one's own
last meal is right about three times in four, and what was just watched can be right every time - if it is read.

What the watcher gets from reset / step: (sense, body, done) and nothing else.
  sense  float32[102]. The first 70 numbers keep the contact-world layout:
           [0:32]  retina, kind X     [32:64] retina, kind Y     (arm-centred; far things are narrower)
           [64] light (always 1)  [65] sin q  [66] cos q  [67] joint speed / 4  [68] touch  [69] last executed command
         [70:102] retina, the other's tip. Its height is the other's glow.
  body   float32[2]: store in [0, 1] and its change over the tick
  done   the life is over (dead or out of time). After the end steps return zeros and change nothing.
  action one number in [-1, 1]: torque command on the watcher's hinge.
Never given: kind names, which one feeds, a success bit, the law, the clock, episode numbers, what kind of other it is.
All of that is in `_h` and `_log`: evaluator only.

Lives that differ only in the other (same seed = same places, same law changes, same absent episodes):
  able         the other takes the feeding kind ABLE of the time; same law as the watcher
  random       the other takes either kind by coin; same law. What it shows is still true.
  independent  the other is able under a law of its own, drawn fresh each episode. Looks the same, tells nothing.
  masked       able, but its body never answers
  scrambled    able, but the answers are dealt out again across episodes: same answers, wrong episodes
  alone        no other; the far fruits still stand there
In every life with an other, ABSENT of the episodes have none.

fork() copies the world at this instant. Randomness is drawn from generators keyed by (seed, stream, episode), so
branches never share one. Interventions (call them in a gap or earlier in the same watch):
  flip=True        the law is the other way from now on; the other's movement in this episode stays as it was
  swap_watch=True  in the coming watch the two far fruits trade places; the other goes to the same place as before
  swap_own=True    in the coming own round the two fruits trade places
  mask=True        the other's body does not answer from now on
  future=s         the branch draws its own future
"""

import copy
import math
from types import SimpleNamespace
import numpy as np
import mujoco as mj
from ..contact_world.world import (wrap, _rng, BINS, CENTRES, TIP, SUBSTEPS, DWELL, SLOW, MEAL, HARM, START, APART,
                                   GAP, DEADLINE)

FAR = 1.6
XML = """<mujoco><option timestep=".01" gravity="0 0 0"/>
<default><geom contype="0" conaffinity="0"/></default>
<worldbody>
<light pos="0 0 3"/>
<geom type="cylinder" size="1.95 .02" pos="0 0 -.1" rgba=".1 .15 .21 1"/>
<body name="arm"><joint name="rotor" type="hinge" damping=".5" armature=".05"/>
<geom type="capsule" fromto="0 0 0 1 0 0" size=".035" mass=".08" rgba=".25 .63 .98 1"/>
<geom name="tip" type="sphere" size=".09" pos="1 0 0" mass=".02" rgba=".3 .88 .95 1"/></body>
<body name="other" pos="0 0 .12"><joint name="rotor2" type="hinge" damping=".5" armature=".05"/>
<geom type="capsule" fromto="0 0 0 1.6 0 0" size=".03" mass=".02" rgba=".6 .6 .65 1"/>
<geom name="otip" type="sphere" size=".09" pos="1.6 0 -.12" mass=".008" rgba=".95 .9 .5 1"/></body>
<body name="x" mocap="true" pos="0 0 -10"><geom name="x" type="sphere" size=".105" rgba="1 .38 .06 1"/></body>
<body name="y" mocap="true" pos="0 0 -10"><geom name="y" type="sphere" size=".105" rgba=".55 .3 .95 1"/></body>
<body name="fx" mocap="true" pos="0 0 -10"><geom name="fx" type="sphere" size=".105" rgba="1 .38 .06 1"/></body>
<body name="fy" mocap="true" pos="0 0 -10"><geom name="fy" type="sphere" size=".105" rgba=".55 .3 .95 1"/></body>
</worldbody>
<actuator><motor joint="rotor" gear="2" ctrllimited="true" ctrlrange="-1 1"/>
<motor joint="rotor2" gear="2" ctrllimited="true" ctrlrange="-1 1"/></actuator></mujoco>"""

REGIMES = dict(           # who the other is, whose law it lives under, what its body shows
    able=("able", "shared", "true"),
    random=("random", "shared", "true"),
    independent=("able", "independent", "true"),
    masked=("able", "shared", "masked"),
    scrambled=("able", "shared", "scrambled"),
    alone=("none", "shared", "true"))
KINDS = ("x", "y")
RADIUS = 0.105
WATCH = 48          # ticks of a watch
PAUSE = 4           # ticks with nothing between the watch and the own round
LIFE = 2400         # ticks in a life
DRAIN = 0.0012      # store lost per tick
FLIP = 0.25         # chance the law changes between two episodes
ABSENT = 0.25       # share of episodes without the other
ABLE = 0.85         # how often an able other takes the kind that feeds it
GLOW = (0.4, 0.9)   # resting glow of the other, drawn each episode
ANSWER = 0.25       # height of the swell or the dimming
SHAPE = (1 / 3, 2 / 3, 1, 1, 1, 1, 2 / 3, 1 / 3)    # the answer over the ticks after taking in
LINGER = 5          # ticks the other must still be seen at rest after its answer for the last scene to tell nothing
KP, KD = 4.0, 1.2   # the other's own movement (same reach for every kind of other)
NEAR_W, FAR_W = 0.16, 0.10
NSENSE = 3 * BINS + 6
OTHER_AT = 2 * BINS + 6
EPISODES = LIFE // (GAP + WATCH + PAUSE) + 2
MODEL = mj.MjModel.from_xml_string(XML)


def opposite(kind):
    return "y" if kind == "x" else "x"


class SocialWorld:
    def __init__(self, regime="able"):
        assert regime in REGIMES
        self.regime = regime
        self.data = mj.MjData(MODEL)
        self._h = None
        self._log = []

    # ---------------------------------------------------------------- watcher side
    def reset(self, seed, regime=None):
        if regime is not None:
            assert regime in REGIMES
            self.regime = regime
        mj.mj_resetData(MODEL, self.data)
        r = _rng(seed, 0, 0)
        self.data.qpos[0] = r.uniform(-math.pi, math.pi)
        self._h = SimpleNamespace(
            seed=int(seed), future=int(seed), tick=0, k=0, store=START, dead=False, over=False,
            x_good=bool(r.random() < 0.5), mask=False, phase="gap", left=GAP, age=0, command=0.0, change=0.0,
            near={}, far={}, dwell=dict.fromkeys(KINDS, 0), odwell=dict.fromkeys(KINDS, 0),
            other=False, target=None, ate=False, hold=0.0, base=0.0, shown=0, react0=0,
            pin=None, swap_watch=False, swap_own=False, deal=[int(i) for i in _rng(seed, 9, 0).permutation(EPISODES)])
        self._log = [dict(type="episode", k=0, tick=0, flipped=False, x_good=self._h.x_good)]
        self._clear()
        mj.mj_forward(MODEL, self.data)
        return self._out()

    def step(self, action):
        h, d = self._h, self.data
        if h.over:
            return np.zeros(NSENSE, np.float32), np.zeros(2, np.float32), True
        u = float(np.clip(action, -1, 1))
        d.ctrl[0] = u
        d.ctrl[1] = self._other_moves()
        mj.mj_step(MODEL, d, nstep=SUBSTEPS)
        h.tick += 1
        h.command = u
        delta = -DRAIN
        if h.phase == "gap":
            h.left -= 1
            if h.left == 0:
                self._watch()
        elif h.phase == "watch":
            h.age += 1
            self._other_touches()
            if h.age >= WATCH:
                self._clear()
                h.other, h.phase, h.left = False, "pause", PAUSE
        elif h.phase == "pause":
            h.left -= 1
            if h.left == 0:
                self._own()
        else:
            h.age += 1
            q, speed = d.qpos[0], abs(d.qvel[0])
            taken = None
            for name, at in h.near.items():
                on = 2 * abs(math.sin((at - q) / 2)) <= TIP + RADIUS and speed < SLOW
                h.dwell[name] = h.dwell[name] + 1 if on else 0
                if h.dwell[name] >= DWELL and taken is None:
                    taken = name
            if taken is not None:
                gain = MEAL if (taken == "x") == h.x_good else -HARM
                delta += gain
                self._log.append(dict(type="fruit", k=h.k, tick=h.tick, kind=taken, change=gain, age=h.age))
                self._gap()
            elif h.age >= DEADLINE:
                self._log.append(dict(type="timeout", k=h.k, tick=h.tick))
                self._gap()
        new = min(1.0, h.store + delta)
        h.change, h.store = new - h.store, new
        if h.store <= 0:
            h.store, h.dead, h.over = 0.0, True, True
            self._log.append(dict(type="death", k=h.k, tick=h.tick))
        elif h.tick >= LIFE:
            h.over = True
        mj.mj_kinematics(MODEL, d)
        return self._out()

    def fork(self, flip=False, swap_watch=False, swap_own=False, mask=False, future=None):
        """An independent copy of this world at this instant. See the module text for the interventions."""
        w = SocialWorld(self.regime)
        mj.mj_copyData(w.data, MODEL, self.data)
        w._h = copy.deepcopy(self._h)
        w._log = copy.deepcopy(self._log)
        h = w._h
        if flip:
            if h.phase == "gap":
                h.pin = w._intent()            # the other will go where it would have gone
            h.x_good = not h.x_good
            w._log.append(dict(type="forced_flip", k=h.k, tick=h.tick))
        if swap_watch:
            assert h.phase == "gap", "trade the far fruits before the watch begins"
            h.swap_watch = True
        if swap_own:
            assert h.phase != "own", "trade the own fruits before the own round begins"
            h.swap_own = True
        if mask:
            h.mask = True
        if future is not None:
            h.future = int(future)
        return w

    # ---------------------------------------------------------------- inside
    def _coin(self, stream, k):
        return float(_rng(self._h.future, stream, k).random())

    def _other_law(self):
        """Does kind X feed the other in this episode?"""
        if REGIMES[self.regime][1] == "independent":
            return self._coin(5, self._h.k) < 0.5
        return self._h.x_good

    def _intent(self):
        """The kind the other sets out for in this episode."""
        h = self._h
        if REGIMES[self.regime][0] == "random":
            return "x" if self._coin(4, h.k) < 0.5 else "y"
        feeds = "x" if self._other_law() else "y"
        return feeds if self._coin(3, h.k) < ABLE else opposite(feeds)

    def _present(self, k):
        return REGIMES[self.regime][0] != "none" and self._coin(2, k) >= ABSENT

    def _place(self, name, at, radius):
        self.data.mocap_pos[MODEL.body(name).mocapid[0]] = [radius * math.cos(at), radius * math.sin(at), 0]

    def _clear(self):
        h = self._h
        h.near, h.far = {}, {}
        h.dwell, h.odwell = dict.fromkeys(KINDS, 0), dict.fromkeys(KINDS, 0)
        for name in ("x", "y", "fx", "fy"):
            self.data.mocap_pos[MODEL.body(name).mocapid[0]] = [0, 0, -10]

    def _gap(self):
        h = self._h
        self._clear()
        h.k += 1
        h.phase, h.left, h.age = "gap", GAP, 0
        flipped = self._coin(1, h.k) < FLIP
        if flipped:
            h.x_good = not h.x_good
        self._log.append(dict(type="episode", k=h.k, tick=h.tick, flipped=flipped, x_good=h.x_good))

    def _watch(self):
        h, d = self._h, self.data
        r = _rng(h.future, 7, h.k)
        ax = r.uniform(-math.pi, math.pi)
        while True:
            ay = r.uniform(-math.pi, math.pi)
            if abs(wrap(ay - ax)) >= APART:
                break
        while True:
            start = r.uniform(-math.pi, math.pi)
            if abs(wrap(start - ax)) >= APART and abs(wrap(start - ay)) >= APART:
                break
        h.base = float(r.uniform(*GLOW))
        h.other = self._present(h.k)
        h.target = h.pin if h.pin is not None else self._intent()
        h.pin = None
        if h.swap_watch:                        # the fruits trade places; the other still goes to the same place
            ax, ay, h.target, h.swap_watch = ay, ax, opposite(h.target), False
        h.far = dict(x=ax, y=ay)
        self._place("fx", ax, FAR)
        self._place("fy", ay, FAR)
        d.qpos[1], d.qvel[1] = start, 0.0
        h.ate, h.shown, h.hold = False, 0, start
        h.phase, h.age = "watch", 0
        self._log.append(dict(type="watch", k=h.k, tick=h.tick, other=h.other, target=h.target if h.other else None,
                              other_x_good=self._other_law() if h.other else None))

    def _other_moves(self):
        h, d = self._h, self.data
        if h.phase != "watch" or not h.other:
            return float(np.clip(-KD * d.qvel[1], -1, 1))
        goal = h.hold if h.ate else h.far[h.target]
        return float(np.clip(KP * wrap(goal - d.qpos[1]) - KD * d.qvel[1], -1, 1))

    def _other_touches(self):
        h, d = self._h, self.data
        if not h.other or h.ate:
            return
        q, speed = d.qpos[1], abs(d.qvel[1])
        for name, at in list(h.far.items()):
            on = 2 * FAR * abs(math.sin((at - q) / 2)) <= TIP + RADIUS and speed < SLOW
            h.odwell[name] = h.odwell[name] + 1 if on else 0
            if h.odwell[name] >= DWELL:
                good = (name == "x") == self._other_law()
                kind = REGIMES[self.regime][2]
                if h.mask or kind == "masked":
                    h.shown = 0
                elif kind == "scrambled":       # the answer that belongs to another episode
                    h.shown = 1 if self._coin(3, h.deal[h.k % EPISODES]) < ABLE else -1
                else:
                    h.shown = 1 if good else -1
                h.ate, h.hold, h.react0 = True, at, h.tick
                del h.far[name]
                d.mocap_pos[MODEL.body("f" + name).mocapid[0]] = [0, 0, -10]
                self._log.append(dict(type="other", k=h.k, tick=h.tick, kind=name, good=good, shown=h.shown,
                                      age=h.age, late=h.age > WATCH - len(SHAPE) - LINGER))
                return

    def _glow(self):
        h = self._h
        dt = h.tick - h.react0
        if h.ate and h.shown and 0 <= dt < len(SHAPE):
            return h.base + h.shown * ANSWER * SHAPE[dt]
        return h.base

    def _own(self):
        h = self._h
        r = _rng(h.future, 8, h.k)
        taken = [float(self.data.qpos[0])]
        for name in KINDS:
            while True:
                at = r.uniform(-math.pi, math.pi)
                if all(abs(wrap(at - b)) >= APART for b in taken):
                    break
            taken.append(at)
            h.near[name] = at
        if h.swap_own:
            h.near, h.swap_own = dict(x=h.near["y"], y=h.near["x"]), False
        for name, at in h.near.items():
            self._place(name, at, 1.0)
        h.phase, h.age = "own", 0

    def _out(self):
        h = self._h
        if h.over:
            return np.zeros(NSENSE, np.float32), np.zeros(2, np.float32), True
        q = float(self.data.qpos[0])
        s = np.zeros(NSENSE, np.float32)
        touch = 0.0
        s[2 * BINS] = 1.0
        for things, width in ((h.near, NEAR_W), (h.far, FAR_W)):
            for name, at in things.items():
                c = (0 if name == "x" else 1) * BINS
                s[c:c + BINS] += np.exp(-0.5 * (wrap(at - q - CENTRES) / width) ** 2)
        for name, at in h.near.items():
            if 2 * abs(math.sin((at - q) / 2)) <= TIP + RADIUS:
                touch = 1.0
        s[2 * BINS + 1:OTHER_AT] = math.sin(q), math.cos(q), self.data.qvel[0] / 4, touch, h.command
        if h.phase == "watch" and h.other:
            s[OTHER_AT:] = self._glow() * np.exp(-0.5 * (wrap(float(self.data.qpos[1]) - q - CENTRES) / FAR_W) ** 2)
        return s, np.array([h.store, h.change], np.float32), False

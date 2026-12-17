"""Stage 2 test world: is a hidden change found by self-made contact, and is checking dropped when it is not needed?

A world only. No learner, no behaviour rule, no reward. Hand-over: docs/CONTACT_HANDOFF.md.

Scene. One rotary arm (MuJoCo hinge, torque motor) with a tip that moves on the unit circle. A life is a run of rounds.
In a round three things stand on the circle: fruit X and fruit Y (same size, told apart only by retinal channel) and a
bud (a small piece of kind X). Resting the tip on a thing for DWELL ticks takes it in.
  fruit  one of the two feeds (+MEAL), the other harms (-HARM). Which one is the hidden law. Taking a fruit ends the round.
  bud    a small body change with the sign of the law for kind X (+-TASTE). It is somewhere else on the circle, so going
         there first costs ticks, and every tick drains the store. There is no check action: only moving and touching.
Between rounds there is a short gap with nothing on the circle. Half of the gaps are dark (nothing seen). The law can
change only at the start of a dark gap. So the same observed past leads to a changed or an unchanged world, and a change
is never asked to be guessed before something was felt.

Paired lives (same seed = same layouts and same dark gaps; only the law process differs):
  stable      the law never changes
  volatile    at each dark gap the law flips with probability 1/2
  irrelevant  the hidden variable flips as in volatile and the bud still tastes of it, but both fruits feed

What the learner gets from reset / step: (sense, body, done) and nothing else.
  sense  float32[70]: retina 2 x 32 arm-centred bins (kind X, kind Y; the bud is a small bump in X), light, sin q, cos q,
         joint speed, touch, the command that was really executed last tick
  body   float32[2]: store in [0, 1] and its change over the tick
  done   the life is over (dead or out of time). After the end steps return zeros and change nothing.
The law, the regime, the clock, round numbers, event log and every count live in `_h` and `_log`: evaluator only.

fork() copies the whole world (physics state included). Per-round randomness is drawn from generators keyed by
(seed, stream, round), so branches never share a generator. fork(flip=True) changes only the law from now on,
fork(mask=True) blanks the bud's outcome, fork(future=s) gives the branch its own future layouts and changes.
"""

import copy
import math
from types import SimpleNamespace
import numpy as np
import mujoco as mj

XML = """<mujoco><option timestep=".01" gravity="0 0 0"/>
<default><geom contype="0" conaffinity="0"/></default>
<worldbody>
<light pos="0 0 3"/>
<geom type="cylinder" size="1.35 .02" pos="0 0 -.1" rgba=".1 .15 .21 1"/>
<body name="arm"><joint name="rotor" type="hinge" damping=".5" armature=".05"/>
<geom type="capsule" fromto="0 0 0 1 0 0" size=".035" mass=".08" rgba=".25 .63 .98 1"/>
<geom name="tip" type="sphere" size=".09" pos="1 0 0" mass=".02" rgba=".3 .88 .95 1"/></body>
<body name="x" mocap="true" pos="0 0 -10"><geom name="x" type="sphere" size=".105" rgba="1 .38 .06 1"/></body>
<body name="y" mocap="true" pos="0 0 -10"><geom name="y" type="sphere" size=".105" rgba=".55 .3 .95 1"/></body>
<body name="bud" mocap="true" pos="0 0 -10"><geom name="bud" type="sphere" size=".06" rgba="1 .6 .3 1"/></body>
</worldbody>
<actuator><motor joint="rotor" gear="2" ctrllimited="true" ctrlrange="-1 1"/></actuator></mujoco>"""

REGIMES = ("stable", "volatile", "irrelevant")
THINGS = ("x", "y", "bud")
RADIUS = dict(x=0.105, y=0.105, bud=0.06)
TIP = 0.09
SUBSTEPS = 5        # one tick = 0.05 s
GAP = 6             # ticks with nothing on the circle between rounds
DEADLINE = 60       # ticks a round stays open
LIFE = 1200         # ticks in a life
DWELL = 3           # ticks at rest on a thing to take it in
SLOW = 1.0          # rad/s: "at rest"
DRAIN = 0.004       # store lost per tick
MEAL = 0.30
HARM = 0.20
TASTE = 0.03
START = 0.6
DARK = 0.5          # share of gaps that are dark
FLIP = 0.5          # chance the law changes at a dark gap (volatile, irrelevant)
APART = 0.6         # rad: least separation between things, and from the tip, when they appear
BINS = 32
NSENSE = 2 * BINS + 6
CENTRES = (np.arange(BINS) + 0.5) / BINS * 2 * math.pi - math.pi
WIDTH = dict(x=0.16, y=0.16, bud=0.09)
BRIGHT = dict(x=1.0, y=1.0, bud=0.6)
CHANNEL = dict(x=0, y=1, bud=0)
MODEL = mj.MjModel.from_xml_string(XML)   # never changed after loading; things are mocap bodies, so their place is in MjData


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _rng(seed, stream, k):
    return np.random.default_rng([int(seed), int(stream), int(k)])


class ContactWorld:
    def __init__(self, regime="volatile"):
        assert regime in REGIMES
        self.regime = regime
        self.data = mj.MjData(MODEL)
        self._h = None
        self._log = []

    # ---------------------------------------------------------------- learner side
    def reset(self, seed, regime=None):
        if regime is not None:
            assert regime in REGIMES
            self.regime = regime
        mj.mj_resetData(MODEL, self.data)
        r = _rng(seed, 0, 0)
        self.data.qpos[0] = r.uniform(-math.pi, math.pi)
        self._h = SimpleNamespace(
            seed=int(seed), future=int(seed), tick=0, k=0, store=START, dead=False, over=False,
            x_good=bool(r.random() < 0.5), mask=False, phase="gap", gap_left=GAP, dark=False, age=0,
            place={}, dwell=dict.fromkeys(THINGS, 0), command=0.0, change=0.0)
        self._log = [dict(type="round", k=0, tick=0, dark=False, flipped=False, x_good=self._h.x_good)]
        self._hide()
        mj.mj_forward(MODEL, self.data)
        return self._out()

    def step(self, action):
        h = self._h
        if h.over:
            return np.zeros(NSENSE, np.float32), np.zeros(2, np.float32), True
        u = float(np.clip(action, -1, 1))
        self.data.ctrl[0] = u
        mj.mj_step(MODEL, self.data, nstep=SUBSTEPS)
        h.tick += 1
        h.command = u
        delta = -DRAIN
        if h.phase == "gap":
            h.gap_left -= 1
            if h.gap_left == 0:
                self._appear()
        else:
            h.age += 1
            q, speed = self.data.qpos[0], abs(self.data.qvel[0])
            taken = None
            for name, at in list(h.place.items()):
                on = 2 * abs(math.sin((at - q) / 2)) <= TIP + RADIUS[name] and speed < SLOW
                h.dwell[name] = h.dwell[name] + 1 if on else 0
                if h.dwell[name] >= DWELL and taken is None:
                    taken = name
            if taken == "bud":
                gain = 0.0 if h.mask else (TASTE if h.x_good else -TASTE)
                delta += gain
                self._log.append(dict(type="bud", k=h.k, tick=h.tick, change=gain, masked=h.mask))
                self._remove("bud")
            elif taken is not None:
                gain = self._worth(taken)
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
        mj.mj_kinematics(MODEL, self.data)
        return self._out()

    def fork(self, flip=False, mask=False, future=None):
        """An independent copy of this world at this instant. See the module text for the three interventions."""
        w = ContactWorld(self.regime)
        mj.mj_copyData(w.data, MODEL, self.data)
        w._h = copy.deepcopy(self._h)
        w._log = copy.deepcopy(self._log)
        if flip:
            w._h.x_good = not w._h.x_good
            w._log.append(dict(type="forced_flip", k=w._h.k, tick=w._h.tick))
        if mask:
            w._h.mask = True
        if future is not None:
            w._h.future = int(future)
        return w

    # ---------------------------------------------------------------- inside
    def _worth(self, kind):
        if self.regime == "irrelevant":
            return MEAL
        return MEAL if (kind == "x") == self._h.x_good else -HARM

    def _hide(self):
        self._h.place = {}
        self._h.dwell = dict.fromkeys(THINGS, 0)
        for name in THINGS:
            self.data.mocap_pos[MODEL.body(name).mocapid[0]] = [0, 0, -10]

    def _remove(self, name):
        del self._h.place[name]
        self._h.dwell[name] = 0
        self.data.mocap_pos[MODEL.body(name).mocapid[0]] = [0, 0, -10]

    def _gap(self):
        h = self._h
        self._hide()
        h.k += 1
        h.phase, h.gap_left, h.age = "gap", GAP, 0
        h.dark = bool(_rng(h.future, 1, h.k).random() < DARK)
        flipped = bool(h.dark and self.regime != "stable" and _rng(h.future, 2, h.k).random() < FLIP)
        if flipped:
            h.x_good = not h.x_good
        self._log.append(dict(type="round", k=h.k, tick=h.tick, dark=h.dark, flipped=flipped, x_good=h.x_good))

    def _appear(self):
        h = self._h
        r = _rng(h.future, 3, h.k)
        taken = [float(self.data.qpos[0])]
        for name in THINGS:
            while True:
                at = r.uniform(-math.pi, math.pi)
                if all(abs(wrap(at - b)) >= APART for b in taken):
                    break
            taken.append(at)
            h.place[name] = at
            self.data.mocap_pos[MODEL.body(name).mocapid[0]] = [math.cos(at), math.sin(at), 0]
        h.phase, h.age, h.dark = "active", 0, False

    def _out(self):
        h = self._h
        if h.over:
            return np.zeros(NSENSE, np.float32), np.zeros(2, np.float32), True
        q = float(self.data.qpos[0])
        s = np.zeros(NSENSE, np.float32)
        touch = 0.0
        if not (h.phase == "gap" and h.dark):
            s[2 * BINS] = 1.0
            for name, at in h.place.items():
                c = CHANNEL[name] * BINS
                s[c:c + BINS] += BRIGHT[name] * np.exp(-0.5 * (wrap(at - q - CENTRES) / WIDTH[name]) ** 2)
                if 2 * abs(math.sin((at - q) / 2)) <= TIP + RADIUS[name]:
                    touch = 1.0
        s[2 * BINS + 1:] = math.sin(q), math.cos(q), self.data.qvel[0] / 4, touch, h.command
        return s, np.array([h.store, h.change], np.float32), False


class Yoked:
    """Passive twin: the same world, but the arm is driven by a recorded command list and the learner's own output is
    dropped. The learner sees and feels exactly what the active one did, the same number of contacts included."""

    def __init__(self, world, commands):
        self.world, self.commands, self.i = world, list(commands), 0

    def step(self, action=None):
        u = self.commands[self.i] if self.i < len(self.commands) else 0.0
        self.i += 1
        return self.world.step(u)

"""python -m unittest experiments.social_world.test_world -v"""

import copy
import math
import unittest
import numpy as np
import mujoco as mj
from .world import (SocialWorld, MODEL, NSENSE, OTHER_AT, REGIMES, DRAIN, LIFE, GAP, WATCH, PAUSE, FAR, RADIUS, TIP,
                    BINS, GLOW, ANSWER)
from .evaluator import Sensed, Oracle, lead, live, see, tally, measure
from .seeds import DEV, HELD
from . import preflight

THROUGH = GAP + WATCH + PAUSE          # ticks from the start of a gap to the first tick of the own round


def same(a, b):
    return np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2]


def run(world, ticks, command=0.0):
    return [world.step(command) for _ in range(ticks)]


def glows(outs):
    """The other's glow as read from the senses, per tick (None when it is not seen)."""
    return [(see(o[0])[2] or (None, None))[1] for o in outs]


class TestSocialWorld(unittest.TestCase):
    def test_interface_gives_only_senses_and_body(self):
        w = SocialWorld()
        out = w.reset(1)
        self.assertEqual(len(out), 3)
        self.assertEqual((out[0].shape, out[0].dtype, out[1].shape), ((NSENSE,), np.float32, (2,)))
        self.assertEqual((NSENSE, OTHER_AT), (102, 70))          # the first 70 numbers keep the contact-world layout
        out = w.step(0.3)
        self.assertEqual(len(out), 3)
        self.assertIsInstance(out[2], bool)
        self.assertEqual(float(out[0][2 * BINS]), 1.0)
        self.assertAlmostEqual(float(out[0][2 * BINS + 5]), 0.3, places=6)

    def test_same_seed_same_life(self):
        a, ca = live(Sensed("read"), 5, "random", keep=True)
        b, cb = live(Sensed("read"), 5, "random", keep=True)
        self.assertEqual(ca, cb)
        self.assertEqual(a._log, b._log)

    def test_fork_is_an_exact_independent_copy(self):
        w, s, out = lead(11, "random")
        child, other = w.fork(), w.fork(future=999)
        pilot, p, o, cmds = w.fork(), copy.deepcopy(s), out, []
        for _ in range(500):
            cmds.append(p.act(o[0], o[1]))
            o = pilot.step(cmds[-1])
        a = [w.step(u) for u in cmds]
        b = [child.step(u) for u in cmds]            # the parent ran first: its randomness must not have moved the child's
        self.assertTrue(all(same(x, y) for x, y in zip(a, b)))
        self.assertEqual(w._log, child._log)
        c = [other.step(u) for u in cmds]
        self.assertFalse(all(same(x, y) for x, y in zip(a, c)))

    def test_watching_does_not_touch_the_watchers_body(self):
        for regime in ("able", "random"):
            w = SocialWorld(regime)
            out = w.reset(3)
            s = Oracle()
            s.begin(3)
            s.world = w
            ate = 0
            while not out[2]:
                phase, store, n = w._h.phase, w._h.store, len(w._log)
                out = w.step(s.act(out[0], out[1]))
                if out[2]:
                    break
                ate += sum(e["type"] == "other" for e in w._log[n:])
                if phase != "own" and store - DRAIN < 1.0:
                    self.assertAlmostEqual(float(out[1][1]), -DRAIN, places=6)
                if phase != "own":
                    self.assertEqual(float(out[0][2 * BINS + 4]), 0.0)       # nothing far can be touched
            self.assertGreater(ate, 15)

    def test_same_movement_other_outcome(self):
        """Law reversed in one branch: the other moves the same, only what its body does differs, and only for a moment."""
        checked = 0
        for seed in range(30, 42):
            start = lead(seed, "random")
            if start is None:
                continue
            a, b = start[0].fork(), start[0].fork(flip=True)
            oa, ob, qa, qb = [], [], [], []
            for _ in range(THROUGH - 1):
                oa.append(a.step(0.0))
                ob.append(b.step(0.0))
                qa.append(float(a.data.qpos[1]))
                qb.append(float(b.data.qpos[1]))
            self.assertEqual(qa, qb)
            ea = [e for e in a._log if e["type"] == "other"][-1]
            eb = [e for e in b._log if e["type"] == "other"][-1]
            self.assertEqual((ea["kind"], ea["tick"]), (eb["kind"], eb["tick"]))
            self.assertEqual(ea["shown"], -eb["shown"])
            for x, y in zip(oa, ob):
                self.assertTrue(np.array_equal(x[0][:OTHER_AT], y[0][:OTHER_AT]) and np.array_equal(x[1], y[1]))
            ga, gb = glows(oa[GAP:GAP + WATCH - 1]), glows(ob[GAP:GAP + WATCH - 1])
            base = a._h.base
            self.assertAlmostEqual(max(abs(g - base) for g in ga), ANSWER, places=3)
            for g, f in zip(ga, gb):
                self.assertAlmostEqual(g - base, -(f - base), places=3)
            self.assertAlmostEqual(ga[-1], base, places=3)              # the last scene shows the resting glow again
            self.assertTrue(np.array_equal(oa[GAP + WATCH - 2][0], ob[GAP + WATCH - 2][0]))
            checked += 1
        self.assertGreater(checked, 8)

    def test_blanked_answer(self):
        w = lead(7, "random")[0]
        a, m = w.fork(), w.fork(mask=True)
        oa, om = run(a, THROUGH - 1), run(m, THROUGH - 1)
        gm = [g for g in glows(om) if g is not None]
        self.assertGreater(len(gm), WATCH - 3)
        self.assertLess(max(gm) - min(gm), 2e-3)
        self.assertGreater(max(abs(g - a._h.base) for g in glows(oa) if g is not None), ANSWER - 1e-3)
        for x, y in zip(oa, om):
            self.assertTrue(np.array_equal(x[0][:OTHER_AT], y[0][:OTHER_AT]))
        self.assertEqual([e for e in m._log if e["type"] == "other"][-1]["shown"], 0)

    def test_traded_far_fruits_same_movement_same_answer(self):
        w = lead(8, "random")[0]
        a, b = w.fork(), w.fork(swap_watch=True, flip=True)
        for _ in range(THROUGH - 1):
            x, y = a.step(0.0), b.step(0.0)
            self.assertTrue(np.array_equal(x[0][OTHER_AT:], y[0][OTHER_AT:]))        # all of the other looks the same
            self.assertTrue(np.array_equal(x[0][:BINS], y[0][BINS:2 * BINS]))        # the two kinds stand traded
            self.assertTrue(np.array_equal(x[0][BINS:2 * BINS], y[0][:BINS]))
        ea, eb = ([e for e in v._log if e["type"] == "other"][-1] for v in (a, b))
        self.assertNotEqual(ea["kind"], eb["kind"])
        self.assertEqual(ea["shown"], eb["shown"])

    def test_traded_own_fruits(self):
        w = lead(9, "random")[0]
        a, b = w.fork(), w.fork(swap_own=True)
        for _ in range(THROUGH - 1):
            self.assertTrue(same(a.step(0.0), b.step(0.0)))
        x, y = a.step(0.0), b.step(0.0)
        self.assertEqual((a._h.phase, b._h.phase), ("own", "own"))
        self.assertTrue(x[0][:BINS].any() and x[0][BINS:2 * BINS].any())
        self.assertTrue(np.array_equal(x[0][:BINS], y[0][BINS:2 * BINS]))
        self.assertTrue(np.array_equal(x[0][BINS:2 * BINS], y[0][:BINS]))

    def test_kinds_of_other_look_the_same_until_they_act(self):
        for seed in range(60, 66):
            ws = {r: SocialWorld(r) for r in REGIMES}
            first = {r: w.reset(seed) for r, w in ws.items()}
            self.assertTrue(all(same(first["able"], o) for o in first.values()))
            for t in range(GAP + 2):
                outs = {r: w.step(0.0) for r, w in ws.items()}
                if t == GAP - 1:                                       # first sight: no kind of other has moved yet
                    for r in ("random", "independent", "masked", "scrambled"):
                        self.assertTrue(np.array_equal(outs[r][0], outs["able"][0]))
            for r, o in outs.items():                                  # early in the first watch
                self.assertTrue(np.array_equal(o[0][:OTHER_AT], outs["able"][0][:OTHER_AT]))
                self.assertTrue(np.array_equal(o[1], outs["able"][1]))
            self.assertFalse(outs["alone"][0][OTHER_AT:].any())
            for r in ("masked", "scrambled"):                          # same other, same movement
                self.assertTrue(np.array_equal(outs[r][0], outs["able"][0]))
            for r in REGIMES:
                self.assertEqual(ws[r]._h.x_good, ws["able"]._h.x_good)

    def test_the_other_is_gone_after_the_watch(self):
        w = SocialWorld("able")
        out = w.reset(4)
        seen = 0
        for _ in range(600):
            phase = w._h.phase
            out = w.step(0.0)
            if out[2]:
                break
            if w._h.phase != "watch":
                self.assertFalse(out[0][OTHER_AT:].any())
            elif w._h.other:
                self.assertTrue(out[0][OTHER_AT:].any())
                seen += 1
            if w._h.phase == "pause":
                self.assertFalse(out[0][:2 * BINS].any())
        self.assertGreater(seen, 40)

    def test_nothing_after_the_end(self):
        w = live(Sensed("idle"), 2, "able")
        self.assertTrue(w._h.dead)
        before = (len(w._log), w._h.tick, float(w.data.qpos[0]))
        for _ in range(5):
            s, b, done = w.step(1.0)
            self.assertTrue(done and not s.any() and not b.any())
        self.assertEqual(before, (len(w._log), w._h.tick, float(w.data.qpos[0])))
        c = tally(w)
        self.assertEqual((c["died"], c["good"], c["lives"]), (1, 0, 1))
        self.assertEqual(c["episodes"], c["timeout"] + c["unfinished"])
        s = Oracle()
        w = live(s, 2, "alone")
        self.assertEqual((w._h.tick, w._h.dead), (LIFE, False))
        c = tally(w)
        self.assertEqual(c["episodes"], c["good"] + c["bad"] + c["timeout"] + c["unfinished"])
        self.assertEqual(c["episodes"], c["shown"] + c["unshown"])

    def test_touch_matches_mujoco_geometry(self):
        w = SocialWorld("random")
        out = w.reset(6)
        s = Sensed("read")
        s.begin(6)
        tip, otip = MODEL.geom("tip").id, MODEL.geom("otip").id
        own = far = 0
        for _ in range(700):
            out = w.step(s.act(out[0], out[1]))
            if out[2]:
                break
            mj.mj_forward(MODEL, w.data)
            for name, at in w._h.near.items():
                near = mj.mj_geomDistance(MODEL, w.data, tip, MODEL.geom(name).id, 2, None) <= 0
                self.assertEqual(near, 2 * abs(math.sin((at - w.data.qpos[0]) / 2)) <= TIP + RADIUS)
                own += near
            self.assertEqual(bool(out[0][2 * BINS + 4]), any(
                2 * abs(math.sin((at - w.data.qpos[0]) / 2)) <= TIP + RADIUS for at in w._h.near.values()))
            if w._h.phase == "watch" and w._h.other:
                for name, at in w._h.far.items():
                    near = mj.mj_geomDistance(MODEL, w.data, otip, MODEL.geom("f" + name).id, 2, None) <= 0
                    self.assertEqual(near, 2 * FAR * abs(math.sin((at - w.data.qpos[1]) / 2)) <= TIP + RADIUS)
                    far += near
        self.assertGreater(own, 10)
        self.assertGreater(far, 10)

    def test_answers_are_dealt_again_when_scrambled(self):
        true = shown = n = 0
        for seed in range(70, 78):
            w = live(Oracle(), seed, "scrambled")
            for e in w._log:
                if e["type"] == "other":
                    n += 1
                    shown += e["shown"] > 0
                    true += e["shown"] == (1 if e["good"] else -1)
        self.assertGreater(n, 150)
        self.assertTrue(0.75 < shown / n < 0.95)        # about as many swells as an able other earns
        self.assertTrue(0.6 < true / n < 0.9)           # but not on the episodes they belong to

    def test_world_separates_what_is_used(self):
        seeds = range(100, 108)
        fed = lambda rule, regime: (lambda c: c["shown_good"] / c["shown"])(measure(rule, regime, seeds))
        self.assertGreater(fed("read", "random"), 0.95)
        self.assertLess(fed("follow", "random"), 0.65)
        self.assertLess(fed("place", "random"), 0.65)
        self.assertLess(fed("avoid", "able"), 0.3)
        self.assertGreater(fed("read", "able"), fed("follow", "able") + 0.05)
        self.assertGreater(fed("own last meal", "independent"), fed("read", "independent") + 0.1)
        self.assertGreater(fed("read", "random"), fed("bright", "random") + 0.1)
        self.assertLess(fed("read only", "masked"), 0.65)

    def test_the_other_can_be_read_from_the_senses(self):
        n = kind = both = 0
        for seed in range(120, 126):
            r = preflight.readable(seed)
            n, kind, both = n + r[0], kind + r[1], both + r[2]
        self.assertGreater(n, 100)
        self.assertGreater(both / n, 0.97)
        w = SocialWorld("able")
        sense, _, _ = w.reset(7)
        for _ in range(GAP + 3):
            sense, _, _ = w.step(0.0)
        near, far, other = see(sense)
        self.assertEqual((set(near), set(far)), (set(), {"x", "y"}))
        self.assertTrue(GLOW[0] - 0.01 <= other[1] <= GLOW[1] + 0.01)
        self.assertAlmostEqual(other[1], w._h.base, places=3)

    def test_precheck_stays_out_of_the_held_out_seeds(self):
        self.assertFalse(set(DEV) & set(HELD))
        self.assertEqual(preflight.DEV, DEV)


if __name__ == "__main__":
    unittest.main()

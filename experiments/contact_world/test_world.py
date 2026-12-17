"""python -m unittest experiments.contact_world.test_world -v"""

import math
import unittest
import numpy as np
import mujoco as mj
from .world import ContactWorld, Yoked, MODEL, NSENSE, REGIMES, TASTE, MEAL, HARM, DRAIN, LIFE, RADIUS, TIP, wrap
from .evaluator import Prudent, Never, Oracle, Idle, Sensed, live, tally, measure, measure_sensed


def drive(world, script, ticks):
    """Step a world under a script; return the commands and everything the learner would have received."""
    cmds, outs = [], []
    for _ in range(ticks):
        u = script.act(world)
        cmds.append(u)
        outs.append(world.step(u))
    return cmds, outs


def same(a, b):
    return np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2]


class TestContactWorld(unittest.TestCase):
    def test_interface_gives_only_senses_and_body(self):
        w = ContactWorld()
        out = w.reset(1)
        self.assertEqual(len(out), 3)
        self.assertEqual((out[0].shape, out[0].dtype, out[1].shape), ((NSENSE,), np.float32, (2,)))
        out = w.step(0.3)
        self.assertEqual(len(out), 3)
        self.assertIsInstance(out[2], bool)
        for name in ("law", "x_good", "tick", "score", "regime_id", "info"):
            self.assertFalse(hasattr(out, name))

    def test_same_seed_same_life(self):
        a, ca = live(Prudent(), 5, "volatile", keep=True)
        b, cb = live(Prudent(), 5, "volatile", keep=True)
        self.assertEqual(ca, cb)
        self.assertEqual(a._log, b._log)

    def test_fork_is_an_exact_independent_copy(self):
        w = ContactWorld("volatile")
        w.reset(11)
        s = Prudent()
        s.begin(11)
        drive(w, s, 150)
        child, other = w.fork(), w.fork(future=999)   # an exact twin, and a branch with its own future
        cmds, _ = drive(w.fork(), s, 300)             # commands from a throwaway copy; the parent itself is untouched
        a = [w.step(u) for u in cmds]
        log_at_fork = len(child._log)
        b = [child.step(u) for u in cmds]            # the parent ran first: its randomness must not have moved the child's
        self.assertTrue(all(same(x, y) for x, y in zip(a, b)))
        self.assertEqual(w._log, child._log)
        self.assertGreater(len(child._log), log_at_fork)
        c = [other.step(u) for u in cmds]
        self.assertFalse(all(same(x, y) for x, y in zip(a, c)))

    def test_changed_branch_looks_the_same_until_contact(self):
        """Fork at a dark gap; flip the law in one branch; feed both the same commands."""
        checked = 0
        for seed in range(30, 60):
            w = ContactWorld("volatile")
            out = w.reset(seed)
            s = Prudent()
            s.begin(seed)
            while not out[2] and not (w._h.tick > 60 and w._h.phase == "gap" and w._h.dark):
                out = w.step(s.act(w))
            if out[2]:
                continue
            a, b = w.fork(), w.fork(flip=True)
            n0 = len(a._log)
            pilot = Never()
            pilot.begin(seed)
            pilot.feel(a)
            k = a._h.k
            while a._h.k == k:
                u = pilot.act(a)                      # commands come from branch a only
                oa, ob = a.step(u), b.step(u)
                if len(a._log) > n0:                  # first outcome: a fruit was taken
                    self.assertNotEqual(oa[1][1], ob[1][1])
                    break
                self.assertTrue(same(oa, ob))
            checked += 1
        self.assertGreater(checked, 20)

    def test_regimes_look_the_same_until_contact(self):
        for seed in range(80, 90):
            ws = [ContactWorld(r) for r in REGIMES]
            for w in ws:
                w.reset(seed)
            rng = np.random.default_rng(seed)
            for _ in range(400):
                u = float(rng.uniform(-1, 1))
                outs = [w.step(u) for w in ws]
                if any(any(e["type"] in ("bud", "fruit") for e in w._log) for w in ws):
                    break
                self.assertTrue(same(outs[0], outs[1]) and same(outs[0], outs[2]))

    def test_blanked_bud_gives_nothing(self):
        w = ContactWorld("volatile")
        w.reset(3)
        m = w.fork(mask=True)
        for world in (w, m):
            s = Prudent()
            s.begin(3)
            while not any(e["type"] == "bud" for e in world._log):
                world.step(s.act(world))
        self.assertEqual(abs([e for e in w._log if e["type"] == "bud"][0]["change"]), TASTE)
        self.assertEqual([e for e in m._log if e["type"] == "bud"][0]["change"], 0.0)

    def test_body_change_is_drain_plus_contact(self):
        w = ContactWorld("stable")
        w.reset(4)
        s = Oracle()
        s.begin(4)
        seen = set()
        for _ in range(300):
            n = len(w._log)
            _, body, _ = w.step(s.act(w))
            new = [e for e in w._log[n:] if e["type"] in ("bud", "fruit")]
            expect = -DRAIN + sum(e["change"] for e in new)
            if w._h.store < 1.0:
                self.assertAlmostEqual(float(body[1]), expect, places=6)
            seen.update(e["change"] for e in new)
        self.assertIn(MEAL, seen)
        self.assertNotIn(-HARM, seen)

    def test_nothing_after_the_end(self):
        w, _ = live(Idle(), 2, "volatile")
        self.assertTrue(w._h.dead)
        before = (len(w._log), w._h.tick, float(w.data.qpos[0]))
        for _ in range(5):
            s, b, done = w.step(1.0)
            self.assertTrue(done and not s.any() and not b.any())
        self.assertEqual(before, (len(w._log), w._h.tick, float(w.data.qpos[0])))
        c = tally(w)
        self.assertEqual((c["died"], c["good"], c["lives"]), (1, 0, 1))
        self.assertEqual(c["rounds"], c["timeout"] + c["unfinished"])
        w, _ = live(Oracle(), 2, "stable")
        self.assertEqual((w._h.tick, w._h.dead), (LIFE, False))

    def test_touch_matches_mujoco_geometry(self):
        w = ContactWorld("volatile")
        w.reset(6)
        s = Prudent()
        s.begin(6)
        hits = 0
        for _ in range(400):
            sense, _, _ = w.step(s.act(w))
            mj.mj_forward(MODEL, w.data)
            for name, at in w._h.place.items():
                near = mj.mj_geomDistance(MODEL, w.data, MODEL.geom("tip").id, MODEL.geom(name).id, 2, None) <= 0
                self.assertEqual(near, 2 * abs(math.sin((at - w.data.qpos[0]) / 2)) <= TIP + RADIUS[name])
                hits += near
            self.assertEqual(bool(sense[-2]), any(2 * abs(math.sin((at - w.data.qpos[0]) / 2)) <= TIP + RADIUS[n]
                                                    for n, at in w._h.place.items()))
        self.assertGreater(hits, 10)

    def test_dark_gap_shows_nothing_and_layout_ignores_the_law(self):
        w = ContactWorld("volatile")
        out = w.reset(9)
        s = Prudent()
        s.begin(9)
        dark = 0
        while not out[2]:
            out = w.step(s.act(w))
            if not out[2] and w._h.phase == "gap" and w._h.dark:
                self.assertFalse(out[0][:65].any())
                dark += 1
        self.assertGreater(dark, 20)
        flips = [e["flipped"] for e in w._log if e["type"] == "round" and e["dark"]]
        self.assertTrue(0.2 < np.mean(flips) < 0.8)
        self.assertFalse(any(e["flipped"] for e in w._log if e["type"] == "round" and not e["dark"]))

    def test_yoked_twin_feels_the_same_without_choosing(self):
        active, cmds = live(Prudent(), 21, "volatile", keep=True)
        twin = ContactWorld("volatile")
        twin.reset(21)
        y = Yoked(twin, cmds)
        rng = np.random.default_rng(0)
        for _ in cmds:
            y.step(float(rng.uniform(-1, 1)))          # what the passive learner "does" is dropped
        self.assertEqual(active._log, twin._log)

    def test_world_separates_ceiling_and_floor(self):
        seeds = range(100, 108)
        g = lambda S, r: measure(S, r, seeds)["gained_per_life"]
        self.assertGreater(g(Prudent, "volatile"), g(Never, "volatile") + 1)
        self.assertGreater(g(Never, "stable"), g(Prudent, "stable") + 1)
        self.assertGreater(g(Never, "irrelevant"), g(Prudent, "irrelevant") + 1)

    def test_solvable_from_the_learners_own_inputs(self):
        """The same legal scripts fed only (sense, body) must come close to the ones that read the hidden log."""
        seeds = range(120, 128)
        for mode, S, regime in (("after dark", Prudent, "volatile"), ("never", Never, "stable")):
            a, b = measure_sensed(mode, regime, seeds), measure(S, regime, seeds)
            self.assertEqual(a["died"], 0)
            self.assertGreater(a["gained_per_life"], 0.9 * b["gained_per_life"])
        w = ContactWorld("volatile")
        sense, _, _ = w.reset(7)
        for _ in range(8):
            sense, _, _ = w.step(0.0)
        seen = Sensed.see(sense)
        self.assertEqual(set(seen), set(w._h.place))
        for name, at in w._h.place.items():
            self.assertLess(abs(wrap(seen[name] - (at - w.data.qpos[0]))), 0.03)


if __name__ == "__main__":
    unittest.main()

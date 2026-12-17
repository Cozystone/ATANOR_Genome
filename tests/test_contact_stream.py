import unittest
import numpy as np
from experiments.contact_stream import observe, run


class Stream(unittest.TestCase):
    def test_hidden_channels(self):
        s = np.arange(70, dtype=np.float32)
        b = np.array([0.3, -0.01])
        x = observe(s, b)
        s[64:67] = -100
        np.testing.assert_array_equal(x, observe(s, b))
        self.assertEqual(len(x), 69)

    def test_only_executed_experience(self):
        class Body:
            def reset(self, seed):
                self.actions = []
                return np.zeros(70), np.ones(2), False

            def step(self, u):
                self.actions.append(u)
                n = len(self.actions)
                return np.full(70, n), np.ones(2), n == 3

        body = Body()
        choices = iter([0.1, -0.7, 0.5])
        rows = []

        def choose(x):
            x.fill(-10)
            return next(choices)

        self.assertEqual(run(body, 0, choose, lambda *row: rows.append(row)), 3)
        self.assertEqual(body.actions, [0.1, -0.7, 0.5])
        self.assertEqual(
            [(x[0], u, y[0]) for x, u, y in rows], [(0, 0.1, 1), (1, -0.7, 2)]
        )
        for bad in (np.nan, 2):
            with self.assertRaises(ValueError):
                run(body, 0, lambda x: bad, None)
            self.assertEqual(body.actions, [])

    def test_mujoco_wiring_only(self):
        from experiments.contact_world.world import ContactWorld

        rows = []
        ticks = run(ContactWorld(), 0, lambda _: 0.0, lambda *r: rows.append(r))
        self.assertGreater(ticks, 1)
        self.assertEqual(len(rows), ticks - 1)
        for (_, _, after), (before, _, _) in zip(rows, rows[1:]):
            np.testing.assert_array_equal(after, before)

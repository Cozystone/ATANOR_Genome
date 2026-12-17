import unittest, tempfile
from pathlib import Path
import numpy as np
from experiments.contact_learner import Learner
from experiments.stream_live import load, save


class Growth(unittest.TestCase):
    def test_resume(self):
        m = Learner(1, True, "metric")
        m.fast = np.zeros(70)
        x = np.linspace(0, 1, 69, dtype=np.float32)
        y = x[::-1].copy()
        m.update(x, 0.3, y)
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "state.npz"
            save(m, p)
            other = load(p)
            with self.assertRaises(FileExistsError):
                save(m, p)
            for _ in range(5):
                u = m.decide(x)
                self.assertEqual(u, other.decide(x))
                for a in [m, other]:
                    a.update(x, u, y)
                np.testing.assert_array_equal(
                    m.predict(y, [0, 0.2]), other.predict(y, [0, 0.2])
                )

    def test_shared_residual(self):
        m = Learner(2, True, "metric")
        m.fast = np.ones(70)
        x = np.zeros(69, dtype=np.float32)
        y = x.copy()
        y[0] = 1
        m.update(x, 1, y)
        np.testing.assert_array_equal(m.w[:, 0], 0)
        self.assertEqual(m.fast[0], 1)
        self.assertLess(m.fast[1], 1)

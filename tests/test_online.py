import unittest
import torch as t
from atcu.plastic import PlasticReadout
from experiments.pairs import stream


class OnlineTest(unittest.TestCase):
    @t.no_grad()
    def test_fast_update_without_slow_change(self):
        t.manual_seed(1)
        x, y = stream(4, 16, .8)
        for mode in ("joint", "rate", "delta"):
            m = PlasticReadout(mode)
            before = [p.clone() for p in m.parameters()]
            w = t.zeros_like(x[0])
            w1 = m.observe(w, x[0], y[0])
            self.assertFalse(t.equal(w, w1))
            self.assertFalse(w1.requires_grad)
            self.assertTrue(t.equal(w, t.zeros_like(w)))
            for old, new in zip(before, m.parameters()):
                t.testing.assert_close(old, new, atol=0, rtol=0)

    def test_delta_interference(self):
        x, y = stream(2, 32, .8)
        m = PlasticReadout("delta")
        w = m.observe(t.zeros_like(x[0]), x[0], y[0])
        w = m.observe(w, x[1], y[1])
        t.testing.assert_close(m(w, x[1]), y[1])
        t.testing.assert_close(m(w, x[0]), y[0] + .8 * (y[1] - .8 * y[0]))

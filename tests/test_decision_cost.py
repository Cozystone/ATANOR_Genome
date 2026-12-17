import unittest, json
from pathlib import Path
import torch as t
from experiments.free_contact import Free
from experiments.long_forecast import LongForecast
from experiments.false_taste import ROOT


class TestDecision(unittest.TestCase):
    def test_initial_and_near(self):
        t.manual_seed(11)
        m = Free(True)
        x = t.randn(4, 33, 32)
        f = LongForecast(m.head)
        ref = m.head(x)
        self.assertTrue(t.equal(ref, f(x)))
        f(x)[..., 1].sum().backward()
        self.assertIsNone(m.head[0].weight.grad)
        self.assertGreater(f.delta[-1].weight.grad.abs().sum(), 0)
        with t.no_grad():
            f.delta[-1].weight.fill_(1)
        self.assertTrue(t.equal(ref[..., 0], f(x)[..., 0]))

    def test_identical_past(self):
        for p in Path("results/decision").glob("*.json"):
            rows = json.loads(p.read_text())
            self.assertEqual(len(rows), 64)
            ref = ROOT / p.name
            if ref.exists():
                for a, b in zip(rows, json.loads(ref.read_text())):
                    for key in a.keys() & b.keys():
                        self.assertEqual(a[key], b[key])
            for r in rows:
                if not r.get("cost_pair"):
                    continue
                a, b = r["cost_pair"]
                self.assertLess(a[0], b[0])
                for d, x, y in [a, b]:
                    self.assertEqual(x[0], y[0])
                    if not x[0]:
                        self.assertEqual(x[1], -y[1])

    def test_equivariant(self):
        from experiments.symmetric import tie

        m = Free(True)
        tie(m)
        x = t.randn(2, 32)
        t.testing.assert_close(m.vision(x), m.vision(x.flip(-1)).flip(0))

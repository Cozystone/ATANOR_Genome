import json
import unittest
import torch as t
from experiments.forecast_gain import Modulated
from experiments.false_taste import ROOT
from experiments.free_contact import Free


class TestConflict(unittest.TestCase):
    def test_zero_adapter(self):
        t.manual_seed(13)
        model = Free(True).eval()
        z = t.randn(3, 12, 12)
        prev = t.randn(1, 3, 24)
        a, _ = model.cell(z, prev)
        cell = Modulated(model.cell)
        b, last = cell(z, prev)
        t.testing.assert_close(a, b)
        t.testing.assert_close(last[0], b[:, -1])
        b.square().mean().backward()
        self.assertIsNone(cell.base.weight_ih_l0.grad)
        self.assertGreater(cell.gain[-1].weight.grad.norm(), 0)

    def test_forks(self):
        files = [p for p in ROOT.glob("*.json") if not p.name.startswith("retention")]
        self.assertTrue(files)
        for p in files:
            rows = json.loads(p.read_text())
            self.assertEqual(len(rows), 64)
            for v in rows:
                if "conflict" not in v:
                    continue
                self.assertEqual(v["truth"], [False, 1])
                self.assertTrue(v["wrong"])
                self.assertGreater(v["near"], 0)
                self.assertEqual(v["conflict"][0], v["reversed"][0])
                if not v["conflict"][0]:
                    self.assertEqual(v["conflict"], v["reversed"])
                if "other_law" in v:
                    self.assertEqual(v["conflict"][0], v["other_law"][0])
                    if not v["conflict"][0]:
                        self.assertEqual(v["conflict"][1], -v["other_law"][1])

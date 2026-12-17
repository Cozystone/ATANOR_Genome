"""Verify summary conservation and causal intervention prefixes."""

import json
from pathlib import Path
import unittest
import torch as t
from experiments.free_assay import summarize
from experiments.free_contact import Free, WIDTH


class TestFreeContact(unittest.TestCase):
    def test_mask_pair(self):
        for p in Path("results/free_contact").rglob("*.json"):
            d = json.loads(p.read_text())
            for arm in d.values():
                self.assertEqual(len(arm["lives"]), 32)
                self.assertEqual(summarize(arm["lives"]), arm["summary"])
            for x, y in zip(d["volatile_own"]["lives"], d["volatile_mask"]["lives"]):
                for l in (x, y):
                    for r in l:
                        r.pop("recent_only", None)
                i = next((j for j, r in enumerate(x) if r["bud"]), len(x))
                self.assertEqual(x[:i], y[:i])
                if i < len(x):
                    self.assertTrue(y[i]["bud"])
                    self.assertEqual(x[i]["dark"], y[i]["dark"])
                else:
                    self.assertEqual(x, y)

    def test_blank(self):
        t.manual_seed(12)
        a, b = Free(), Free(True)
        b.load_state_dict(a.state_dict(), strict=False)
        x = t.zeros(2, 32)
        h = t.zeros(WIDTH)
        scores = a.predict(h, a.vision(x))
        t.testing.assert_close(scores, b.predict(h, b.vision(x)))
        t.testing.assert_close(scores, scores[:1].expand_as(scores))
        b.predict(h, b.vision(x))[0, 1].backward()
        self.assertGreater(b.bias.grad[0].norm(), 0)
        self.assertEqual(b.bias.grad[1:].norm(), 0)

import unittest
import json
from pathlib import Path


from experiments.rest_motor import alphabet, paths
from experiments.persistent_contact import traces
from experiments.recheck_report import check, summarize


class TestRecheck(unittest.TestCase):
    def test_motor(self):
        p = traces()
        old = paths()
        self.assertEqual(len(alphabet()), 33)
        for i, seq in enumerate(alphabet()):
            self.assertLessEqual(max(map(abs, seq)), 1 + 1e-8)
            self.assertAlmostEqual(float(p[i, -1, 1]), 0, places=5)
            self.assertAlmostEqual(
                float(p[i, -1, 0]), float(old[i, 15 + abs(i - 16), 0]), places=5
            )

    def test_prefix(self):
        for p in Path("results/recheck").glob("*_*.json"):
            rows = json.loads(p.read_text())
            self.assertEqual(64, len(rows))
            for r in rows:
                if r is None:
                    continue
                for move in (0, 1):
                    for ext in (0, 120):
                        a = r[f"{move}_{ext}_1"]
                        b = r[f"{move}_{ext}_2"]
                        self.assertEqual(a[0] > 0, b[0] > 0)
                        if a[0] == 0:
                            self.assertEqual(a, b)
                    for k in range(3):
                        a = r[f"{move}_0_{k}"]
                        b = r[f"{move}_120_{k}"]
                        if a[1] != "timeout":
                            self.assertEqual(a, b)
                        self.assertGreaterEqual(b[0], a[0])

    def test_confirmed_pairs(self):
        files = list(Path("results/recheck").glob("confirm_*.json"))
        self.assertEqual(len(files), 4)
        for f in files:
            rows = json.loads(f.read_text())
            self.assertTrue(check(summarize(rows)))
            for r in rows:
                if not r:
                    continue
                for site in [0, 1]:
                    for ext in [0, 120]:
                        for k in [1, 2]:
                            a, b = [r[f"{site}_{ext}_{i}"] for i in [k, k + 1]]
                            self.assertEqual(a[0] >= k, b[0] >= k)
                            if a[0] < k:
                                self.assertEqual(a, b)

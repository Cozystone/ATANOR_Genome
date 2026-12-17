"""Evaluate saved paired intervention summaries, including reproducibility."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results" / "private_sensing"


class TestPrivateSensing(unittest.TestCase):
    def test_registered(self):
        for seed in range(1, 4):
            first = json.loads((ROOT / f"{seed}.json").read_text())
            audit = json.loads((ROOT / f"audit{seed}.json").read_text())
            for noise in ("0.75", "0.95"):
                with self.subTest(seed=seed, noise=noise):
                    d = first[noise]
                    for key, value in d.items():
                        self.assertEqual(value, audit[noise][key])
                    a, b, c = d["own"]["mse"]
                    self.assertGreater(a, b)
                    self.assertGreater(b, c)
                    for key in ("same", "exchange", "random", "stale"):
                        self.assertGreaterEqual(d[key]["gain"], .01 if key == "stale" else .05)
                        self.assertGreater(d[key]["lower"], 0)
                        self.assertGreater(d["own"]["sign"], d[key]["sign"])

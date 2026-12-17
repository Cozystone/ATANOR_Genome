import numpy as np
from experiments.handover_report import gates


def test_adaptation_is_separate_from_transfer():
    sham = np.array([0.94, 0.98, 0.90, 0.90, 0.94, 0.99, 1.0])
    good = sham.copy()
    assert gates(good, sham)[:2] == (True, False)
    low = np.array([0.58, 0.78, 0.60, 0.60, 0.86, 0.99, 1.0])
    assert gates(low, sham)[:2] == (False, True)
    low[0] = 0.70
    assert gates(low, sham)[:2] == (False, False)

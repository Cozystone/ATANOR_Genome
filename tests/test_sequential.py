import numpy as np
from experiments.sequential_report import passed


def test_sequential_checks_each_window():
    old = np.full(5, 0.85)
    lag = np.full(5, 0.57)
    new = np.full(5, 0.81)
    assert passed(old, new, old, lag)
    for j in range(5):
        bad = old.copy()
        bad[j] -= 0.04
        assert not passed(bad, new, old, lag)
    assert not passed(old, np.full(5, 0.79), old, lag)
    assert not passed(old, new, old, np.full(5, 0.73))


def test_order_average():
    from experiments.sequential_report import decompose

    second, last, interaction = decompose(0.9, 0.7, 0.8, 0.4)
    np.testing.assert_allclose([second, last, interaction], [-0.3, -0.2, -0.2])

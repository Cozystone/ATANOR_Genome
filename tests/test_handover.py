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


def test_family_contains_exact_reference():
    from experiments.rigid_family import family
    from experiments.terminal import grid, delayed_grid

    data = np.array(list(family()))
    np.testing.assert_allclose(data[4], grid() + list(delayed_grid()), atol=1e-12)
    assert data.shape == (9, 4, 3, 14)
    assert np.isfinite(data).all()

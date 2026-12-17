import numpy as np
import torch
from experiments.trust_run import replace_travel, recenter


def test_no_true_displacement_in_experimental_histories():
    n = 3
    h = torch.randn(6 * n, 6)
    p = torch.randn(4 * n, 1)
    for j in (2, 4, 6):
        first = h[:, :j].clone()
        changed = first.clone()
        changed[: 4 * n, -1] += 100
        a, b = [replace_travel(row, p, n) for row in (first, changed)]
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(a[4 * n :], first[4 * n :])
        torch.testing.assert_close(a[: 4 * n, -1:], p)
        torch.testing.assert_close(a[:, :-1], first[:, :-1])


def test_swap_preserves_target_offset():
    rng = np.random.default_rng(3)
    old = rng.normal(size=(12, 3))
    new = rng.normal(size=(12, 5))
    goal = rng.normal(size=(6, 2))
    moved = recenter(goal, old, False, new, True)
    np.testing.assert_allclose(
        moved.ravel() - new[:, 1:3].sum(1), goal.ravel() - old[:, 1]
    )
    np.testing.assert_allclose(recenter(moved, new, True, old, False), goal)

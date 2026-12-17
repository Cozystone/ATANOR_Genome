import torch as t
from experiments.surface_state import read, step
from experiments.volatility import Controller


def test_one_fixed_direction_matches_original():
    for seed in [1, 2]:
        t.manual_seed(seed)
        cell = Controller().double().cell
        x = t.randn(12, 192, 6, dtype=t.float64)
        e = t.nn.functional.normalize(t.randn(12, 16, dtype=t.float64))
        ref = cell(x)[0]
        state = x.new_zeros(12, 16, 16)
        for i in range(192):
            state = step(cell, state, e, x[:, i])
            t.testing.assert_close(read(state, e), ref[:, i], atol=1e-12, rtol=1e-12)


def test_overlap_is_continuous():
    cell = Controller().cell
    e = t.tensor([[1.0, 0.0]])
    f = t.tensor([[0.8, 0.6]])
    z = t.randn(1, 2, 16)
    y = step(cell, z, e, t.randn(1, 6))
    t.testing.assert_close(read(y - z, f), 0.8 * read(y - z, e))

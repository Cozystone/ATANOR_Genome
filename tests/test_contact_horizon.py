import torch as t
from experiments.contact_horizon import sample, CENTRES, paths
from experiments.parallel_bodily import Temporal


def test_parallel_factual():
    t.manual_seed(524003)
    p = paths()
    for physical in (False, True):
        x, a, s, end, light, outs, lights, _ = sample(
            p, t.tensor(CENTRES).float(), 4, 32, True, True, physical=physical
        )
        assert x.shape == (4, 32, 2, 32)
        t.testing.assert_close(outs.gather(-1, a[..., None]).squeeze(-1), end)
        t.testing.assert_close(lights.gather(-1, a[..., None]).squeeze(-1), light)
        assert outs.min() >= 0 and outs.max() <= 1


def test_innovation_ignores_constant_drift():
    for n in (16, 24, 32):
        for drift in (0.0, -0.004, 0.01):
            seq = [drift] * n
            seq[n // 2] += 0.03
            t.testing.assert_close(Temporal.innovation(None, seq), t.tensor(0.03))

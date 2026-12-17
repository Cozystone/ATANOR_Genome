import numpy as np
import torch as t
from experiments.visual_timing import Gates, events


def test_irregular_previews_and_probes():
    p, h = events(np.random.default_rng(100), 192, 128)
    assert not (p & h).any()
    for a, b in zip(p.T, h.T):
        starts = np.flatnonzero(a)
        uses = np.flatnonzero(b)
        assert len(starts) - len(uses) in (0, 1)
        assert set(uses - starts[: len(uses)]) == {1, 2, 3}
        assert set(starts[1:] - uses[: len(starts) - 1]) == {1, 2, 3}


def test_future_error_can_shape_past_writes():
    with t.random.fork_rng():
        t.manual_seed(23)
        m = Gates()
        a, b = t.randn(2, 2, 5, 17)
        x = t.randn_like(a, requires_grad=True)
        _, state = m.step(x, b, t.zeros_like(x[0]))
        pred, _ = m.step(a, b, state)
        pred.square().mean().backward()
        assert x.grad[0].abs().sum() == 0
        assert x.grad[1].abs().sum() > 0
        assert m.net[2].weight.grad.abs().sum(1).min() > 0


def test_duplicate_evidence_no_change():
    m = Gates()
    a, b = t.randn(2, 2, 4, 17)
    t.testing.assert_close(m(a, b), m(a, b, (a - b).abs()))

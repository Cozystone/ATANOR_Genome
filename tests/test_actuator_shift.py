import torch as t
import numpy as np
from experiments.nonlinear import mapped, P, F, bend, ResponseNet
from experiments.surface import stream


def test_bend_invariants():
    for c in [-0.65, 0, 2.5]:
        assert np.allclose(bend(P, c), -bend(-P, c))
        assert np.allclose(bend(P[[0, -1]], c), P[[0, -1]])
        assert np.all(np.diff(bend(P, c)) > 0)


def test_same_first_observation():
    for i in (False, True):
        net = ResponseNet(i)
        h = t.zeros(3, 16)
        for actions in [P, F]:
            pred = mapped(net, h, actions)
            assert t.allclose(pred, pred[:1].expand_as(pred))
            assert t.allclose(pred, -pred.flip(1), atol=1e-6)
            assert t.isfinite(pred).all()


def test_no_surface_change():
    a = list(stream(901, 16, 48, stable=True))
    b = list(stream(901, 16, 48))
    for i, (x, y) in enumerate(zip(a, b)):
        assert np.array_equal(x[-1], y[-1])
        if i < 64 or i >= 128:
            assert t.equal(x[1], y[1])
        else:
            assert (x[2] == -y[2]).all()

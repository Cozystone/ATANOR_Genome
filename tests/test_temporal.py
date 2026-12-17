import numpy as np
import torch as t
from experiments.temporal import encode, signs
from experiments.motifs_test import Feedback, Moments, primitive


def test_primitive_counts():
    assert [len(primitive(p)) for p in [3, 6, 7]] == [6, 54, 126]
    a = signs(np.array([1, 1]), np.array([1, -1]))
    assert a[0, -1] == a[1, -1] and a[0, -2] != a[1, -2]


def test_update_matches_independent_ridge():
    rng = t.Generator().manual_seed(14)
    feedback = Feedback(3)
    keys = t.randn(3, 20, 16, generator=rng)
    events = t.randn(3, 20, 2, generator=rng)
    events[1] = 0
    for i in range(20):
        k = keys[:, i]
        feedback.update(k, feedback.read(k), events[:, i])
    for i in range(3):
        u, z = events[i].double().unbind(1)
        k = keys[i].double() * u[:, None]
        ref = t.linalg.solve(t.eye(16) + k.T @ k, k.T @ z)
        t.testing.assert_close(ref, feedback.weights[i], atol=1e-6, rtol=1e-6)


def test_no_command_no_update_and_causal_scale():
    f = Feedback(2)
    m = Moments(2)
    k = t.tensor([[-0.4], [0.2]])
    t.testing.assert_close(m.modal(k), k)
    event = t.tensor([[0.25, 0.125], [0.0, 0.0]])
    m.update(event)
    f.update(t.ones(2, 16), k, event, True)
    assert f.weights[1].count_nonzero() == 0
    t.testing.assert_close(m.modal(k), t.tensor([[-0.5], [0.2]]))
    x = t.randn(7, 3, 2)
    t.testing.assert_close(encode(x), encode(2 * x))

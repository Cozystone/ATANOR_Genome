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


def test_retention_gradient():
    import torch as t
    from experiments.terminal import retained_loss

    event = t.tensor([1.0, 0.0, 1.0, 0.0])
    prior = t.tensor([3.0, -3.0, -3.0, 3.0], requires_grad=True)
    for uniform in (False, True):
        logits = t.zeros(4, requires_grad=True)
        retained_loss(logits, event, prior, uniform).backward()
        p = prior.detach().sigmoid()
        w = t.where(event.bool(), p, 1 - p)
        if uniform:
            w = w.mean()
        t.testing.assert_close(logits.grad, ((0.5 - event) + w * (0.5 - p)) / 4)
        assert prior.grad is None

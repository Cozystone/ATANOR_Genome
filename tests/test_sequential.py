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


def test_incremental_proprioception():
    import torch as t
    from experiments.rotor import Rotor
    from experiments.terminal import proprio, delayed_grid

    commands = np.array([[0.39, -0.26, 0.055], [-0.13, 0.39, 0.0]])
    for b, q in enumerate(delayed_grid()):
        arm = Rotor(b, 2)
        trace = []
        arm.advance(np.zeros(2), 1, trace)
        for u, d in zip(commands.T, (3, 3, 7)):
            arm.advance(u, d, trace)
        increments = np.concatenate(trace, 1)
        np.testing.assert_allclose(increments.cumsum(1), commands @ q, atol=1e-12)
        x = t.tensor(commands)
        y = t.tensor(increments)
        pooled = proprio(x, y, True)
        assert t.equal(proprio(x, y, False)[:, 3:], y)
        for a, z in zip(pooled[:, 3:].split((3, 3, 8), 1), y.split((3, 3, 8), 1)):
            t.testing.assert_close(a.sum(1), z.sum(1))
            assert (a == a[:, :1]).all()

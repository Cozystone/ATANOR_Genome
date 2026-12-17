import torch as t
from experiments.prefix_geometry import estimate


def test_prefix():
    rng = t.Generator().manual_seed(4)
    z = t.randn(12, 5, 2, generator=rng, dtype=t.float64)
    y = t.randn(12, 5, 1, generator=rng, dtype=t.float64)
    out = estimate(z, y)
    assert not out[0].any()
    for i in range(1, len(z)):
        x = z[:i].transpose(0, 1)
        c = x.mT @ x
        ridge = c.diagonal(dim1=1, dim2=2).mean(1) / i
        slope = t.linalg.solve(
            c + ridge[:, None, None] * t.eye(2), x.mT @ y[:i].transpose(0, 1)
        )
        t.testing.assert_close(out[i], (z[i, None].transpose(0, 1) @ slope).squeeze(1))
    y[5:] += 100
    t.testing.assert_close(out[:6], estimate(z, y)[:6])
    assert not estimate(t.zeros_like(z), y).any()


def test_online_matches_batch():
    from experiments.prefix_geometry import Online

    rule = Online().double()
    x, y = t.randn(2, 12, 5, 17, dtype=t.float64)
    z = t.randn(12, 5, 2, dtype=t.float64)
    state = z.new_zeros(5, 16)
    model = t.nn.Sequential(*rule.children())
    signal = model(t.cat([x, y], -1)) - model(t.cat([y, x], -1))
    pred = []
    for a, b, sensor in zip(x, y, z):
        pred.append((rule.slope(state) * sensor).sum(-1, keepdim=True))
        state = rule(state, a, b, sensor)
    t.testing.assert_close(t.stack(pred), estimate(z, signal))


def test_retained_matches_training_and_gradient():
    from experiments.prefix_geometry import Retained

    rule = Retained().double()
    x, y = t.randn(2, 12, 5, 17, dtype=t.float64)
    z = t.randn(12, 5, 2, dtype=t.float64)
    state = z.new_zeros(5, 16)
    model = t.nn.Sequential(*rule.children())
    signal = model(t.cat([x, y], -1)) - model(t.cat([y, x], -1))
    pred = []
    for a, b, sensor in zip(x, y, z):
        pred.append((rule.slope(state) * sensor).sum(-1, keepdim=True))
        state = rule(state, a, b, sensor)
    seq = t.stack(pred)
    batch = estimate(z, signal, rule.logit)
    t.testing.assert_close(seq, batch)
    gradients = [
        t.autograd.grad(out.square().sum(), rule.logit)[0] for out in (batch, seq)
    ]
    t.testing.assert_close(*gradients)

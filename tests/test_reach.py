import torch
from experiments.reach import Motion


def test_motion_online_equals_ridge():
    rng = torch.Generator().manual_seed(123)
    net = Motion(True)
    x = torch.randn(80, 3, 19, generator=rng)
    a = torch.randn(80, 1, generator=rng)
    y = torch.randn(80, generator=rng)
    for j in (0, 40):
        pred, k = net(x[j : j + 40], a[j : j + 40])
        net.adapt(k, y[j : j + 40] - pred[:, 0])
    _, keys = net(x, a)
    design = keys[:, 0].double()
    ref = torch.linalg.solve(torch.eye(6) + design.T @ design, design.T @ y.double())
    torch.testing.assert_close(net.fast, ref, atol=1e-6, rtol=1e-6)


def test_unit_interaction_invariant_to_common_scale():
    x = torch.randn(10, 3, 19)
    a = torch.ones(10, 1)
    net = Motion(True)
    _, k = net(x, a)
    _, other = net(2 * x, a)
    torch.testing.assert_close(k[:, :, 2:], other[:, :, 2:])
    assert net(0 * x, a)[1].isfinite().all()

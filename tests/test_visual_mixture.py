import torch as t
from experiments.visual_mixture import mix, Products


def test_mixture_invertible_and_ambiguous():
    d, noise, angle = t.randn(3, 16, 1)
    m = mix(d, noise, angle)
    t.testing.assert_close(m, mix(-d, -noise, angle + t.pi))
    t.testing.assert_close(
        (m * t.cat([angle.cos(), angle.sin()], 1)).sum(1, keepdim=True), d
    )


def test_independent_mixture_history():
    model = Products(2)
    x = t.randn(4, 17)
    sensor = t.randn(4, 2, requires_grad=True)
    state = t.zeros(4, model.width)
    model.slope(model(state, x, -x, sensor))[0].sum().backward()
    assert sensor.grad[0].abs().sum() > 0 and not sensor.grad[1:].any()


def test_coupled_sensor_axis_for_audit_only():
    u, v, angle = t.randn(3, 64, 1)
    axis = mix(t.ones_like(u), t.ones_like(v), angle)
    sensor = mix(u, v, angle)
    t.testing.assert_close((sensor * axis).sum(1, keepdim=True), u + v)


def test_continuation_checkpoints_do_not_replace_parents():
    from experiments.visual_mixture import checkpoint

    names = {
        checkpoint(seed, varied, continued)
        for seed in (1, 2)
        for varied in (True, False)
        for continued in (True, False)
    }
    assert len(names) == 8
    assert "runs/mixture_1.pt" in names
    assert "runs/varmix_2.pt" in names

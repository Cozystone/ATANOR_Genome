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


def test_sensor_shifts_only_change_second_source():
    from experiments.shift_mix import transform

    d = t.tensor([1.0, -1.0, 1.0, -1.0])
    v = t.tensor([1.0, 1.0, -1.0, -1.0])
    assert t.equal(transform(d, v, 0), v)
    assert t.equal(transform(d, v, 1), v / 2)
    for stage, sign in [(2, 1), (3, -1)]:
        shifted = transform(d, v, stage)
        t.testing.assert_close(shifted.norm(), v.norm())
        assert sign * t.dot(d, shifted) > 0


def test_order_panel_keeps_distinct_models(monkeypatch):
    from experiments.visual_mixture import Mixture, Products

    model = Mixture.__new__(Mixture)
    model.n = 2
    model.rule = Products(2)
    paths = []

    def read(path, **kwargs):
        paths.append(path)
        return {
            k: t.full_like(v, len(paths)) for k, v in model.rule.state_dict().items()
        }

    monkeypatch.setattr(t, "load", read)
    model.compare_shifts(1, order_test=True)
    assert paths == [
        "runs/order_forward_raw_1.pt",
        "runs/order_reverse_raw_1.pt",
        "runs/order_forward_avg_1.pt",
        "runs/order_reverse_avg_1.pt",
    ]
    assert [m.keep[0].item() for m in model.snapshots] == [1, 2, 3, 4]
    assert not model.stats.any()


def test_backward_reconstruction_order_and_boundaries():
    from experiments.shift_mix import reconstruct

    z = t.arange(1.0, 7.0).requires_grad_()
    out = reconstruct(lambda x, d: 10 * x + d, t.zeros(2), z)
    t.testing.assert_close(out, t.tensor([321.0, 654.0]))
    out[1].backward()
    t.testing.assert_close(z.grad, t.tensor([0.0, 0.0, 0.0, 1.0, 10.0, 100.0]))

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


def test_forecast_path_starts_neutral_and_can_learn(monkeypatch):
    from types import SimpleNamespace
    from experiments.parallel_bodily import SelfForecast

    monkeypatch.setattr(
        "experiments.contact_horizon.load",
        lambda _: (SimpleNamespace(cell=t.nn.GRU(6, 16, batch_first=True)),),
    )
    m = SelfForecast(1)
    z, h = t.randn(3, 8), t.randn(3, 16)
    s, d, light = t.rand(3, 3)
    out = m.observe(h, z, s, d, light)
    t.testing.assert_close(out, m.trace(z, None, s, d, light))
    out.square().sum().backward()
    assert m.feedback.grad.norm() > 0
    assert all(p.grad is None for p in m.head.parameters())


def test_evidence_replays_own_commands_without_future_leak(monkeypatch):
    from types import SimpleNamespace
    from experiments.sequential_evidence import Evidence

    monkeypatch.setattr(
        "experiments.contact_horizon.load",
        lambda _: (SimpleNamespace(cell=t.nn.GRU(6, 16, batch_first=True)),),
    )
    t.manual_seed(566)
    m = Temporal(1)
    x, a, s, end, light, outs, lights, d = sample(
        paths(), t.tensor(CENTRES).float(), 12, 16, True, True, actor=Evidence(m)
    )
    h = t.zeros(1, 12, 16)
    with t.no_grad():
        for j in range(16):
            z = m.sense(x[:, j, None], t.arange(33))
            score = m.predict(
                h[0, :, None].expand(-1, 33, -1), z, s[:, j, None].expand(-1, 33)
            )
            assert t.equal(score[..., 0].argmax(-1), a[:, j])
            z0 = m.sense(x[:, j], a[:, j])
            obs = m.trace(
                z0, a[:, j], s[:, j], d[t.arange(12), j, a[:, j]], light[:, j]
            )
            _, h = m.cell(obs[:, None], h)


def test_continuous_store_absorbs_death(monkeypatch):
    from types import SimpleNamespace
    from experiments.sequential_evidence import Evidence
    from experiments.contact_world.world import START

    monkeypatch.setattr(
        "experiments.contact_horizon.load",
        lambda _: (SimpleNamespace(cell=t.nn.GRU(6, 16, batch_first=True)),),
    )
    t.manual_seed(567)
    m = Temporal(1)
    x, a, s, end, *_ = sample(
        paths(), t.tensor(CENTRES).float(), 12, 32, True, True, actor=Evidence(m, True)
    )
    assert (s[:, 0] == START).all()
    assert (s == 0).any()
    t.testing.assert_close(s[:, 1:], t.where(s[:, :-1] > 0, end[:, :-1], 0.0))


def test_empty_field_has_only_time_cost(monkeypatch):
    from types import SimpleNamespace
    from experiments.sequential_evidence import Evidence
    from experiments.parallel_bodily import Motor
    from experiments.contact_world.world import DRAIN

    monkeypatch.setattr(
        "experiments.contact_horizon.load",
        lambda _: (SimpleNamespace(cell=t.nn.GRU(6, 16, batch_first=True)),),
    )
    m = Motor(1)
    x, a, s, end, light, outs, lights, d = sample(
        paths(), t.tensor(CENTRES).float(), 8, 8, True, True, actor=Evidence(m)
    )
    assert not x[:, 0].any() and not d[:, 0].any()
    duration = 16 + (t.arange(33) - 16).abs()
    t.testing.assert_close(outs[:, 0], (s[:, 0, None] - duration * DRAIN).clamp(0, 1))
    t.testing.assert_close(end, outs.gather(-1, a[..., None]).squeeze(-1))


def test_scenes_deplete_and_shift_without_new_layout(monkeypatch):
    from types import SimpleNamespace
    from experiments.persistent_scenes import Scenes

    monkeypatch.setattr(
        "experiments.contact_horizon.load",
        lambda _: (SimpleNamespace(cell=t.nn.GRU(6, 16, batch_first=True)),),
    )
    m = Temporal(1)

    # Fixture controller only. Command 21 moves about one radian.
    def score(h, z, s):
        out = t.zeros(*s.shape, 2)
        out[:, 21, 0] = 1
        return out

    monkeypatch.setattr(m, "predict", score)
    p = paths()
    c = t.tensor(CENTRES).float()
    pos = t.tensor([[[2.4, -1.6, 1.0], [1.0, -1.0, 2.0]]])
    flags = t.zeros(1, 2, dtype=t.bool)
    rule = t.zeros(1, 1, dtype=t.long)
    x, a, s, end, light, outs, lights, d = Scenes(m).generate(
        p, c, pos, t.ones(1, 2) * 0.6, flags, flags, rule, rule
    )
    t.testing.assert_close(d[0, 0, 21], t.tensor(-0.03))
    angle = (2.4 - p[21, 20, 0] - c + t.pi) % (2 * t.pi) - t.pi
    t.testing.assert_close(x[0, 1, 0], (-0.5 * (angle / 0.16).square()).exp())
    t.testing.assert_close(outs.gather(-1, a[..., None]).squeeze(-1), end)


def test_joint_permutation_and_initial_equivalence(monkeypatch):
    from types import SimpleNamespace
    from experiments.parallel_bodily import Joint

    monkeypatch.setattr(
        "experiments.contact_horizon.load",
        lambda _: (SimpleNamespace(cell=t.nn.GRU(6, 16, batch_first=True)),),
    )
    t.manual_seed(51)
    base = Temporal(1)
    t.manual_seed(51)
    m = Joint(1)
    x = t.randn(4, 33, 25)
    t.testing.assert_close(base.head(x), m.head(x))
    m.head(x).square().mean().backward()
    assert m.head.link.grad.norm() > 0
    with t.no_grad():
        m.head.link.normal_()
    order = t.randperm(33)
    t.testing.assert_close(m.head(x[:, order]), m.head(x)[:, order])


def test_contact_gate_boundary_and_empty_denominator():
    from experiments.contact_gates import gate
    import pytest

    base = dict(
        lives=64,
        died=6,
        rounds=100,
        checks=20,
        rounds_known=40,
        checks_known=10,
        gained_per_life=11.3,
        after_check=10,
        after_check_good=9,
        after_bad=5,
        after_bad_good=4,
    )
    data = {
        "two": {"volatile": dict(base, checks=40), "stable": base, "irrelevant": base},
        "mask": {"volatile": dict(base, after_check_good=6)},
    }
    assert gate(data)[2] == []
    data["two"]["volatile"].update(died=7, after_check=0)
    assert gate(data)[2] == ["survival", "checked"]
    base["lives"] = 63
    with pytest.raises(ValueError):
        gate(data)


def test_endpoint_curve_is_causal_and_counts_returns():
    from experiments.parallel_bodily import curve_loss

    labels = t.tensor([[0, 1, 0]])
    changed = labels[:, :, None] != labels[:, None, :]
    scores = t.zeros(1, 3, 2, requires_grad=True)
    curve_loss(scores, changed).backward()
    assert scores.grad[0, 0, 0] < 0 and scores.grad[0, 0, 1] > 0
    assert not scores.grad[0, 2].any()

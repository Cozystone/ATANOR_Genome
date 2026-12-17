import torch as t
from experiments.modulate import Modulator, recall
from experiments.surface_state import step


def test_swap_and_gradient():
    t.manual_seed(77)
    m = Modulator()
    core = t.nn.GRU(6, 16, batch_first=True).requires_grad_(False)
    s = t.randn(3, 2, 16, 16)
    e = t.nn.functional.normalize(t.randn(3, 2, 16), dim=-1)
    c = t.randn(3, 2, 16)
    obs = t.randn(3, 6)
    h = recall(s, e)
    new, ctx = m.update(core, s, e, h, obs, c)
    other, ctx2 = m.update(core, s.flip(1), e.flip(1), h.flip(1), obs, c.flip(1))
    t.testing.assert_close(new, other.flip(1))
    t.testing.assert_close(m.weights(ctx), m.weights(ctx2).flip(1))
    full, _ = m.update(core, s, e, h, obs, c, True)
    t.testing.assert_close(full[:, 0], step(core, s[:, 0], e[:, 0], obs))
    (recall(new, e) * m.weights(ctx).unsqueeze(-1)).sum().backward()
    assert (m.out.weight.grad.norm(dim=1) > 0).all()


def test_recurring_matches_stream():
    from experiments.modulate import batch

    maps = t.stack([t.eye(16)] * 2)
    t.manual_seed(5)
    x, a = batch(64, 64, maps)
    rng = t.get_rng_state()
    t.manual_seed(5)
    y, b = batch(64, 64, maps, t.Generator().manual_seed(91))
    assert t.equal(rng, t.get_rng_state())
    assert t.equal(x, y)
    assert t.equal(a[:, :, [0, 4]], b[:, :, [0, 4]])
    assert not t.equal(a, b)


def test_competing_writes():
    model = Modulator(True)
    x = t.randn(9, 2, 16)
    w = model.writes(x)
    t.testing.assert_close(w.sum(1), t.ones(9))
    t.testing.assert_close(w.flip(1), model.writes(x.flip(1)))
    w[:, 0].sum().backward()
    assert model.out.weight.grad[1].norm() > 0


def test_interaction_uses_same_capacity_and_is_exchangeable():
    m = Modulator(interaction=True)
    m.load_state_dict(Modulator(True).state_dict(), strict=True)
    core = t.nn.GRU(6, 16, batch_first=True)
    s = t.randn(4, 2, 16, 16)
    e = t.randn(4, 2, 16)
    c = t.zeros(4, 2, 16)
    h = recall(s, e)
    obs = t.randn(4, 6)
    a, b = m.update(core, s, e, h, obs, c)
    x, y = m.update(core, s.flip(1), e.flip(1), h.flip(1), obs, c)
    t.testing.assert_close(a, x.flip(1))
    t.testing.assert_close(b, y.flip(1))
    _, z = m.update(core, s, e, h, t.zeros_like(obs), c)
    t.testing.assert_close(m.writes(z), t.full((4, 2), 0.5))

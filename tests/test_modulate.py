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


def test_selection_forks_change_only_read():
    import numpy as np
    from experiments.selection import fork_states

    h = t.arange(12).reshape(6, 2, 1)
    belief = t.full((6, 1), -1)
    original = h.clone()
    for order in (np.array([0, 1]), np.array([1, 0])):
        base, right, wrong = fork_states(h, belief, order).chunk(3)
        assert t.equal(base, belief)
        assert t.equal(h, original)
        for i in range(6):
            assert right[i] == h[i, order[i // 3]]
            assert wrong[i] == h[i, 1 - order[i // 3]]


def test_shared_allocation():
    from experiments.modulate import variant

    for base in ("competitive", "interaction"):
        original = variant(base)
        shared = variant("shared_" + base)
        shared.load_state_dict(original.state_dict())
        c = t.randn(4, 2, 16)
        assert t.equal(shared.writes(c), original.weights(c))
        shared.writes(c)[:, 0].sum().backward()
        assert shared.out.weight.grad[0].norm() > 0
        assert not shared.out.weight.grad[1].any()


def test_sequential_motion_matches_parallel():
    from experiments.own_first import movement
    from experiments.modulate import batch
    from experiments.ongoing import mechanics

    t.manual_seed(493001)
    g = t.Generator().manual_seed(495001)
    maps = t.stack([t.eye(16)] * 2)
    cue, body, u, v, sign = batch(64, 64, maps, g, stream=True)
    t.manual_seed(493001)
    g.manual_seed(495001)
    x, target = batch(64, 64, maps, g)
    assert t.equal(x, cue)
    matrix = mechanics()[body]
    vel = t.zeros(64, 1)
    rows = []
    for j in range(64):
        obs, vel = movement(matrix, vel, u[:, j], v[:, j], sign[:, j])
        rows.append(obs)
    t.testing.assert_close(t.stack(rows, 1), target, rtol=1e-6, atol=1e-6)


def test_local_error_has_no_identity_cue():
    from experiments.modulate import variant

    model = variant("local_error")
    cell = t.nn.GRU(6, 16, batch_first=True)
    s = t.randn(4, 2, 16, 16)
    e = t.randn(4, 2, 16)
    c = t.zeros(4, 2, 16)
    h = recall(s, e)
    obs = t.randn(4, 6)
    _, a = model.update(cell, s, e, h, obs, c)
    _, b = model.update(cell, s.flip(1), e.flip(1), h.flip(1), obs, c)
    t.testing.assert_close(a, b.flip(1))
    model.weights(a)[:, 0].sum().backward()
    assert model.forecast.weight.grad.norm() > 0
    obs[:, 0] = 0
    _, zero = model.update(cell, s, e, h, obs, c)
    t.testing.assert_close(zero[:, 0], zero[:, 1])


def test_stop_write_blocks_only_credit():
    from experiments.modulate import variant

    cell = t.nn.GRU(6, 16, batch_first=True).requires_grad_(False)
    s = t.randn(4, 2, 16, 16)
    e = t.randn(4, 2, 16)
    c = t.randn(4, 2, 16)
    h = recall(s, e)
    obs = t.randn(4, 6)
    for name in ("shared_competitive", "local_error"):
        base = variant(name)
        m = variant("stop_" + name)
        m.load_state_dict(base.state_dict())
        original, a = base.update(cell, s, e, h, obs, c)
        stopped, b = m.update(cell, s, e, h, obs, c)
        assert t.equal(original, stopped) and t.equal(a, b)
        assert original.requires_grad and not stopped.requires_grad
        m.weights(b)[:, 0].sum().backward()
        assert m.out.weight.grad[0].norm() > 0


def test_risk_equals_squared_mixture_error_plus_variance():
    from experiments.modulate import individual_risk

    pred = t.randn(64, 2, 1)
    w = t.randn(64, 2).softmax(1)
    obs = t.randn(64, 6)
    y = pred[:, :, 0] * obs[:, :1]
    mean = (w * y).sum(1)
    var = (w * (y - mean[:, None]).square()).sum(1)
    t.testing.assert_close(
        individual_risk(pred, w, obs), var + (mean - obs[:, 1:4].sum(1)).square()
    )


def test_motor_copy_controls_preserve_observation():
    from experiments.motor_copy import controls

    x = t.arange(24).view(4, 6)
    p = t.tensor([2, 0, 3, 1])
    mixed, other = controls(x, p)
    assert t.equal(other, x[p])
    assert t.equal(mixed[:, [0, 4]], other[:, [0, 4]])
    assert t.equal(mixed[:, [1, 2, 3, 5]], x[:, [1, 2, 3, 5]])


def test_prospective_loop():
    from experiments.modulate import variant

    m = variant("prospective")
    cell = t.nn.GRU(6, 16, batch_first=True)
    state = t.randn(12, 2, 16, 16)
    cue = t.nn.functional.normalize(t.randn(12, 2, 16), dim=-1)
    h = recall(state, cue)
    c = t.randn(12, 2, 16)
    obs = t.randn(12, 6)

    def forward():
        return m.update(cell, state, cue, h, obs, c)

    plain, context = forward()
    m.weights(context)[:, 0].sum().backward()
    assert m.gain.grad.norm() > 0 and m.monitor.weight.grad is None
    with t.no_grad():
        m.gain.fill_(1)
    active, a = forward()
    assert not t.equal(plain, active)
    assert not t.equal(m.weights(context), m.weights(a))
    m.muted = True
    restored, r = forward()
    assert t.equal(plain, restored) and t.equal(context, r)


def test_only_persistence_uses_prior_logit():
    from experiments.modulate import variant

    cell = t.nn.GRU(6, 16, batch_first=True)
    state = t.randn(8, 2, 16, 16)
    cue = t.randn(8, 2, 16)
    h = recall(state, cue)
    obs = t.randn(8, 6)
    c = t.zeros(8, 2, 17)
    m = variant("persistent")
    other = variant("immediate")
    other.load_state_dict(m.state_dict())
    _, a = m.update(cell, state, cue, h, obs, c)
    _, b = other.update(cell, state, cue, h, obs, c)
    assert t.equal(a, b)
    c[:, 0, -1] = 1
    _, x = m.update(cell, state, cue, h, obs, c)
    _, y = other.update(cell, state, cue, h, obs, c)
    assert t.equal(b, y)
    assert (m.weights(x)[:, 0] > m.weights(a)[:, 0]).all()
    m.weights(x)[:, 0].sum().backward()
    assert m.innovation.grad.abs() > 0


def test_relative_is_equivariant_and_ties_if_no_command():
    from experiments.modulate import variant

    m = variant("risk_relative")
    assert m.relative and m.swap is None
    assert variant("risk_misassigned").swap is not None
    cell = t.nn.GRU(6, 16, batch_first=True)
    s = t.randn(4, 2, 16, 16)
    e = t.randn(4, 2, 16)
    h = recall(s, e)
    obs = t.randn(4, 6)
    ctx = t.zeros_like(h)
    _, x = m.update(cell, s, e, h, obs, ctx)
    _, y = m.update(cell, s.flip(1), e.flip(1), h.flip(1), obs, ctx)
    t.testing.assert_close(x, y.flip(1))
    obs[:, 0] = 0
    _, z = m.update(cell, s, e, h, obs, ctx)
    t.testing.assert_close(z[:, 0], z[:, 1])


def test_uncertain_schedule_holds_other_draws_fixed():
    from experiments.modulate import batch

    def draw(r):
        t.manual_seed(493001)
        data = batch(
            64, 64, t.stack([t.eye(16)] * 2), t.Generator().manual_seed(495001), True, r
        )
        return *data, t.get_rng_state()

    a = draw(None)
    b = draw(t.Generator().manual_seed(506001))
    for i in (0, 1, 2, 3, 5):
        assert t.equal(a[i], b[i])
    assert t.equal(a[4][:, 0], b[4][:, 0])
    assert not t.equal(a[4], b[4])


def test_continuity_only_carries_values():
    from experiments.long_exposure import boundary

    s = t.randn(3, 2, 16, 16, requires_grad=True)
    c = t.randn(3, 2, 16, requires_grad=True)
    for carry in (False, True):
        for x, y in zip(boundary(s, c, carry), (s, c)):
            assert not x.requires_grad
            assert t.equal(x, y if carry else t.zeros_like(y))


def test_agreement_has_no_initial_effect_and_is_symmetric():
    from experiments.modulate import variant

    cell = t.nn.GRU(6, 16, batch_first=True)
    s = t.randn(4, 2, 16, 16)
    e = t.nn.functional.normalize(t.randn(4, 2, 16), dim=-1)
    h = recall(s, e)
    obs = t.randn(4, 6)
    c = t.randn_like(h)
    m = variant("agreement")
    base = variant("continued")
    base.load_state_dict({k: v for k, v in m.state_dict().items() if k != "agreement"})
    x, y = m.update(cell, s, e, h, obs, c)
    a, b = base.update(cell, s, e, h, obs, c)
    assert t.equal(x, a) and t.equal(y, b)
    y.sum().backward()
    assert m.agreement.grad.norm() > 0
    with t.no_grad():
        m.agreement.fill_(1)
    _, z = m.update(cell, s, e, h, obs, c)
    _, other = m.update(cell, s.flip(1), e.flip(1), h.flip(1), obs, c.flip(1))
    t.testing.assert_close(z, other.flip(1))
    assert not t.equal(z, y)


def test_self_weight_matches_initial_and_detaches_report():
    from experiments.modulate import variant

    t.manual_seed(7)
    base = variant("continued")
    head = t.nn.Linear(16, 1)
    t.manual_seed(7)
    m = variant("self_weight")
    assert t.equal(m.motor_head.weight, head.weight)
    cell = t.nn.GRU(6, 16, batch_first=True)
    s = t.randn(4, 2, 16, 16)
    e = t.nn.functional.normalize(t.randn(4, 2, 16), dim=-1)
    h = recall(s, e)
    obs = t.randn(4, 6)
    c = t.randn_like(h)
    a, b = base.update(cell, s, e, h, obs, c)
    x, y = m.update(cell, s, e, h, obs, c)
    assert t.equal(a, x) and t.equal(b, y)
    with t.no_grad():
        m.feedback.normal_()
    _, v = m.update(cell, s, e, h, obs, c)
    _, w = m.update(cell, s.flip(1), e.flip(1), h.flip(1), obs, c.flip(1))
    t.testing.assert_close(v, w.flip(1))
    v.sum().backward()
    assert (m.feedback.grad.norm(dim=1) > 0).all()
    assert m.motor_head.weight.grad is None


def test_preference_changes_are_per_life():
    from experiments.preference_audit import metrics

    w = t.zeros(192, 2)
    w[64:128, 0] = 1
    assert metrics(w) == [0.5, 0.5, 0.5, 0.5]


def test_causal_command_forecast():
    from experiments.modulate import movement_errors, variant

    obs = t.zeros(8, 6)
    coeff = t.randn(8, 2, 3)
    assert not movement_errors(coeff, obs).any()
    obs[:, 4] = 1
    error = movement_errors(coeff, obs)
    assert not error[..., 0].any()
    t.testing.assert_close(error[..., 1], coeff[..., 2].square())
    core = t.nn.GRU(6, 16, batch_first=True)
    s = t.randn(8, 2, 16, 16)
    e = t.randn(8, 2, 16)
    h = recall(s, e)
    for name in ("both_moves", "first_only"):
        m = variant(name)
        _, ctx = m.update(core, s, e, h, obs, t.zeros_like(h))
        ctx.sum().backward()
        assert (m.response_gain.grad[1].norm() > 0).item() == (name == "both_moves")
        assert m.response_head.weight.grad is None


def test_shared_targets_within_both_ranges():
    from experiments.gear_audit import shared_scene, grid

    q = grid()
    images = []
    for row in q:
        t.manual_seed(812)
        img, g, _, _ = shared_scene(lambda x: x, row.expand(32, -1))
        assert (g.abs() >= row[2] * 0.26 - 0.19).all()
        assert (g.abs() <= row[2] * 0.26 + 0.19).all()
        images.append(img)
    t.testing.assert_close(*images)


def test_hard_ranges_equalize_recoverability():
    from experiments.gear_audit import coverage, hard_range, overlap
    import numpy as np

    for body in range(2):
        np.testing.assert_allclose(
            coverage(hard_range(body), body), [[1, 0], [1, 1], [0, 1]], atol=1e-9
        )
    assert coverage(overlap(), 0)[0, 1] == 0
    assert coverage(overlap(), 1)[0, 1] > 0.99


def test_ceiling_distinguishes_distributions():
    from experiments.reach_ceiling import bound, grid, hard_range

    for b in (0, 1):
        c = float(grid()[b, 2]) * 0.26
        rest, upper = bound(hard_range(b), b)
        assert abs(rest - 0.75) < 1e-8 and 0.75 < upper < 0.751
        assert bound((c - 0.19, min(c + 0.19, 1)), b)[0] > 0.8

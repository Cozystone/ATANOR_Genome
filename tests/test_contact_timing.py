import torch as t
from experiments.contact_timing import roll


def test_future_read_depends_on_past_after_frozen_motion():
    x = t.ones(2, 3, 1, 1, requires_grad=True)
    d = t.ones(3, 1, 3)
    weight = t.tensor(2.0)

    def gates(*args):
        return (t.full_like(x[0], 0.5),) * 2

    out = roll(gates, lambda state, delta: state * weight + delta, x, None, None, d)
    out[1].sum().backward()
    assert x.grad[1, 0].item() == 2
    assert not x.grad[1, 1:].any()
    assert not x.grad[0, 2].any()
    assert weight.grad is None


def test_joint_motion_changes_only_registered_lanes():
    from experiments.contact_timing import JointTiming

    model = JointTiming.__new__(JointTiming)
    model.n = 2
    model.codebook = t.ones(6, 2, 17)
    model.single = lambda x, z: x + z
    model.motion = lambda x, z: x + 2 * z
    model.move(t.ones(12))
    t.testing.assert_close(
        model.codebook[:, :, 0], t.tensor([0.0, -1, 0, 0, -1, 1])[:, None].expand(6, 2)
    )


def test_consistency_matches_signed_travel_without_teacher_gradients():
    from experiments.contact_timing import consistency

    x = t.zeros(2, 4, 5, 1)
    d = t.tensor([1.0, -2.0, 3.0]).expand(4, 5, 3)
    scale = t.tensor(1.0, requires_grad=True)
    teacher = lambda x, z: x + scale * z
    assert consistency(teacher, teacher, x, d).item() == 0
    student = t.tensor(0.5, requires_grad=True)
    loss = consistency(lambda x, z: x + student * z, teacher, x, d)
    loss.backward()
    assert loss.item() == 1 and student.grad.item() == -4
    assert scale.grad is None


def test_online_motion_is_individual_and_relative_at_rest():
    from experiments.online_motion import Online
    from experiments.visual_remap import Remap

    model = Online.__new__(Online)
    model.single = Remap().requires_grad_(False)
    model.n = 3
    model.relative = True
    model.delta = t.nn.Parameter(t.randn(2, 3, 17, 64))
    model.codebook = t.randn(6, 3, 17)
    model.state = model.codebook[model.lanes].clone()
    expected = model.single(model.codebook[:5], t.zeros(5, 3, 1))
    with t.no_grad():
        model.move(t.zeros(18, 1))
        t.testing.assert_close(model.codebook[:5], expected)
        model.move(t.ones(18, 1))
    grad = t.autograd.grad(model.state[0, 1].sum(), model.delta)[0]
    assert grad[0, 1].abs().sum() > 0
    assert not grad[1].any() and not grad[0, [0, 2]].any()


def test_meta_motion_updates_after_outcome_and_stays_individual():
    from experiments.meta_motion import MetaMotion, Rule
    from experiments.visual_remap import Remap

    m = MetaMotion.__new__(MetaMotion)
    m.n = 3
    m.rule = Rule()
    m.single = Remap()
    m.audit = []
    m.codebook = t.zeros(6, 3, 17)
    m.weight = t.zeros(2, 3, 17)
    m.view = t.zeros_like(m.weight)
    m.history = t.zeros(2, 3, 5)
    m.logit = t.zeros(2, 3)
    mask = object()
    m.last = mask
    with t.no_grad():
        m.rule.net[0].weight.zero_()
        m.rule.net[0].bias.zero_()
        m.rule.net[0].weight[0, -1] = 1
        m.rule.net[-1].weight[17, 0] = 1
        m.move(t.ones(18))
        before = m.codebook.clone()
        labels = t.zeros(6, 3)
        labels[1, 0] = 1
        m.learn(labels)
        assert m.last is mask
        t.testing.assert_close(before, m.codebook)
        assert m.weight.count_nonzero() == 1
        m.move(t.ones(18))
        assert m.codebook[1, 0, 0] < m.codebook[2, 0, 0]
        t.testing.assert_close(m.codebook[1, 1:], m.codebook[2, 1:])

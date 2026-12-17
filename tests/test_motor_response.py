import torch as t
from experiments.response import Response


def test_cold_start_and_zero_motion():
    m = Response(3, "cpu")
    p = m.predict()
    m.observe(t.tensor([1.0, 0.0, -0.5]), t.tensor([0.4, 0.0, 0.3]))
    assert p.equal(t.zeros(3))
    t.testing.assert_close(m.predict(), t.tensor([0.4, 0.0, -0.6]))
    m.observe(t.tensor([0.0, 1.0, 0.0]), t.tensor([0.0, -0.4, 0.0]))
    t.testing.assert_close(m.predict(), t.tensor([0.4, -0.4, -0.6]))


def test_causal_prefix_and_independent_lives():
    m = Response(2, "cpu")
    actions = t.tensor([[0.5, -0.1], [0.25, 0.4], [0.0, 0.2]])
    moves = t.tensor([[0.3, 0.2], [-0.1, 0.4], [0.0, 0.2]])
    for i in range(3):
        if i:
            expected = (actions[:i] * moves[:i]).sum(0) / actions[:i].square().sum(0)
            t.testing.assert_close(m.predict(), expected)
        m.observe(actions[i], moves[i])


def test_no_displacement_evidence_from_idle():
    from experiments.free_eye import normalized

    u, z = normalized(t.tensor([0.0, 0.25, -0.5]), t.tensor([0.0, 0.125, -0.25]))
    assert u.tolist() == [0.0, 1.0, -1.0]
    assert z.tolist() == [0.0, 0.5, -0.5]

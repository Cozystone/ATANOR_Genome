import torch as t
from experiments.consolidate_mix import Consolidator


def test_credit_is_delayed_and_does_not_change_model():
    model = t.nn.Linear(2, 1, bias=False)
    model.weight.data.zero_()
    learner = Consolidator(model)
    for i in range(1, 4):
        model.weight.data.fill_(i)
        model.weight.grad = t.ones_like(model.weight)
        learner.step(model)
        assert (model.weight == i).all()
        if i < 3:
            assert not learner.theta.any()
            assert (learner.mean == (1 + i) / 2).all()
    assert learner.theta.abs().sum() > 0
    assert (learner.mean < 2).all()


def test_stationary_gradient_has_no_credit():
    model = t.nn.Linear(2, 1)
    learner = Consolidator(model)
    for p in model.parameters():
        p.grad = t.zeros_like(p)
    for _ in range(4):
        learner.step(model)
    assert t.isfinite(learner.mean).all()
    assert not learner.theta.any()

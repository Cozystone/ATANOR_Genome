import torch as t
from experiments.learned_contact import Synapses


def test_future_contact_changes_only_informed_synapses():
    with t.random.fork_rng():
        t.manual_seed(197)
        for blind in (False, True):
            m = Synapses(blind)
            t.nn.init.normal_(m.read.weight)
            x = t.ones(2, 64)
            base = t.zeros(2, 1)
            t.testing.assert_close(m.predict(x[:, None], base), base)
            m.observe(x, t.ones(2, 6), t.tensor([[0.0], [1.0]]))
            pred = m.predict(x[:, None], base)
            # Swap only contact in the same batch lanes to avoid comparing
            # floating point reductions across different rows.
            m.state = None
            m.observe(x, t.ones(2, 6), t.tensor([[1.0], [0.0]]))
            swapped = m.predict(x[:, None], base)
            assert t.equal(pred, swapped) == blind
            pred[0].backward()
            assert m.cell.weight_ih.grad[:, -1].abs().sum() == 0
            assert m.cell.weight_ih.grad[:, :-1].abs().sum() > 0


def test_future_loss_reaches_past_touch():
    m = Synapses()
    t.nn.init.ones_(m.read.weight)
    y = t.ones(1, 1, requires_grad=True)
    m.observe(t.ones(1, 64), t.ones(1, 6), y)
    m.observe(t.ones(1, 64), t.ones(1, 6), t.zeros(1, 1))
    m.predict(t.ones(1, 1, 64), t.zeros(1, 1)).sum().backward()
    assert y.grad.abs().item() > 0


def test_centering_preserves_function_class_and_isolates_mean_gradient():
    from experiments.learned_contact import SplitSynapses

    with t.random.fork_rng():
        t.manual_seed(123)
        a, b = SplitSynapses(), SplitSynapses(False)
        a.state = b.state = t.randn(8, 16)
        x = t.randn(8, 9, 64)
        base = t.randn(8, 9)
        with t.no_grad():
            a.common.weight.normal_()
            a.read.weight.normal_()
            b.read.weight.copy_(a.read.weight)
            b.common.weight.copy_(a.common.weight - a.read.weight)
        t.testing.assert_close(
            a.predict(x, base), b.predict(x, base), atol=5e-5, rtol=1e-5
        )
        for model in (a, b):
            model.predict(x, base).mean().backward()
            assert model.common.weight.grad.norm() > 0
        assert a.read.weight.grad.norm() < 1e-6
        assert b.read.weight.grad.norm() > 0
        t.testing.assert_close(b.common.weight.grad, b.read.weight.grad)


def test_split_menu_permutation():
    from experiments.learned_contact import SplitSynapses

    m = SplitSynapses()
    t.nn.init.normal_(m.read.weight)
    m.state = t.ones(2, 16)
    x = t.randn(2, 3, 64)
    base = t.randn(2, 3)
    order = [2, 0, 1]
    t.testing.assert_close(
        m.predict(x, base)[:, order], m.predict(x[:, order], base[:, order])
    )

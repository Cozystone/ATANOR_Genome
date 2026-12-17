from itertools import product
import torch as t
from experiments.sensory_budget import expected_error, requests


def test_exact_cost_and_gradient_against_exhaustive_paths():
    rng = t.Generator().manual_seed(191)
    x = t.randn(2, 4, 3, 5, generator=rng, dtype=t.double)
    target = t.randn(4, 3, 5, generator=rng, dtype=t.double)
    logits = t.randn(4, 3, 2, generator=rng, dtype=t.double, requires_grad=True)
    read, write = t.rand(2, 4, 3, 2, generator=rng, dtype=t.double)
    prob = logits.softmax(-1)
    estimate = expected_error(x, target, prob, read, write)
    exact = 0
    for actions in product(range(2), repeat=4):
        weight = 1
        cost = 0
        state = t.zeros_like(x[0, 0])
        for i, a in enumerate(actions):
            out = t.lerp(x[0, i], state, read[i, :, a, None])
            state = t.lerp(state, x[1, i], write[i, :, a, None])
            cost = cost + (out - target[i]).square().mean(1)
            weight = weight * prob[i, :, a]
        exact = exact + (weight * cost).mean() / 4
    t.testing.assert_close(estimate, exact)
    a = t.autograd.grad(estimate, logits, retain_graph=True)[0]
    b = t.autograd.grad(exact, logits)[0]
    t.testing.assert_close(a, b)


def test_budget_and_permutation():
    choice = t.tensor([1, 0, 0, 1, 0, 1, 0, 0])
    arms = requests(choice, 101)
    assert arms.shape == (5, len(choice))
    assert arms[1].sum() == arms[4].sum()
    assert not arms[2].any() and arms[3].all()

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


def test_optional_count_controls_and_zero_tie():
    from experiments.sensory_budget import optional_requests

    scores = t.tensor([[-1.0, -0.1], [0.0, -0.2], [0.1, 0.3], [-0.3, -0.4], [0.4, 0.1]])
    always, chosen, random, never, permuted = optional_requests(scores, 83)
    assert chosen.tolist() == [2, 0, 1, 2, 0]
    assert (never == 2).all()
    assert (chosen == 2).sum() == (random == 2).sum()
    t.testing.assert_close(random[random != 2], always[random != 2])
    t.testing.assert_close(chosen.sort().values, permuted.sort().values)


def test_optional_compacts_before_acquisition(monkeypatch):
    import experiments.sensory_budget as sb

    b = object.__new__(sb.Budget)
    b.n = 4
    b.optional = True
    b.diagnostics = []
    b.codebook = t.zeros(6, 4, 17)
    b.hidden = tensor_mask = t.zeros(4, dtype=t.bool).numpy()
    b.goal = t.zeros(6, 4).numpy()
    x = t.zeros(2, 4, 17)
    b.scene = lambda *args: (
        b.goal,
        tensor_mask,
        5,
        t.zeros(4, 16),
        b.goal[0],
        x,
        x,
        t.ones(2, 4, dtype=t.bool),
    )
    b.gates = lambda x, y: (t.zeros(4, 1), t.zeros(4, 1))
    b.selector = lambda r, w: t.tensor(
        [[1.0, 0.0], [-1.0, -1.0], [0.0, 1.0], [-1.0, -1.0]]
    )
    b.full = type("Full", (), {"net": t.nn.Linear(17, 2)})()
    rows = []

    def acquire(eye, tex, pos, stable, choice, seed, row):
        rows.append(row.tolist())
        return t.zeros(len(choice), 17)

    monkeypatch.setattr(sb, "acquire", acquire)
    b.sense(0, None, None, t.zeros(24, 17), b.goal[0], t.zeros(4, 16))
    assert [len(row) for row in rows] == [4, 2, 2, 2]
    assert rows[1] == [0, 2]


def test_one_pair_per_interval_and_no_future_input():
    from experiments.reservation import Reserve

    model = Reserve(t.tensor([0.0, 0.0, 0.5]))
    scores = t.tensor([[0.1, 0.4], [0.5, 0.4], [0.2, 0.8], [0.2, 0.3]])
    r = w = t.zeros(4, 1)
    a = model.decide(0, 91, r, w, scores)
    b = model.decide(1, 92, r, w, scores.flip(0))
    assert a[1].tolist() == [2, 0, 1, 2]
    for lane in [1, 2, 4]:
        assert ((a[lane] == 2) ^ (b[lane] == 2)).all()
    assert model.remaining is None

import torch as t
from experiments.motor_consistency import contexts, scores, divergence


def test_score_consistency_matches_direct_and_only_trains_prediction():
    head = t.nn.Linear(19, 1).requires_grad_(False)
    ctx = contexts((t.tensor([1.0, -1.0]), t.arange(9.0)))
    x = t.randn(3, 17, requires_grad=True)
    out = scores(head, ctx, x)
    assert out.shape == (3, 2, 9)
    t.testing.assert_close(out[1, 0, 3], head(t.cat([x[1], ctx[0, 3]]))[0])
    ref = t.randn_like(out, requires_grad=True)
    divergence(out, ref).backward()
    assert ref.grad is None
    assert x.grad is not None
    t.testing.assert_close(divergence(ref + 2, ref), t.tensor(0.0), atol=1e-6, rtol=0)

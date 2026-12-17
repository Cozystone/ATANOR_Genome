import torch as t
from experiments.contact_feedback import ContactFeedback


def test_chosen_only_matches_dense_bernoulli_update():
    with t.random.fork_rng():
        t.manual_seed(92)
        head = t.nn.Sequential(t.nn.Linear(4, 5), t.nn.SiLU(), t.nn.Linear(5, 1))
        h = t.randn(2, 2)
        prefix = t.randn(2, 1)
        menu = [-1.0, 0.0, 1.0]
        updater = ContactFeedback(2, 5)
        gram = t.eye(5, dtype=t.double).repeat(2, 1, 1)
        expected = t.zeros_like(updater.fast)
        for i in range(6):
            with t.no_grad():
                cmd = updater.choose(head, h, prefix, menu)
                x = head[:-1](t.cat([h, prefix, cmd], 1))
                logit = head[-1](x).double()
                x = x.double()[:, :, None]
                p = (logit[:, 0] + x.transpose(1, 2).bmm(expected)[:, 0, 0]).sigmoid()
                y = t.tensor([i % 2, 1.0])
                gram += (p * (1 - p))[:, None, None] * x.bmm(x.transpose(1, 2))
                expected += t.linalg.solve(gram, x * (y - p)[:, None, None])
                stats = updater.learn(y)
                t.testing.assert_close(updater.fast, expected, atol=2e-6, rtol=1e-5)
                t.testing.assert_close(
                    stats[:, 2], (y - p).square(), atol=2e-6, rtol=1e-5
                )
                if not i:
                    assert not stats[:, 0].any()

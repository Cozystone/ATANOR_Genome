"""Check the closed social assay without any checkpoints."""

import numpy as np
import torch as t
from experiments.social_loop import Agent
from experiments.social_assay import Body
from experiments.social_report import summary


@t.no_grad()
def test_future_targets_cannot_change_command():
    t.manual_seed(104)
    m = Agent()
    c, b = m.encode(t.randn(4, 6, 2, 32), t.randn(4, 6, 30, 3))
    target = t.randn_like(b)
    before = m.rollout(c, b, target)
    target[:, 2:] += 3
    after = m.rollout(c, b, target)
    t.testing.assert_close(before[:, :3], after[:, :3])
    assert not t.equal(before[:, 3:], after[:, 3:])
    selected = after.argmax(-1)
    h, _ = m.update(
        c, after, selected, target.gather(2, selected[..., None]).squeeze(2)
    )
    r = m.read(c, b, t.nn.functional.pad(h[:, :-1], (0, 0, 1, 0)))
    t.testing.assert_close(after, m.score(b, r))


@t.no_grad()
def test_swap_changes_feedback_not_current_command():
    t.manual_seed(23)
    m = Agent()
    m.closed = True
    m.peer = Agent()
    live, swap = Body(), Body()
    x = np.ones(102, dtype=np.float32)
    for i in range(30):
        a = live.act(m, x, [0.6, 0.0], "full")
        b = swap.act(m, x, [0.6, 0.0], "exchange")
        assert a == b and live.step == swap.step == i + 1
    assert not t.equal(live.last[1], swap.last[1])
    live.act(m, x, [0.6, 0.0], "full")
    swap.act(m, x, [0.6, 0.0], "exchange")
    assert not t.equal(live.h, swap.h)
    t.testing.assert_close(live.shadow, swap.shadow)


def test_missed_fork_never_counts_as_choice():
    r = summary({"pairs": [None, {"as_it_fell": ["x", 1], "changed": [None, 0]}]})
    assert r["starts"] == 2 and r["eligible"] == 1
    assert not any(r["changed"].values())

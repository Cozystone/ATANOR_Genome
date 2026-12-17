import torch as t
from experiments.omission import omission, observe


def test_omission_equals_full_recomputation():
    rng = t.Generator().manual_seed(400)
    x = t.randn(2, 12, 8, 17, generator=rng, dtype=t.double)
    target = t.randn(12, 8, 17, generator=rng, dtype=t.double)
    r, w, r0, w0 = t.rand(4, 12, 8, 1, generator=rng, dtype=t.double)

    def error(skip):
        state = t.zeros_like(x[0, 0])
        loss = 0
        for j in range(12):
            read, write = (r0, w0) if j == skip else (r, w)
            out = t.lerp(x[0, j], state, read[j])
            state = t.lerp(state, x[1, j], write[j])
            loss = loss + (out - target[j]).square().mean(-1)
        return loss

    base = error(None)
    expected = t.stack([error(j) - base for j in range(12)])
    t.testing.assert_close(
        omission(x, target, r, w, r0, w0), expected, atol=1e-12, rtol=1e-12
    )


def test_render_uses_only_the_chosen_channel(monkeypatch):
    seen = []

    def render(f, g, held):
        seen.append(f[:, 0])
        return t.zeros(len(f), 1, 8, 8)

    monkeypatch.setattr("experiments.omission.frames", render)
    action = t.tensor([[0, 1, 1, 0], [1, 0, 0, 1]])
    f = t.arange(2).repeat_interleave(8).view(16, 1)
    observe(
        lambda v: v.flatten(1).expand(-1, 17),
        f,
        t.zeros(16),
        t.zeros(2, 2, 4, dtype=t.bool),
        action,
    )
    assert len(seen) == 2
    for sample in seen:
        t.testing.assert_close(sample, action.flatten())

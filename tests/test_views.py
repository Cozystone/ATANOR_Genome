import torch as t
from experiments.views import Views
from experiments.modulate import cues


def test_views():
    v = Views(32, 518002, "paired_views")
    raw = t.randn(32, 16)
    x, y = v.observe(raw)
    assert not t.equal(x, y)
    assert not t.equal(v.mix[0], v.mix[1])
    inv = v.mix.transpose(1, 2)
    t.testing.assert_close(
        (y[:, None] @ inv).squeeze(1)[:, :8], raw[:, :8], atol=1e-5, rtol=0
    )
    maps = t.randn(2, 16, 16)
    v.update(x, y)
    before = v.stat.clone()
    z, w = v.observe(raw)
    e = v.encode(z, w, maps, True).reshape(6, 32, 2, 16)
    assert t.equal(v.stat, before)
    t.testing.assert_close(e[0], e[1])
    t.testing.assert_close(e[2], cues((z + w) / 2, maps))
    assert not t.equal(e[4], e[0])

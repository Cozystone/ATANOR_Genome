import torch as t
from experiments.movement import MotionNet


def test_mask_only_hides_later_events():
    t.manual_seed(111)
    first = MotionNet(False)
    t.manual_seed(111)
    full = MotionNet(True)
    for a, b in zip(first.parameters(), full.parameters()):
        assert t.equal(a, b)
    u = t.randn(3, 5, 3)
    dz = t.randn(3, 5, 3)
    x = first.evidence(u, dz)
    y = full.evidence(u, dz)
    assert t.equal(x[:, :, :2], y[:, :, :2])
    assert not x[:, :, 2:].any()
    assert t.equal(y[:, :, ::2], u)
    assert t.equal(y[:, :, 1::2], dz.abs())
    assert t.equal(y, full.evidence(u, -dz))


def test_streaming_matches_development():
    for mode in (False, True):
        m = MotionNet(mode)
        x = m.evidence(t.randn(4, 6, 3), t.randn(4, 6, 3))
        state = None
        ys = []
        for event in x.split(1, 1):
            y, state = m.advance(event, state)
            ys.append(y)
        t.testing.assert_close(t.cat(ys, 1), m.advance(x)[0])

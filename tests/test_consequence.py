import torch as t
from experiments.consequence import Consequence, paths, torque, whole
from experiments.collect import collect
from experiments.contact_world.world import ContactWorld


def test_motion_table():
    table = paths()
    for a in range(33):
        w = ContactWorld()
        w.reset(720100)
        start = w.data.qpos[0]
        for j in range(32):
            s, _, _ = w.step(torque(a, j))
            assert abs(table[a, j, 0].item() - (w.data.qpos[0] - start)) < 1e-6
            assert abs(table[a, j, 1].item() - 4 * s[67]) < 1e-6


def test_body_saturates():
    t.testing.assert_close(whole(t.tensor([0.0, 0.5, 1.0])), t.tensor([0.0, 0.75, 1.0]))


def test_zero_context_collection(monkeypatch):
    from experiments.volatility import Controller

    monkeypatch.setattr(
        "experiments.consequence.load", lambda seed: (Controller(), None)
    )
    m = Consequence(1)
    x = t.randn(16, 4, 2, 32)
    s = t.rand(16, 4)
    z = (x @ m.focus.T).transpose(-1, -2)
    ref = m.predict(t.zeros(16, 4, 33, 16), z, s[..., None].expand(-1, -1, 33))
    assert t.equal(collect(m, x, s), ref[..., 0].argmax(-1))
    a = t.randint(33, (16, 4))
    args = m.sense(x, a), a, s, t.rand_like(s), t.rand_like(s)
    old = m.trace(*args)
    m.interactions()
    assert t.equal(old, m.trace(*args))

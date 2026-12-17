import torch as t
from experiments.trust import sample, sequence, Trust
from experiments.motifs_test import Feedback


def test_previous_only():
    key, u, z = sample(8, 32, "cpu")
    x = sequence(key, u, z)
    mem = Feedback(8)
    for i in range(32):
        f = key[:, i]
        p = mem.read(f)
        t.testing.assert_close(x[:, i, :1], p, atol=2e-5, rtol=1e-5)
        mem.update(f, p, t.stack([u[:, i], z[:, i]], 1), True)
    z[:, 16:] += 5
    t.testing.assert_close(x[:, :17], sequence(key, u, z)[:, :17])


def test_streamed_prediction():
    m = Trust()
    x = t.randn(8, 10, 5)
    y, h = m(x[:, :4])
    z, _ = m(x[:, 4:], h)
    t.testing.assert_close(t.cat([y, z], 1), m(x)[0])


def test_bound_event_timing():
    from experiments.trust import Bound, bind

    k, u, z = sample(6, 24, "cpu")
    a = bind(k, u, z, sequence(k, u, z))
    assert not a[:, 0, 21:].any()
    assert t.equal(a[:, :, 5:21], k)
    z[:, 12:] += 2
    b = bind(k, u, z, sequence(k, u, z))
    assert t.equal(a[:, :13], b[:, :13])
    model = Bound()
    y, h = model(a[:, :8])
    rest, _ = model(a[:, 8:], h)
    t.testing.assert_close(t.cat([y, rest], 1), model(a)[0])


def test_shared_stream_and_basis():
    from experiments.trust import Shared

    t.manual_seed(401)
    net = Shared()
    x = t.randn(4, 32, 37)
    expected = net(x)[0]
    h = None
    parts = []
    for frame in x.split(1, 1):
        y, h = net(frame, h)
        parts.append(y)
    t.testing.assert_close(t.cat(parts, 1), expected)
    q = t.linalg.qr(t.randn(16, 16)).Q
    rotated = t.cat([x[:, :, :5], x[:, :, 5:21] @ q, x[:, :, 21:] @ q], 2)
    t.testing.assert_close(net(rotated)[0], expected)


def test_motion_evidence_units():
    from experiments.trust import evidence, bind

    u = t.tensor([[0.0, 0.13, -0.26, 0.52]])
    z = 0.5 * u
    z[0, 0] = 0.01
    p = t.full_like(u, -0.25)
    err = evidence(u, z, p, True)
    t.testing.assert_close(err, t.tensor([[0.0, 0.75, 0.75, 0.75]]))
    key = t.randn(1, 4, 16)
    x = t.zeros(1, 4, 5)
    x[:, :, 0] = p
    inputs = bind(key, u, z, x, True)
    t.testing.assert_close(inputs[:, 1:, 21:], (key * err.unsqueeze(-1))[:, :-1])
    assert not inputs[:, 0, 21:].any()


def test_motor_frame_symmetry():
    from experiments.trust import Shared, bind

    key, u, z = sample(4, 32, "cpu")
    sign = t.randint(0, 2, u.shape) * 2 - 1

    def encode(a, b):
        return bind(key, a, b, sequence(key, a, b, aligned=True))

    x = encode(u, z)
    y = encode(sign * u, sign * z)
    t.testing.assert_close(x, y)
    model = Shared()
    t.testing.assert_close(model(x)[0], model(y)[0])

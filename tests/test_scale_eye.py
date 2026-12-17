import torch as t
from experiments.scale_eye import crops, frames, Fusion


def test_fixed_gaze_sampling():
    img = t.rand(3, 1, 128, 128)
    z = crops(img, t.tensor([0.0, 0.5, 1.0]), t.tensor([0.0, 0.5, 1.0]))
    assert t.equal(z[1, 0], img[1, 0, 56:72, 56:72])
    assert t.equal(z[2, 0], img[2, 0, -16:, -16:])
    assert t.allclose(z[:, -1:], t.nn.functional.avg_pool2d(img, 8))
    assert t.allclose(
        z[:, 0, 0, 0],
        t.stack([img[0, 0, 0, 0], img[1, 0, 56, 56], img[2, 0, -16, -16]]),
    )


def test_gradient():
    x = frames(t.randn(2, 16), t.tensor([-1.0, 1.0]), True)
    z = crops(x, t.rand(2), t.rand(2)).requires_grad_()
    model = Fusion()
    y = model(z)
    assert y.shape == (2, 16)
    y[:, 0].sum().backward()
    assert (z.grad.abs().sum((0, 2, 3)) > 0).all()

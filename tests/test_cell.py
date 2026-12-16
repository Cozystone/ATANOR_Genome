import unittest
import torch as t
from atcu import ATCU
from atcu.cell import transition
from experiments.e01 import Model, KINDS
from experiments.world import World


class TestCell(unittest.TestCase):
    def setUp(self):
        t.manual_seed(11)

    def test_reference(self):
        h, u, v, w = t.randn(4, 10, 8, dtype=t.double)
        s = u[:, :, None]*v[:, None] - v[:, :, None]*u[:, None]
        eye = t.eye(8, dtype=t.double)
        q = t.linalg.solve(eye-s, eye+s)
        c = eye-2*w[:, :, None]*w[:, None]/(1+w.square().sum(1)[:, None, None])
        t.testing.assert_close(transition(h, u, v, w), (h[:, None] @ q @ c)[:, 0])

    def test_gradients(self):
        inputs = tuple(t.randn(2, 4, dtype=t.double, requires_grad=True) for _ in range(4))
        self.assertTrue(t.autograd.gradcheck(transition, inputs))

    def test_norm_and_count(self):
        for adaptive in (True, False):
            m = ATCU(5, 16, adaptive=adaptive)
            self.assertEqual(sum(p.numel() for p in m.parameters()), 240)
            with t.no_grad():
                m.v.normal_()
                h = t.randn(4, 32, 16)
                y = m(h, t.randint(5, (4, 32)))
                self.assertTrue((y.norm(dim=-1) <= h.norm(dim=-1)+1e-5).all())

    def test_domain(self):
        m = ATCU(5, 16)
        with self.assertRaises(ValueError):
            m(t.zeros(2, 16), t.tensor(0))
        with self.assertRaises(TypeError):
            m(t.zeros(16), t.tensor(0.0))
        with self.assertRaises(IndexError):
            m(t.zeros(16), t.tensor(-1))

    def test_world_and_models(self):
        w = World()
        x, a, y = w.sample(123, 32, 4, "mixed")
        self.assertTrue(((a == 4).sum(0) == 1).all())
        t.testing.assert_close(w.roll(x @ t.linalg.pinv(w.camera), a), y)
        for kind in KINDS:
            model = Model(kind)
            z = model(x, a)
            self.assertEqual(z.shape, y.shape)
            (z-y).square().mean().backward()
            self.assertTrue(all(t.isfinite(p.grad).all() for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()

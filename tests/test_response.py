import unittest
import torch as t
from atcu.response import General, Response


class TestResponse(unittest.TestCase):
    def test_derivative(self):
        rng = t.Generator().manual_seed(710)
        p,q = t.randn(2,8,2,2,dtype=t.double,generator=rng)
        r = t.randn(8,1,dtype=t.double,generator=rng)
        for obs in (General(),Response()):
            obs.w.normal_(generator=rng)
            diff = obs.design((p,q,r-.5),(p,q,r+.5))@obs.w
            t.testing.assert_close(diff,obs.sensitivity(p,q,r))

    def test_gradient_only(self):
        m = General()
        m.w[8,0] = -2
        p = t.zeros(1,2,2)
        r = t.ones(1,1,requires_grad=True)
        actual = r[:,:,None].expand_as(p)
        result = m.surrogate(p,p,r,actual)
        t.testing.assert_close(actual,result)
        result[...,0].sum().backward()
        self.assertEqual(r.grad.item(),-2)

    def test_unseen_signs(self):
        brain = General()
        x = t.eye(54,dtype=t.double)
        y = t.stack((x[:,8],-x[:,8]),1)
        for _ in range(5):
            brain.fit(x,y)
        self.assertTrue(brain.w[8,0]>0 and brain.w[8,1]<0)
        zero = t.zeros_like(x)
        saved = brain.w.clone()
        brain.fit(zero,y)
        t.testing.assert_close(brain.w,saved)

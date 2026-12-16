import unittest
import torch as t
from atcu.direct import Mixture


class TestDevelopment(unittest.TestCase):
    def test_growth_reuse_and_limits(self):
        g=t.Generator().manual_seed(68000)
        x=t.randn(6,128,generator=g,dtype=t.double)
        y=t.randn(6,generator=g,dtype=t.double)
        m=Mixture(None,128)
        m.calibrate(t.zeros(128,2,128,dtype=t.double))
        for i,(v,target) in enumerate(zip(x,y)):
            m.observe(v.expand(2,-1),target)
            t.testing.assert_close(m.predict(x[:i+1]),y[:i+1])
        t.testing.assert_close(m.bank@x.T,t.eye(6,dtype=x.dtype))
        t.testing.assert_close(t.linalg.pinv(m.bank).T,x)
        t.testing.assert_close(m.predict(-x),m.predict(x))
        y[0].neg_()
        m.observe(x[0].expand(2,-1),y[0])
        self.assertEqual(m.q.size(1),6)
        t.testing.assert_close(m.predict(x),y)

    def test_mixture_bound(self):
        m=Mixture(None,128)
        m.calibrate(t.zeros(128,2,128,dtype=t.double))
        for x in t.eye(128,dtype=t.double)[:4]:
            m.observe(x.expand(2,-1),t.ones((),dtype=x.dtype))
        self.assertEqual(m.variance_factor(x),2.)
        self.assertEqual(m.variance_factor(t.ones_like(x)),1.25)

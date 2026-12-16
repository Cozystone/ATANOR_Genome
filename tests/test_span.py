import unittest
import torch as t
from atcu.span import Span
from atcu.deploy import sensory_cell
from atcu.attenuation import Folded
from experiments.e04 import fast


class TestSpan(unittest.TestCase):
    def test_uneven_streams_and_full_rank(self):
        gen = t.Generator().manual_seed(777)
        dense = fast(62101)
        span = Span(dense)
        x = t.randn(20,3,8,generator=gen,dtype=t.double)
        x[1:12,0] = x[0,0].clone()
        x[4:,1] = x[1,1].clone()
        a,b = dense.blank(x[0]),span.blank(x[0])
        for v in x:
            y = t.randn(3,generator=gen,dtype=t.double)
            a,b = dense.observe(a,v,y),span.observe(b,v,y)
            t.testing.assert_close(a[0],b[0],atol=1e-9,rtol=0)
            t.testing.assert_close(a[1],b[1]@b[2]@b[1].mT,atol=1e-9,rtol=0)

    def test_zero_cue(self):
        x = t.zeros(1,8)
        m = Span(fast(62101))
        with self.assertRaises(ValueError):
            m.observe(m.blank(x),x,t.ones(1))

    def test_deploy(self):
        m = Folded(4,8).double()
        with t.no_grad():
            m.v.normal_()
            m.amount.fill_(.5)
        r = t.linalg.qr(t.randn(8,8,dtype=t.double)).Q
        x = t.randn(4,8,dtype=t.double)
        a = t.arange(4)
        t.testing.assert_close(sensory_cell(m,r)(x,a),m(x@r,a)@r.T)

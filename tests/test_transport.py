import unittest
import torch as t
from atcu.transport import carry, align
from experiments.e04 import fast
from experiments.e04b import Tied


class TestFrames(unittest.TestCase):
    @t.no_grad()
    def test_arbitrary_invertible_frame(self):
        g = t.Generator().manual_seed(65501)
        rand = lambda *shape: t.randn(*shape,generator=g,dtype=t.double)
        x,w = rand(80,8),rand(80,8)
        m = rand(8,8)+5*t.eye(8)
        c = x[:,:,None]*x[:,None,:]
        new_w,new_c = carry((w,c),align(x,x@m))
        t.testing.assert_close((w*x).sum(1),(new_w*(x@m)).sum(1))
        t.testing.assert_close(new_c,(x@m)[:,:,None]*(x@m)[:,None,:])

    @t.no_grad()
    def test_update_commutes_with_orthogonal_basis(self):
        g=t.Generator().manual_seed(65502)
        rot=t.linalg.qr(t.randn(8,8,dtype=t.double,generator=g)).Q
        rule=fast(62101)
        x=t.randn(6,32,8,generator=g,dtype=t.double)
        y=t.randn(6,32,generator=g,dtype=t.double)
        old = new = rule.blank(x[0])
        for a,b in zip(x,y):
            old=rule.observe(old,a,b)
            new=rule.observe(new,a@rot,b)
            expected=carry(old,rot)
            t.testing.assert_close(new,expected)
            t.testing.assert_close((new[0]*(a@rot)).sum(1),(old[0]*a).sum(1))

    @t.no_grad()
    def test_rotation_of_all_action_vectors(self):
        t.manual_seed(65503)
        m=Tied()
        m.cell.v.normal_()
        x=t.randn(64,8,dtype=t.double)
        seq=t.randint(4,(5,64))
        z=m.decoder(m(x,seq))
        m.frame.normal_()
        mat=m.basis()
        for bank in m.cell.parameters():
            bank.copy_(bank@mat)
        t.testing.assert_close(m.decoder(m(x,seq)),z)

import unittest
import torch as t
from torch.nn import functional as F
from weave.comparators import Selective,tokens
from weave.direction import Direction


class DirectionTests(unittest.TestCase):
    def setUp(self):
        t.manual_seed(71)
        self.x,self.y,self.q = (t.randn(*shape,dtype=t.double) for shape in
                                 ((16,18),(16,16),(6,18)))

    def test_linear_exact(self):
        net = Direction().double()
        w = t.randn(2,16,dtype=t.double)
        t.testing.assert_close(net(self.x,self.x[:,16:]@w,self.q),self.q[:,16:]@w)

    def test_stream_matches(self):
        for protected in (False,True):
            net = Direction(protected).double()
            result = net(self.x,self.y,self.q)
            for order in (range(16),reversed(range(16))):
                state = net.empty()
                for i in order:
                    net.write(state,self.x[i],self.y[i])
                t.testing.assert_close(net.read(state,self.q),result)

    def test_reference_scan(self):
        net = Selective().double()
        x,y,q = (v[None] for v in (self.x,self.y,self.q))
        a,b = tokens(x,y,q)
        guesses = []
        for query in b[0]:
            seq = t.cat((a[0],query[None]))
            u,z = net.inp(net.embed(seq)).chunk(2,-1)
            v = F.silu(net.conv(u.T)[:,:len(seq)].T)
            h = v.new_zeros(28,9)
            for row in v:
                dt,B,C = net.params(row).split((1,9,9))
                d = F.softplus(net.dt(dt))[:,None]
                h = (-d*net.log_a.exp()).exp()*h+d*B*row[:,None]
            guesses.append(net.out(net.proj((h@C+net.skip*v[-1])*F.silu(z[-1]))))
        t.testing.assert_close(t.stack(guesses),net(x,y,q)[0])
